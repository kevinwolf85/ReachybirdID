"""Reachy Birdwatch. Only metadata is saved from microphone and camera input."""
from collections import deque
from datetime import datetime
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import sqlite3
from fastapi import Request as WebRequest, HTTPException
from .vision import VisualCheck
from .voice import Aiden, VoiceError
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from reachy_mini import ReachyMiniApp
from reachy_mini.utils import create_head_pose
from scipy.signal import resample_poly

MODEL = Path(__file__).parent / "model"
LABELS = next(MODEL.glob("*Labels.txt")).read_text().splitlines()
LOG = logging.getLogger(__name__)
VISITS = """SELECT v.rowid AS id, v.*, c.visit_id IS NOT NULL AS confirmed
            FROM visits AS v LEFT JOIN confirmations AS c
            ON c.visit_id = v.rowid AND c.stamp = v.stamp AND c.latin = v.latin"""


class Detector:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        self.net = Interpreter(model_path=str(next(MODEL.glob("*.tflite"))), num_threads=2)
        self.net.allocate_tensors()
        self.source = self.net.get_input_details()[0]["index"]
        self.result = self.net.get_output_details()[0]["index"]

    def detect(self, audio, rate):
        signal = resample_poly(audio, 48000, rate).astype("f")
        self.net.set_tensor(self.source, signal[None, :])
        self.net.invoke()
        logits = self.net.get_tensor(self.result)[0]
        i = int(logits.argmax())
        latin, name = LABELS[i].split("_", 1)
        score = 1 / (1 + np.exp(-float(logits[i])))
        if score >= .70 and latin != name and not latin.startswith("Human "):
            return name, latin, round(float(score), 3)


@lru_cache(maxsize=128)
def guide(latin):
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(latin.replace(" ", "_"))
    request = Request(url, headers={"User-Agent": "ReachyBirdwatch/1.0 (https://github.com/kevinwolf85/ReachybirdID)"})
    with urlopen(request, timeout=5) as response:
        info = json.load(response)
    return dict(text=info.get("extract", ""), photo=info.get("thumbnail", {}).get("source"),
                link=info["content_urls"]["desktop"]["page"])


def bearing(readings):
    # Bird calls often lack the speech flag. Favor active, high-frequency frames.
    valid = [(power, angle) for power, angle in readings if angle is not None]
    if not valid:
        return None
    strongest = sorted(valid, reverse=True)[:7]
    return float(np.median([a for power, a in strongest if power >= strongest[0][0] * .15]))


def read_angle(media):
    try:
        with urlopen("http://127.0.0.1:8000/api/state/doa", timeout=.08) as response:
            reading = json.load(response)
        if reading and 0 <= reading["angle"] <= math.pi:
            return reading["angle"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        doa = media.get_DoA()
        if doa and 0 <= doa[0] <= math.pi:
            return doa[0]
    except Exception:
        LOG.debug("Direction unavailable", exc_info=True)
    return None


def turn(robot, yaw):
    robot.goto_target(head=create_head_pose(yaw=yaw, degrees=True), duration=.85)


class ReachyBirdwatch(ReachyMiniApp):
    custom_app_url = "http://0.0.0.0:8042"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.status = "Preparing BirdNET"
        self.notice = ""
        self.pending_replay = None
        self.next_request = 0
        self.voice = Aiden()
        self.vision = VisualCheck()
        self.db = Path.home() / ".local/share/reachy_birdwatch/journal.sqlite"
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS visits
                (stamp TEXT, name TEXT, latin TEXT, score REAL, yaw REAL)""")
            # Keep the original five-column table usable by earlier releases.
            db.execute("""CREATE TABLE IF NOT EXISTS confirmations
                (visit_id INTEGER PRIMARY KEY, stamp TEXT NOT NULL, latin TEXT NOT NULL)""")
        self.settings_app.get("/journal")(self.journal)
        self.settings_app.get("/species")(self.species)

        self.settings_app.post("/say")(self.say)

    async def say(self, request: WebRequest, latin: str, visit_id: int | None = None):
        if request.headers.get("X-Birdwatch") != "journal":
            raise HTTPException(403)
        wait = math.ceil(self.next_request - time.monotonic())
        if self.pending_replay or wait > 0:
            raise HTTPException(429, "Replay busy", headers={"Retry-After": str(max(1, wait))})
        with sqlite3.connect(self.db) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(VISITS + """ WHERE v.latin=? AND (? IS NULL OR v.rowid=?)
                             ORDER BY v.rowid DESC LIMIT 1""", (latin, visit_id, visit_id)).fetchone()
        if not row or f"{latin}_{row['name']}" not in LABELS:
            raise HTTPException(404)
        replay = (row["name"], visit_id is not None and bool(row["confirmed"]))
        delay = self.voice.remaining()
        if delay and not self.voice.cached(*replay):
            raise HTTPException(429, "Voice cooldown", headers={"Retry-After": str(delay)})
        self.next_request = time.monotonic() + 12
        self.pending_replay = replay
        return {"queued": True}

    def play_name(self, robot, name, stop, confirmed=False):
        if self.voice.remaining() and not self.voice.cached(name, confirmed):
            return
        self.status = "Preparing voice · " + name
        try:
            duration = self.voice.announce(robot, name, stop, confirmed)
            self.status = "Speaking · " + name
            stop.wait(duration + .4)
        except VoiceError as exc:
            if not self.voice.remaining():
                self.notice = str(exc)
        except Exception:
            self.notice = "Speaker unavailable"

    def journal(self, day: str = ""):
        today = datetime.now().date().isoformat()
        with sqlite3.connect(self.db) as db:
            db.row_factory = sqlite3.Row
            visits = db.execute(VISITS + " WHERE substr(v.stamp,1,10)=? ORDER BY v.rowid DESC",
                                (day or today,)).fetchall()
            days = [r[0] for r in db.execute("SELECT DISTINCT substr(stamp,1,10) FROM visits ORDER BY 1 DESC")]
        return dict(status=self.status, notice=self.notice, today=today, days=days,
                    voice_retry=self.voice.remaining(),
                    visits=[dict(v, confirmed=bool(v["confirmed"]),
                                 replay=self.voice.cached(v["name"], bool(v["confirmed"]))) for v in visits])

    def species(self, latin: str):
        with sqlite3.connect(self.db) as db:
            if not db.execute("SELECT 1 FROM visits WHERE latin=?", (latin,)).fetchone():
                return {}
        try:
            return guide(latin)
        except (OSError, ValueError, KeyError):
            return {}

    def react(self, robot, stop, match, angle, speak=True):
        name, latin, score = match
        yaw = None if angle is None else round(max(-25, min(25, 90 - math.degrees(angle))), 1)
        if speak:
            stamp = datetime.now().isoformat(timespec="seconds")
            with sqlite3.connect(self.db) as db:
                visit_id = db.execute("INSERT INTO visits VALUES (?,?,?,?,?)",
                                      (stamp, name, latin, score, yaw)).lastrowid
        self.status = "Heard " + name
        self.notice = "Direction unavailable" if yaw is None else ""
        if yaw is not None:
            try:
                turn(robot, yaw)
            except Exception:
                LOG.exception("Head movement failed")
                self.notice = "Head movement unavailable"
        try:
            if speak and not stop.is_set():
                self.status = "Checking for a visual match · " + name
                confirmed = self.vision.confirm(robot.media, latin, stop)
                if confirmed:
                    try:
                        with sqlite3.connect(self.db) as db:
                            db.execute("INSERT OR REPLACE INTO confirmations VALUES (?,?,?)",
                                       (visit_id, stamp, latin))
                    except sqlite3.Error:
                        LOG.exception("Could not save the visual match")
                        self.notice = "Visual match could not be saved"
                if not stop.is_set():
                    self.play_name(robot, name, stop, confirmed)
            elif not speak:
                stop.wait(1.5)
        except Exception:
            LOG.exception("Announcement failed")
            self.notice = "Voice unavailable"
        finally:
            if yaw is not None:
                try:
                    turn(robot, 0)
                except Exception:
                    LOG.exception("Could not return to center")
                    self.notice = "Check head movement"

    def run(self, reachy_mini, stop_event):
        media = reachy_mini.media
        detector = Detector()
        rate = media.get_input_audio_samplerate()
        if rate <= 0:
            raise RuntimeError("Reachy microphone unavailable")
        media.start_recording()
        media.start_playing()
        audio = np.empty(0, dtype="f")
        directions = deque(maxlen=30)
        last_seen = {}
        last_turn = -math.inf
        next_angle = rate // 10
        quiet_until = 0
        last_audio = time.monotonic()
        self.status = "Listening"
        try:
            while not stop_event.is_set():
                self.voice.expire()
                if self.pending_replay:
                    self.notice = ""
                    name, confirmed = self.pending_replay
                    self.play_name(reachy_mini, name, stop_event, confirmed)
                    self.pending_replay = None
                    quiet_until = time.monotonic() + .7
                    audio = np.empty(0, dtype="f")
                    directions.clear()
                    next_angle = rate // 10
                    self.status = "Listening"
                chunk = media.get_audio_sample()
                now = time.monotonic()
                if chunk is None or not chunk.size:
                    if now - last_audio > 8:
                        self.status = "Waiting for microphone"
                    stop_event.wait(.01)
                    continue
                last_audio = now
                # Drain queued playback and motor sounds before listening again.
                if now < quiet_until:
                    continue
                self.status = "Listening"
                mono = chunk.mean(axis=1) if chunk.ndim == 2 else chunk
                audio = np.concatenate((audio, mono))
                if len(audio) >= next_angle:
                    frame = audio[next_angle - rate//10:next_angle]
                    directions.append((np.mean(np.diff(frame) ** 2), read_angle(media)))
                    next_angle += rate // 10
                if len(audio) < rate * 3:
                    continue
                match = detector.detect(audio[:rate * 3], rate)
                audio = audio[rate:]
                next_angle -= rate
                if not match:
                    continue
                speak = now - last_seen.get(match[1], -math.inf) >= 60
                angle = bearing(directions)
                if not speak and (angle is None or now - last_turn < 8):
                    continue
                if speak:
                    last_seen[match[1]] = now
                last_turn = now
                self.react(reachy_mini, stop_event, match, angle, speak)
                quiet_until = time.monotonic() + .7
                audio = np.empty(0, dtype="f")
                directions.clear()
                next_angle = rate // 10
        finally:
            self.voice.close()
            media.stop_recording()
            media.stop_playing()


if __name__ == "__main__":
    ReachyBirdwatch().wrapped_run()
