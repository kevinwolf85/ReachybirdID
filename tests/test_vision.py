"""Real LiteRT inference with public-domain photos, no hardware or network."""
import asyncio
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException, Request
from PIL import Image

from reachy_birdwatch.main import ReachyBirdwatch
from reachy_birdwatch.vision import VisualCheck

FINCH = ("House Finch", "Haemorhous mexicanus", .89)
JAY = ("Blue Jay", "Cyanocitta cristata", .91)


def photos():
    for path in sorted((Path(__file__).parent / "fixtures").glob("house-finch*.jpg")):
        with Image.open(path) as photo:
            yield np.array(photo.convert("RGB"))[:, :, ::-1].copy()


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = photos()

    def setUp(self):
        self.check = VisualCheck()
        self.stop = threading.Event()
        self.stop.wait = Mock(return_value=False)
        self.media = Mock()

    def check_frames(self, bird, frames):
        self.media.get_frame.side_effect = frames
        return self.check.confirm(self.media, bird[1], self.stop)

    def test_bird_crops_must_match_independently(self):
        self.assertTrue(self.check_frames(FINCH, [self.a, self.b]))
        self.assertEqual(self.media.get_frame.call_count, 2)
        self.assertFalse(self.check_frames(JAY, [self.a, self.b, self.a]))
        self.assertTrue(self.check_frames(FINCH, [None, self.b, self.a]))

    def test_stale_single_and_empty_frames_do_not_confirm(self):
        self.assertFalse(self.check_frames(FINCH, [self.a, self.a.copy(), self.a]))
        self.assertFalse(self.check_frames(FINCH, [self.b, None, None]))
        self.assertFalse(self.check_frames(FINCH, [np.zeros_like(self.a)] * 3))
        self.assertFalse(self.check_frames(FINCH, [self.a[:, :, 0], None, self.a.astype("f")]))

    def test_no_capture_for_unsupported_species_or_cancellation(self):
        self.assertFalse(self.check_frames(("unknown", "unsupported", 1), [self.a, self.b]))
        self.stop.wait.return_value = True
        self.assertFalse(self.check_frames(FINCH, [self.a, self.b]))
        self.media.get_frame.assert_not_called()
        self.assertIsNone(self.check.detector)

    def test_deadline_and_failures_leave_audio_only(self):
        with patch("reachy_birdwatch.vision.time.monotonic", side_effect=[0, .1, 2.1]):
            self.assertFalse(self.check_frames(FINCH, [self.a, self.b]))
        self.assertEqual(self.media.get_frame.call_count, 1)
        with self.assertLogs("reachy_birdwatch.vision", level="WARNING"):
            self.assertFalse(self.check_frames(FINCH, [OSError("no camera")]))
            with patch.object(self.check, "_identify", side_effect=ValueError("bad model")):
                self.assertFalse(self.check_frames(FINCH, [self.a]))
        self.assertFalse(self.check.confirm(object(), FINCH[1], self.stop))


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.db = self.home / ".local/share/reachy_birdwatch/journal.sqlite"
        self.db.parent.mkdir(parents=True)
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE visits (stamp TEXT, name TEXT, latin TEXT, score REAL, yaw REAL)")
            db.execute("INSERT INTO visits VALUES (?,?,?,?,?)", ("2025-01-02T11:00:00", *FINCH, 12))
        for stub in (patch.object(Path, "home", return_value=self.home),
                     patch.object(ReachyBirdwatch, "_check_daemon_on_localhost", return_value=False)):
            stub.start()
            self.addCleanup(stub.stop)
        self.app = ReachyBirdwatch()
        self.robot = Mock()
        self.stop = threading.Event()
        self.stop.wait = Mock(return_value=False)
        self.app.voice.announce = Mock(return_value=0)

    def replay(self, visit):
        req = Request({"type": "http", "headers": [(b"x-birdwatch", b"journal")]})
        self.app.next_request = 0
        self.app.pending_replay = None
        return asyncio.run(self.app.say(req, visit["latin"], visit["id"]))

    def test_same_species_replay_uses_the_selected_visit(self):
        old = self.app.journal("2025-01-02")["visits"][0]
        self.assertFalse(old["confirmed"])
        self.robot.media.get_frame.side_effect = [*photos(), None, None, None]
        self.app.react(self.robot, self.stop, FINCH, None)
        self.app.react(self.robot, self.stop, FINCH, None)
        self.assertEqual([c.args[-1] for c in self.app.voice.announce.call_args_list], [True, False])
        self.app.voice.cache[(FINCH[0], True)] = b"confirmed"
        plain, seen = self.app.journal()["visits"]
        self.assertFalse(plain["confirmed"] or plain["replay"])
        self.assertTrue(seen["confirmed"] and seen["replay"])
        self.replay(seen)
        self.assertEqual(self.app.pending_replay, (FINCH[0], True))
        self.replay(old)
        self.assertEqual(self.app.pending_replay, (FINCH[0], False))
        with self.assertRaises(HTTPException) as exc:
            self.replay(dict(seen, latin=JAY[1]))
        self.assertEqual(exc.exception.status_code, 404)
        self.assertEqual(ReachyBirdwatch().journal()["visits"][1]["confirmed"], True)
        self.assertEqual([p for p in self.home.rglob("*") if p.is_file()], [self.db])

    def test_cooldown_cannot_erase_match_or_replay_wrong_speech(self):
        self.app.voice.retry_at = time.monotonic() + 120
        self.app.voice.cache[(FINCH[0], False)] = b"audio-only"
        self.robot.media.get_frame.side_effect = photos()
        self.app.react(self.robot, self.stop, FINCH, None)
        self.app.voice.announce.assert_not_called()
        visit = self.app.journal()["visits"][0]
        self.assertTrue(visit["confirmed"])
        with self.assertRaises(HTTPException) as exc:
            self.replay(visit)
        self.assertEqual(exc.exception.status_code, 429)

    def test_no_scan_for_a_repeat_and_no_voice_change_for_mismatch(self):
        self.app.react(self.robot, self.stop, JAY, None, speak=False)
        self.robot.media.get_frame.assert_not_called()
        self.robot.media.get_frame.side_effect = [*photos(), None]
        self.app.react(self.robot, self.stop, JAY, None)
        self.assertFalse(self.app.journal()["visits"][0]["confirmed"])
        self.app.voice.announce.assert_called_once_with(self.robot, JAY[0], self.stop, False)
