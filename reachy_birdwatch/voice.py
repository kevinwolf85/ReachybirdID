"""One text-only Aiden connection per app, owned by the listening thread."""
import base64
from collections import OrderedDict
from email.utils import parsedate_to_datetime
import json
import math
import re
import time
from urllib.parse import urlsplit

import httpx
import numpy as np
from reachy_mini.apps.sources.hf_auth import get_hf_token as get_token
from scipy.signal import resample_poly
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

ALLOCATOR = "https://pollen-robotics-reachy-mini-realtime-url.hf.space/session"
IDLE_SECONDS = 90
MAX_AUDIO_BYTES = 320000


class VoiceError(Exception):
    """Safe for the journal. Never expose session URLs or credentials."""


def normalized(text):
    return re.sub(r"[^\w]", "", text.casefold())


def retry_delay(value, fallback):
    if not value:
        return fallback
    try:
        delay = int(value) if value.strip().isdigit() else parsedate_to_datetime(value).timestamp() - time.time()
        return max(1, math.ceil(delay))
    except (TypeError, ValueError, OverflowError, OSError):
        return fallback


class Aiden:
    def __init__(self):
        self.ws = None
        self.last_use = 0
        self.retry_at = 0
        self.backoff = 60
        self.cache = OrderedDict()

    def close(self):
        ws, self.ws = self.ws, None
        if ws is not None:
            ws.close()

    def expire(self):
        if self.ws is not None and time.monotonic() - self.last_use >= IDLE_SECONDS:
            self.close()

    def remaining(self):
        return max(0, math.ceil(self.retry_at - time.monotonic()))

    def pause(self, headers):
        delay = retry_delay(headers.get("Retry-After"), self.backoff)
        self.retry_at = time.monotonic() + delay
        self.backoff = min(900, self.backoff * 2)
        raise VoiceError("Aiden is cooling down.")

    def open(self, hardware_id):
        token = get_token()
        if not token:
            raise VoiceError("Sign in to Hugging Face in Reachy Mini Control for Aiden.")
        auth = "Bearer " + token
        response = httpx.post(ALLOCATOR, headers={"X-Reachy-Mini-Authorization": auth,
                              "User-Agent": "Reachy-Birdwatch/1.4"},
                              json={"hardware_id": hardware_id} if hardware_id else {}, timeout=8)
        if response.status_code in (429, 503):
            self.pause(response.headers)
        if response.status_code != 200:
            raise VoiceError(f"Reachy voice session unavailable (HTTP {response.status_code}).")
        target = urlsplit(response.json()["connect_url"])
        if target.scheme not in ("wss", "https") or not target.path.endswith("/realtime") or target.username:
            raise VoiceError("Unexpected Reachy voice session address.")
        try:
            self.ws = connect(target._replace(scheme="wss").geturl(),
                              additional_headers={"Authorization": auth, "OpenAI-Beta": "realtime=v1"},
                              open_timeout=8, close_timeout=1)
        except InvalidStatus as exc:
            if exc.response.status_code in (429, 503):
                self.pause(exc.response.headers)
            raise
        pcm = {"type": "audio/pcm", "rate": None}
        self.ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "instructions": "Read only the newest supplied sentence verbatim in English. Never add comments or change the species name.",
            "audio": {"input": {"format": pcm}, "output": {"format": pcm, "voice": "Aiden"}},
            "tools": []}}))

    def request(self, name, hardware_id, stop, confirmed=False):
        self.expire()
        ready = self.ws is not None and self.ws.close_code is None
        if not ready:
            self.open(hardware_id)
        phrase = f"I hear {'an' if name[0].lower() in 'aeiou' else 'a'} {name}"
        phrase += ", and I can see one too!" if confirmed else "!"
        parts = bytearray()
        transcript = ""
        deadline = time.monotonic() + 20
        sent = False
        while not stop.is_set() and time.monotonic() < deadline:
            if ready and not sent:
                self.ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": phrase}]}}))
                self.ws.send(json.dumps({"type": "response.create"}))
                sent = True
            try:
                event = json.loads(self.ws.recv(timeout=.5))
            except TimeoutError:
                continue
            kind = event["type"]
            if kind == "session.updated":
                ready = True
            elif kind == "error":
                error = event.get("error") or {}
                if re.search(r"rate.limit|quota|429|too many", str(error), re.I):
                    self.pause({})
                raise VoiceError("Reachy voice service rejected the request.")
            elif not sent:
                continue
            elif kind in ("response.output_audio.delta", "response.audio.delta"):
                parts.extend(base64.b64decode(event["delta"], validate=True))
                if len(parts) > MAX_AUDIO_BYTES:
                    raise VoiceError("Unexpectedly long voice response.")
            elif kind in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
                transcript = event.get("transcript", "")
            elif kind == "response.done":
                response = event.get("response") or {}
                if response.get("status", "completed") != "completed":
                    if re.search(r"rate.limit|quota|429|too many", str(response.get("status_details")), re.I):
                        self.pause({})
                    raise VoiceError("Aiden did not finish speaking.")
                if transcript and normalized(name) not in normalized(transcript):
                    raise VoiceError("Aiden changed the name. Try Say name again.")
                if parts and len(parts) % 2 == 0:
                    return bytes(parts)
                raise VoiceError("Aiden returned no audio.")
        raise VoiceError("Aiden timed out.")

    def cached(self, name, confirmed=False):
        return (name, confirmed) in self.cache

    def synthesize(self, name, hardware_id, stop, confirmed=False):
        key = (name, confirmed)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.remaining():
            raise VoiceError("Aiden is cooling down.")
        try:
            data = self.request(name, hardware_id, stop, confirmed)
        except Exception as exc:
            self.close()
            if isinstance(exc, VoiceError):
                raise
            self.retry_at = time.monotonic() + 30
            raise VoiceError(f"Aiden unavailable ({type(exc).__name__}).") from None
        self.last_use = time.monotonic()
        self.backoff = 60
        self.cache[key] = data
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return data

    def announce(self, robot, name, stop, confirmed=False):
        data = self.synthesize(name, robot.client.get_status(wait=False).hardware_id, stop, confirmed)
        if stop.is_set():
            return 0
        audio = np.frombuffer(data, dtype="<i2").astype("f") / 32768
        robot.media.push_audio_sample(resample_poly(audio, robot.media.get_output_audio_samplerate(), 16000))
        return len(audio) / 16000
