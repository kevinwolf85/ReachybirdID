"""Request Aiden speech from Reachy's hosted realtime backend, text input only."""
import base64
import json
import re
import time
from urllib.parse import urlsplit

import httpx
from reachy_mini.apps.sources.hf_auth import get_hf_token as get_token
import numpy as np
from scipy.signal import resample_poly
from websockets.sync.client import connect

ALLOCATOR = "https://pollen-robotics-reachy-mini-realtime-url.hf.space/session"


class VoiceError(Exception):
    """Safe to show in the journal. Never expose session URLs or credentials."""


def normalized(text):
    return re.sub(r"[^\w]", "", text.casefold())


def synthesize(name, hardware_id, stop):
    token = get_token()
    if not token:
        raise VoiceError("Sign in to Hugging Face in Reachy Mini Control for Aiden.")
    auth = "Bearer " + token
    response = httpx.post(ALLOCATOR, headers={"X-Reachy-Mini-Authorization": auth,
                          "User-Agent": "Reachy-Birdwatch/1.2"},
                          json={"hardware_id": hardware_id} if hardware_id else {}, timeout=10)
    if response.status_code != 200:
        raise VoiceError(f"Reachy voice session unavailable (HTTP {response.status_code}).")
    url = response.json()["connect_url"]
    target = urlsplit(url)
    if target.scheme not in ("wss", "https") or not target.path.endswith("/realtime") or target.username:
        raise VoiceError("Unexpected Reachy voice session address.")
    pcm = {"type": "audio/pcm", "rate": None}
    phrase = f"I hear {'an' if name[0].lower() in 'aeiou' else 'a'} {name}!"
    parts = bytearray()
    transcript = ""
    with connect(target._replace(scheme="wss").geturl(), additional_headers={"Authorization": auth, "OpenAI-Beta": "realtime=v1"},
                 open_timeout=10, close_timeout=1) as ws:
        ws.send(json.dumps({"type": "session.update", "session": {
            "type": "realtime", "instructions": "Read the supplied sentence verbatim in English. Never add comments or change the species name.",
            "audio": {"input": {"format": pcm}, "output": {"format": pcm, "voice": "Aiden"}},
            "tools": []}}))
        deadline = time.monotonic() + 25
        requested = False
        while not stop.is_set() and time.monotonic() < deadline:
            try:
                event = json.loads(ws.recv(timeout=.5))
            except TimeoutError:
                continue
            kind = event["type"]
            if kind == "session.updated" and not requested:
                requested = True
                ws.send(json.dumps({"type": "conversation.item.create", "item": {
                    "type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": phrase}]}}))
                ws.send(json.dumps({"type": "response.create"}))
            elif kind in ("response.output_audio.delta", "response.audio.delta"):
                parts.extend(base64.b64decode(event["delta"], validate=True))
                if len(parts) > 320000:
                    raise VoiceError("Unexpectedly long voice response.")
            elif kind in ("response.output_audio_transcript.done", "response.audio_transcript.done"):
                transcript = event.get("transcript", "")
            elif kind == "error":
                raise VoiceError("Reachy voice service rejected the request.")
            elif kind == "response.done":
                if transcript and normalized(name) not in normalized(transcript):
                    raise VoiceError("Aiden changed the name. Try Say name again.")
                if parts and len(parts) % 2 == 0:
                    return bytes(parts)
                raise VoiceError("Aiden returned no audio.")
    raise VoiceError("Aiden timed out.")


def announce(robot, name, stop):
    try:
        hardware_id = robot.client.get_status(wait=False).hardware_id
        data = synthesize(name, hardware_id, stop)
    except VoiceError:
        raise
    except Exception as exc:
        raise VoiceError(f"Aiden unavailable ({type(exc).__name__}).") from None
    if stop.is_set():
        return 0
    audio = np.frombuffer(data, dtype="<i2").astype("f") / 32768
    rate = robot.media.get_output_audio_samplerate()
    robot.media.push_audio_sample(resample_poly(audio, rate, 16000))
    return len(audio) / 16000
