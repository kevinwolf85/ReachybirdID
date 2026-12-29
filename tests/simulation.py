"""Run against a local, media-disabled Reachy MuJoCo simulator only."""
import base64
import json
import math
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.request import urlopen
import wave

import numpy as np
from reachy_mini import ReachyMini
from scipy.signal import resample_poly

from reachy_birdwatch.main import LABELS, ReachyBirdwatch, Detector, turn, bearing
from reachy_birdwatch.voice import synthesize

assert bearing([(1, None)]) is None
assert bearing([(1, .1), (.8, 2), (.7, 2), (.6, 2)]) == 2
port = 18127
with urlopen(f"http://127.0.0.1:{port}/api/daemon/status", timeout=3) as response:
    state = json.load(response)
if not state["simulation_enabled"] or not state["no_media"] or state["mockup_sim_enabled"]:
    raise RuntimeError("Expected a media-disabled MuJoCo simulation")

with wave.open(sys.argv[1]) as wav:
    assert wav.getparams()[:3] == (1, 2, 48000)
    wav.setpos(9 * 48000)
    data = np.frombuffer(wav.readframes(144000), dtype="<i2")
    audio = resample_poly(data.astype("f") / 32768, 1, 3)

assert Detector().detect(np.zeros(48000, "f"), 16000) is None
with TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)):
    app = ReachyBirdwatch()
    media = Mock()
    media.get_input_audio_samplerate.return_value = 16000
    media.get_output_audio_samplerate.return_value = 16000
    media.get_DoA.return_value = (math.pi / 4, False)
    chunks = iter(np.split(np.column_stack([audio, audio]), 150))

    def sample():
        chunk = next(chunks, None)
        if chunk is None:
            app.stop_event.set()
        return chunk

    media.get_audio_sample.side_effect = sample
    with ReachyMini(connection_mode="localhost_only", port=port, media_backend="no_media") as robot:
        observations = []

        def measure(r, yaw):
            turn(r, yaw)
            time.sleep(.35)
            pose = r.get_current_head_pose()
            observations.append(math.degrees(math.atan2(pose[1, 0], pose[0, 0])))

        proxy = Mock(media=media, goto_target=robot.goto_target, get_current_head_pose=robot.get_current_head_pose)
        with (patch("reachy_birdwatch.main.turn", measure),
              patch("reachy_birdwatch.main.urlopen", side_effect=OSError),
              patch("reachy_birdwatch.voice.synthesize", return_value=(audio*24000/np.max(abs(audio))).astype("<i2").tobytes()) as speak):
            app.run(proxy, app.stop_event)
        measure(proxy, -25)
        measure(proxy, 0)
        print("Measured yaw", observations)
        assert np.allclose(observations, [25, 0, -25, 0], atol=5)
    visits = app.journal()["visits"]
    print(visits, app.notice)
    assert len(visits) == 1 and visits[0]["name"] == "House Finch"
    assert app.journal("2000-01-01")["visits"] == []
    pcm = media.push_audio_sample.call_args.args[0]
    assert len(pcm) > 8000 and .05 < np.max(np.abs(pcm)) <= 1
    assert not app.notice
    assert speak.call_args.args[0] == "House Finch"
    print("Simulation passed")

with (patch("reachy_birdwatch.voice.get_token", return_value="test"),
      patch("reachy_birdwatch.voice.httpx.post") as allocate,
      patch("reachy_birdwatch.voice.connect") as connect):
    allocate.return_value.status_code = 200
    allocate.return_value.json.return_value = {"connect_url": "wss://example.org/realtime"}
    ws = connect.return_value.__enter__.return_value
    for i in (1749, 4771, 6000):
        name = LABELS[i].split("_", 1)[1]
        ws.recv.side_effect = map(json.dumps, [
            {"type":"session.updated"},
            {"type":"response.output_audio.delta","delta":base64.b64encode(b"ab").decode()},
            {"type":"response.output_audio_transcript.done","transcript":name},
            {"type":"response.done"}])
        assert synthesize(name, "test", Mock(is_set=lambda:False)) == b"ab"
        sent = [json.loads(c.args[0]) for c in ws.send.call_args_list[-3:]]
        assert sent[0]["session"]["audio"]["output"]["voice"] == "Aiden"
        assert name in sent[1]["item"]["content"][0]["text"]
    print("Dynamic voice protocol passed")
