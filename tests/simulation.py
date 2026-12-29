"""Run against a local, media-disabled Reachy MuJoCo simulator only."""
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
from PIL import Image
from reachy_mini import ReachyMini
from scipy.signal import resample_poly

from reachy_birdwatch.main import ReachyBirdwatch, Detector, turn, bearing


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
    photos = sorted((Path(__file__).parent / "fixtures").glob("house-finch*.jpg"))
    media.get_frame.side_effect = [np.array(Image.open(p).convert("RGB"))[:, :, ::-1] for p in photos]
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
              patch("reachy_birdwatch.voice.Aiden.synthesize", return_value=(audio*24000/np.max(abs(audio))).astype("<i2").tobytes()) as speak):
            app.run(proxy, app.stop_event)
        measure(proxy, -25)
        measure(proxy, 0)
        print("Measured yaw", observations)
        assert np.allclose(observations, [25, 0, -25, 0], atol=5)
    visits = app.journal()["visits"]
    print(visits, app.notice)
    assert len(visits) == 1 and visits[0]["name"] == "House Finch"
    assert visits[0]["confirmed"] and media.get_frame.call_count == 2
    assert app.journal("2000-01-01")["visits"] == []
    pcm = media.push_audio_sample.call_args.args[0]
    assert len(pcm) > 8000 and .05 < np.max(np.abs(pcm)) <= 1
    assert not app.notice
    speak.assert_called_once()
    assert speak.call_args.args[0] == "House Finch" and speak.call_args.args[3] is True
    print("Simulation passed")
