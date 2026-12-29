---
title: Reachy Birdwatch
emoji: 🐦
colorFrom: green
colorTo: yellow
sdk: static
pinned: false
short_description: Listen for birds, announce calls and keep a daily journal
tags:
 - reachy_mini
 - reachy_mini_python_app
license: cc-by-nc-sa-4.0
---

# Reachy Birdwatch

A standalone app for Reachy Mini Wireless. With the app running, place the robot indoors near an open window. No Mac, microphone server, API key or cloud inference is required.

## Installation and use

Once the Space is published, open Reachy Mini Control, find Reachy Birdwatch in Apps, install it and start it. This replaces the currently running app. Leave clearance around the head. Open the app settings or visit [the local journal](http://reachy-mini.local:8042/) while the app runs. Stop it from Control. Use a trusted LAN because the journal has no login.

BirdNET checks a rolling three-second window every second. A top score of at least 0.70 triggers a tentative ID, a small turn toward the median bearing of the strongest high-frequency frames, and a spoken announcement. The head returns to center. Without a bearing, Reachy skips the turn. Repeat announcements and journal entries are suppressed for a minute. Reachy can turn again after eight seconds. Scores are not probabilities. Other noise, recordings and non-bird wildlife can produce misleading matches. The microphone array estimates direction, not distance or bird position.

The robot stores times, names, scores and requested head angles in `~/.local/share/reachy_birdwatch/journal.sqlite` using its own clock. Open the date picker to revisit earlier days. Entries persist until the database is removed. No audio or video is saved. The SDK may initialize camera hardware but Birdwatch never reads frames. Opening the guide requests the scientific name from English Wikipedia and the browser loads its image from Wikimedia. Without internet the journal, movement, speech and classifier still work. Photos are reference images, not sightings captured by Reachy.

## Publish the prepared Space

Create a static Hugging Face Space named `reachy_birdwatch`. Upload this project at its root, including the full model and README metadata. Use the Hugging Face CLI from the project directory after signing in with `hf auth login`.

```sh
hf upload YOUR_ACCOUNT/reachy_birdwatch . . --repo-type space --exclude ".git/*" "*/__pycache__/*"
```

Verify that the Space has both Reachy tags and that the model file is approximately 52 MB. Check the app in Reachy Mini Control. [Official app workflow](https://huggingface.co/docs/reachy_mini/main/en/SDK/apps).

## Development

Target environment is Wireless SDK 1.16, Python 3.11–3.14, Linux ARM64. Install into a clean virtual environment with `pip install -e '.[sim]'`. Use `reachy-mini-app-assistant check .` for validation. For the regression test, download [BirdNET Analyzer's two-minute example](https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/birdnet_analyzer/example/soundscape.wav) as soundscape.wav. Start the simulator in a separate terminal.

```sh
reachy-mini-daemon --sim --headless --no-media --no-nfc --fastapi-host 127.0.0.1 --fastapi-port 18127 --autostart
python tests/simulation.py soundscape.wav
```

The test uses recorded audio, synthetic bearings, real model inference, captured speech PCM, a temporary journal and MuJoCo pose feedback. It does not verify robot hardware or the published installation flow.

## Attribution

Includes the unmodified BirdNET Global 6K v2.4 model and labels from [birdnetlib 0.18.1](https://pypi.org/project/birdnetlib/0.18.1/) by the [BirdNET team](https://birdnet.cornell.edu/), Cornell Lab of Ornithology and Chemnitz University of Technology. The model is for noncommercial use under [CC BY-NC-SA 4.0](reachy_birdwatch/model/LICENSE). This distribution is for noncommercial use. For 89 species including Black-capped Chickadee, Birdwatch plays offline Aiden clips synthesized with [Qwen3-TTS CustomVoice](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit). The bundled ZIP stores 16 kHz mono signed 16-bit PCM by zero-based label index. Other species use eSpeak NG via espeakng-loader. Wikipedia excerpts are [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/). Follow the linked article to see image authors and individual licenses.
