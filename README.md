---
title: Reachy Birdwatch
emoji: 🐦
colorFrom: green
colorTo: yellow
sdk: static
pinned: false
short_description: Identify bird calls and check for a matching bird on camera
tags:
 - reachy_mini
 - reachy_mini_python_app
license: cc-by-nc-sa-4.0
---

# Reachy Birdwatch

Birdwatch 1.4 runs on Reachy Mini Wireless. Reachy identifies a bird by sound, turns toward the call and checks for the same species on camera. A green **✓ Visually confirmed** badge marks matching entries. Both recognition steps work offline without a Mac.

## Installation and use

Open Reachy Mini Control, connect to your robot and sign in to Hugging Face. In Discover apps search for `reachy_birdwatch` by `kevinwolf85`. Clear the Official and Private filters. Install, stop other running apps and start Birdwatch. See the [illustrated quick start](https://huggingface.co/spaces/kevinwolf85/reachy_birdwatch) for a first test. Leave clearance around the head. Open the app settings or visit [the local journal](http://reachy-mini.local:8042/) while the app runs. Stop it from Control. Use a trusted LAN because the journal has no login.

BirdNET checks a rolling three-second window every second. A top score of at least 0.70 triggers a tentative ID, a small turn toward the median bearing of the strongest high-frequency frames, and a spoken announcement. The head returns to center. Without a bearing, Reachy skips the turn. Repeat announcements and journal entries are suppressed for a minute. Reachy can turn again after eight seconds. Scores are not probabilities. Other noise, recordings and non-bird wildlife can produce misleading matches. The microphone array estimates direction, not distance or bird position.

Already have Birdwatch? Stop it in Reachy Mini Control, choose **Update** when available, start it and refresh the journal. Earlier entries retain their audio results. The new badge only applies to detections made with visual checks.

## How visual confirmation works

For each new eligible detection, Birdwatch checks up to three camera frames, starting after the turn when a bearing is available. It uses the current view if there is no bearing. A local MobileDet model finds a bird (score ≥ 0.60) and a MobileNet V2 model independently names the strongest usable bird crop (score ≥ 0.70). The crop must be at least 32 pixels on its shorter side and 64 on its longer side. Two distinct frames must give the audio species as their top visual result within a two-second window. The bird in view may be a different individual from the one calling.

- **Match** — Aiden can say “I hear a House Finch, and I can see one too!” The entry keeps its badge even if speech is unavailable.
- **Anything else** — The original audio identification and announcement stand. Birdwatch skips unsupported species and tolerates an unavailable camera. A different bird, blocked view or low score can leave a sighting without a badge.

Of the 964 visual species labels, 846 share an exact scientific name with the bundled BirdNET labels. This measures coverage, not accuracy. Place Reachy indoors with a clear view of a nearby, well-lit feeder. Distant birds can be too small in the wide-angle view. A recording without a visible bird is a good audio-only check.

## Journal and privacy

The robot stores times, names, audio scores, requested angles and match flags in `~/.local/share/reachy_birdwatch/journal.sqlite`. Use the date picker to revisit earlier days. Entries persist until the database is removed. Birdwatch processes frames only during a check and never saves or uploads microphone audio or camera images. The SDK manages the camera stream. The guide requests the scientific name from English Wikipedia and displays a Wikimedia reference image.

Aiden needs an internet connection and Hugging Face sign-in on Reachy. The hosted service receives one announcement text per uncached request and normal session authentication including the hardware ID. A confirmed announcement tells the service that the species was also seen. Choose **Say name** to replay the selected entry. Confirmed and audio-only speech are cached separately.

## Speech and rate limits

New species names are generated on demand. Birdwatch shares a text-only realtime connection across announcements and releases it after 90 idle seconds. It retains only the 64 most recently used successful speech clips in memory. Restarting clears them. Microphone samples never enter that cache. Earlier versions' bundled recordings are unused and excluded from the installed package.

| What you see | What to do |
| --- | --- |
| Replay · Aiden | This generated name can play locally even during a hosted cooldown. |
| Voice paused | Birdwatch will not request new names until the countdown ends. Then select Say name. There is no automatic retry loop. |
| Replay in … | The journal limits manual requests to one every 12 seconds. This is independent of the service quota. |
| Waiting for microphone | Check the input in Control and stop any competing audio app. |
| Missing bird photo | The online guide is optional. Try selecting the entry again once connected. |

When the allocator returns HTTP 429 or 503, the app honors Retry-After in seconds or HTTP date format. Without a usable header, the first wait is 60 seconds. Repeated limits double the wait up to 15 minutes. A successful generation resets the backoff. Quotas are controlled by the service and can outlast the timer. Auto-announcements skipped during cooldown stay in the journal. Use replay to request them later.

## Deployment boundaries

This is a community app for a single robot on a trusted LAN. Journal data is local, unencrypted and retained until deleted. Anyone with network access to port 8042 can read the journal or request speech for an existing entry. Do not forward that port to the internet. The app is not a continuous audio recorder. It can miss calls during motion, network waits and playback. Predictions can include non-bird sounds or wildlife.

## Development

Target environment is Wireless SDK 1.16, Python 3.11–3.14, Linux ARM64. Install into a clean virtual environment with `pip install -e '.[sim]'`. Use `reachy-mini-app-assistant check .` for validation. For the regression test, download [BirdNET Analyzer's two-minute example](https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/birdnet_analyzer/example/soundscape.wav) as soundscape.wav. Start the simulator in a separate terminal.

```sh
reachy-mini-daemon --sim --headless --no-media --no-nfc --fastapi-host 127.0.0.1 --fastapi-port 18127 --autostart
python -m unittest discover -s tests
python tests/simulation.py soundscape.wav
```

The simulation pairs recorded audio with two sample photos, synthetic bearings, real model inference, mocked speech, a temporary journal and MuJoCo pose feedback. Hardware camera timing and outdoor accuracy require separate field testing.

## Attribution

Includes the unmodified BirdNET Global 6K v2.4 model and labels from [birdnetlib 0.18.1](https://pypi.org/project/birdnetlib/0.18.1/) by the [BirdNET team](https://birdnet.cornell.edu/), Cornell Lab of Ornithology and Chemnitz University of Technology. The model is for noncommercial use under [CC BY-NC-SA 4.0](reachy_birdwatch/model/LICENSE). This distribution is for noncommercial use. Voice announcements use Aiden through the same Hugging Face realtime session service as the Reachy Mini Conversation app. Pronunciation and response time may vary.

The two unmodified quantized vision models and `inat_bird_labels.txt` come from [Google Coral test_data](https://github.com/google-coral/test_data/tree/104342d2d3480b3e66203073dac24f4e2dbb4c41) with its [Apache 2.0 license](reachy_birdwatch/vision_models/LICENSE). Test photos [House Finch](https://commons.wikimedia.org/wiki/File:House_Finch_(30560433337).jpg) and [House Finch (male)](https://commons.wikimedia.org/wiki/File:House_Finch_(male)_(23934285480).jpg) are public-domain images from Shenandoah National Park via Wikimedia Commons. They are excluded from the robot package.
