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

Open Reachy Mini Control, connect to your robot and sign in to Hugging Face. In Discover apps search for `reachy_birdwatch` by `kevinwolf85`. Clear the Official and Private filters. Install, stop other running apps and start Birdwatch. See the [illustrated quick start](https://huggingface.co/spaces/kevinwolf85/reachy_birdwatch) for a first test. Leave clearance around the head. Open the app settings or visit [the local journal](http://reachy-mini.local:8042/) while the app runs. Stop it from Control. Use a trusted LAN because the journal has no login.

BirdNET checks a rolling three-second window every second. A top score of at least 0.70 triggers a tentative ID, a small turn toward the median bearing of the strongest high-frequency frames, and a spoken announcement. The head returns to center. Without a bearing, Reachy skips the turn. Repeat announcements and journal entries are suppressed for a minute. Reachy can turn again after eight seconds. Scores are not probabilities. Other noise, recordings and non-bird wildlife can produce misleading matches. The microphone array estimates direction, not distance or bird position.

The robot stores times, names, scores and requested head angles in `~/.local/share/reachy_birdwatch/journal.sqlite` using its own clock. Open the date picker to revisit earlier days. Entries persist until the database is removed. No audio or video is saved. The SDK may initialize camera hardware but Birdwatch never reads frames. Opening the guide requests the scientific name from English Wikipedia and the browser loads its image from Wikimedia. The journal, movement and classifier work offline. Aiden speech needs an internet connection and a Hugging Face sign-in on Reachy. The app sends the announcement text and normal session authentication including the hardware ID to the hosted Reachy service. Select a journal entry and choose **Say name** to request speech again. Photos are reference images, not sightings captured by Reachy.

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

The test uses recorded audio, synthetic bearings, real model inference, mocked speech audio, a temporary journal and MuJoCo pose feedback. It does not verify robot hardware or the published installation flow.

## Attribution

Includes the unmodified BirdNET Global 6K v2.4 model and labels from [birdnetlib 0.18.1](https://pypi.org/project/birdnetlib/0.18.1/) by the [BirdNET team](https://birdnet.cornell.edu/), Cornell Lab of Ornithology and Chemnitz University of Technology. The model is for noncommercial use under [CC BY-NC-SA 4.0](reachy_birdwatch/model/LICENSE). This distribution is for noncommercial use. Voice announcements use Aiden through the same Hugging Face realtime session service as the Reachy Mini Conversation app. Pronunciation and response time may vary.
