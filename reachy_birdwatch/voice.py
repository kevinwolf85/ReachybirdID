"""Generate PCM locally. Only the listening thread calls this module."""
import ctypes as c
from pathlib import Path
from zipfile import ZipFile
from functools import lru_cache

import espeakng_loader
import numpy as np
from scipy.signal import resample_poly


@lru_cache(maxsize=1)
def engine():
    lib = espeakng_loader.load_library()
    rate = lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0)
    if rate <= 0 or lib.espeak_SetVoiceByName(b"en-us"):
        raise RuntimeError("Speech initialization failed")
    return lib, rate


def announce(media, name, label_index):
    with ZipFile(Path(__file__).parent / "model/aiden.zip") as clips:
        key = f"{label_index}.pcm"
        if key in clips.namelist():
            pcm = np.frombuffer(clips.read(key), dtype="<i2").astype("f") / 32768
            rate = media.get_output_audio_samplerate()
            media.push_audio_sample(resample_poly(pcm, rate, 16000))
            return len(pcm) / 16000

    lib, rate = engine()
    parts = []

    @c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
    def collect(data, count, events):
        if data and count:
            parts.append(c.string_at(data, 2 * count))
        return 0

    lib.espeak_SetSynthCallback(collect)
    phrase = f"I hear {('an' if name[0].lower() in 'aeiou' else 'a')} {name}!".encode()
    if lib.espeak_Synth(phrase, c.c_size_t(len(phrase)+1), 0, 1, 0, 1, None, None) or not parts:
        raise RuntimeError("No speech generated")
    pcm = np.frombuffer(b"".join(parts), dtype="<i2").astype("f") / 45000
    output = media.get_output_audio_samplerate()
    audio = resample_poly(pcm, output, rate)
    media.push_audio_sample(audio)
    return len(audio) / output
