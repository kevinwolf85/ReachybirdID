"""Offline tests. No voice quota, robot hardware or credentials required."""
import base64
from email.utils import formatdate
import json
import threading
import unittest
from unittest.mock import patch

from reachy_birdwatch.voice import Aiden, VoiceError, retry_delay


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.voice = Aiden()
        self.stop = threading.Event()
        self.clock = self.stub("time.monotonic")
        self.clock.return_value = 100
        self.stub("get_token").return_value = "test"
        self.post = self.stub("httpx.post")
        self.response = self.post.return_value
        self.response.status_code = 200
        self.response.headers = {}
        self.response.json.return_value = {"connect_url": "wss://example.org/realtime"}
        self.connect = self.stub("connect")
        self.ws = self.connect.return_value
        self.ws.close_code = None

    def stub(self, path):
        handle = patch("reachy_birdwatch.voice." + path)
        self.addCleanup(handle.stop)
        return handle.start()

    def say(self, name):
        return self.voice.synthesize(name, "test", self.stop)

    def reply(self, name, fresh=True):
        events = [{"type":"session.updated"}] if fresh else []
        events.extend([{"type":"response.output_audio.delta","delta":base64.b64encode(b"ab").decode()},
                       {"type":"response.output_audio_transcript.done","transcript":name},
                       {"type":"response.done"}])
        self.ws.recv.side_effect = map(json.dumps, events)

    def test_session_reuse_and_local_replay(self):
        for i, name in enumerate(["Steller's Jay", "Black-capped Chickadee", "Blue Jay"]):
            self.reply(name, not i)
            self.assertEqual(self.say(name), b"ab")
        for _ in range(100):
            self.assertEqual(self.say("Blue Jay"), b"ab")
        self.post.assert_called_once()
        self.connect.assert_called_once()
        sent = [json.loads(call.args[0]) for call in self.ws.send.call_args_list]
        self.assertEqual(sent[0]["session"]["audio"]["output"]["voice"], "Aiden")
        self.assertEqual(len(sent), 7)
        self.assertIn("Blue Jay", sent[-2]["item"]["content"][0]["text"])
        self.clock.return_value += 91
        self.voice.expire()
        self.ws.close.assert_called_once()

    def test_cooldown(self):
        self.reply("Jay")
        self.say("Jay")
        self.voice.close()
        self.response.status_code = 429
        self.response.headers = {"Retry-After":"123"}
        for _ in range(100):
            with self.assertRaises(VoiceError):
                self.say("Finch")
        self.assertEqual(self.voice.remaining(), 123)
        self.assertEqual(self.say("Jay"), b"ab")
        self.assertEqual(self.post.call_count, 2)
        self.clock.return_value += 124
        self.response.status_code = 200
        self.reply("Finch")
        self.assertEqual(self.say("Finch"), b"ab")
        self.assertEqual(self.post.call_count, 3)

    def test_confirmation_and_plain_replay_never_share_audio(self):
        name = "Blue Jay"
        self.reply(name)
        self.voice.synthesize(name, "test", self.stop, confirmed=True)
        self.assertFalse(self.voice.cached(name))
        self.reply(name, fresh=False)
        self.say(name)
        self.assertTrue(self.voice.cached(name, True))
        self.assertTrue(self.voice.cached(name, False))
        self.voice.synthesize(name, "test", self.stop, confirmed=True)
        self.say(name)
        sent = [json.loads(call.args[0]) for call in self.ws.send.call_args_list]
        phrases = [m["item"]["content"][0]["text"] for m in sent if "item" in m]
        self.assertEqual(phrases, ["I hear a Blue Jay, and I can see one too!", "I hear a Blue Jay!"])
        self.post.assert_called_once()
        self.connect.assert_called_once()

    def test_exponential_and_date(self):
        self.response.status_code = 429
        for delay in [60,120,240,480,900,900]:
            with self.assertRaises(VoiceError):
                self.say("Finch")
            self.assertEqual(self.voice.remaining(), delay)
            self.clock.return_value += delay
        with patch("time.time", return_value=1000):
            self.assertEqual(retry_delay(formatdate(1120, usegmt=True), 60), 120)
        self.assertEqual(retry_delay("invalid", 60), 60)

    def test_reject_mismatched_and_partial_audio(self):
        self.reply("Crow")
        with self.assertRaises(VoiceError):
            self.say("Finch")
        self.assertFalse(self.voice.cache)
        self.assertIsNone(self.voice.ws)
        self.ws.recv.side_effect = OSError("private-details")
        with self.assertRaises(VoiceError) as err:
            self.say("Finch")
        self.assertNotIn("private-details", str(err.exception))
        self.assertEqual(self.voice.remaining(), 30)

    def test_realtime_limit(self):
        self.ws.recv.side_effect = [json.dumps({"type":"error","error":{"code":"rate_limit_exceeded"}})]
        with self.assertRaises(VoiceError):
            self.say("Finch")
        self.assertEqual(self.voice.remaining(), 60)

    def test_cache_bound(self):
        with patch.object(self.voice, "request", return_value=b"ab"):
            for i in range(1000):
                self.say(str(i))
        self.assertEqual(len(self.voice.cache), 64)
        self.assertFalse(self.voice.cached("0"))

    def test_untrusted_endpoint(self):
        self.response.json.return_value = {"connect_url":"ws://example.org/realtime"}
        with self.assertRaises(VoiceError):
            self.say("Finch")
        self.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
