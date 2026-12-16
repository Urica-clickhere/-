import io
import subprocess
import unittest
from unittest.mock import patch
import wave

from voice_security import tts


def wav_bytes(pcm):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return out.getvalue()


class TTSTests(unittest.TestCase):
    def test_reply_only_passed_via_stdin(self):
        reply = "我在听，您愿意继续说吗？"
        audio = wav_bytes(b"\x08\x00" * 320)
        with patch.object(tts, "_powershell", return_value="powershell.exe"), \
                patch.object(tts.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, stdout=audio)
            self.assertEqual(tts.synthesize(reply), audio)
            command = run.call_args.args[0]
            options = run.call_args.kwargs
            self.assertNotIn(reply, " ".join(command))
            self.assertEqual(options["input"], reply.encode("utf-8"))
            self.assertEqual(options["stdout"], subprocess.PIPE)
            self.assertEqual(options["stderr"], subprocess.DEVNULL)
            self.assertGreater(options["timeout"], 0)

    def test_bad_input_never_starts_an_engine(self):
        with patch.object(tts.subprocess, "run") as run:
            for text in (None, b"test", "", "   ", "句" * 401, "\ud800"):
                with self.assertRaises(tts.Unavailable):
                    tts.synthesize(text)
            run.assert_not_called()

    def test_failures_never_return_an_invalid_wave(self):
        audio = wav_bytes(b"\x08\x00" * 320)
        with patch.object(tts, "_powershell", return_value="powershell.exe"), \
                patch.object(tts.subprocess, "run") as run:
            for code, body in [(1, audio), (0, b"RIFF"), (0, audio[:-1]),
                               (0, wav_bytes(bytes(320))), (0, b"diagnostic")]:
                run.return_value = subprocess.CompletedProcess([], code, stdout=body)
                with self.assertRaises(tts.Unavailable):
                    tts.synthesize("您好。")
            for error in (OSError("internal"), subprocess.TimeoutExpired("internal", 15)):
                run.side_effect = error
                with self.assertRaises(tts.Unavailable) as ex:
                    tts.synthesize("您好。")
                self.assertNotIn("internal", str(ex.exception))

    def test_cache_recovers_after_temporary_failure(self):
        with patch.object(tts, "_next_probe", 0.0), patch.object(tts, "_ready", False), \
                patch.object(tts, "time") as clock, patch.object(tts, "synthesize") as synth:
            synth.side_effect = [tts.Unavailable(), b"ok"]
            clock.monotonic.return_value = 100.0
            self.assertFalse(tts.available())
            self.assertFalse(tts.available())
            self.assertEqual(synth.call_count, 1)
            clock.monotonic.return_value = 131.0
            self.assertTrue(tts.available())
            clock.monotonic.return_value = 400.0
            self.assertTrue(tts.available())
            self.assertEqual(synth.call_count, 2)

    def test_local_voice_when_installed(self):
        if not tts.available():
            self.skipTest("Local zh-CN WinRT voice unavailable")
        audio = tts.synthesize("好，您慢慢想。")
        with wave.open(io.BytesIO(audio), "rb") as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth()), (1, 2))
            self.assertGreaterEqual(w.getframerate(), 8000)
            self.assertGreater(w.getnframes(), w.getframerate() // 4)
            self.assertTrue(any(w.readframes(w.getnframes())))


if __name__ == "__main__":
    unittest.main()
