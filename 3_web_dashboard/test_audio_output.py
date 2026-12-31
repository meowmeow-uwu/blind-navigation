import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from backend.audio_output import playback_wav


class AudioOutputTests(unittest.TestCase):
    def test_volume_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "speech.wav"
            with wave.open(str(source), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(np.array([0, 1000, -1000], dtype="<i2").tobytes())

            def peak(path):
                with wave.open(str(path), "rb") as reader:
                    return int(np.max(np.abs(np.frombuffer(reader.readframes(3), dtype="<i2"))))

            self.assertEqual(peak(playback_wav(source, 0)), 0)
            self.assertEqual(peak(playback_wav(source, 100)), 4000)
            self.assertEqual(peak(playback_wav(source, 50)), 2000)
            self.assertEqual(peak(source), 1000)
            self.assertEqual(peak(playback_wav(source, 50, normalize=False)), 500)


if __name__ == "__main__":
    unittest.main()
