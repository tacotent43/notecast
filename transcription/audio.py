from dataclasses import dataclass
import os
import shutil
import subprocess

import numpy as np
import torch

from utils.exceptions import AudioLoadError


@dataclass
class Audio:
    """
    Loads audio through an ffmpeg subprocess.

    torchaudio's own backends are unreliable across platforms (the ffmpeg
    backend is tied to a specific libav ABI, soundfile misses m4a/mp4/mkv),
    so we decode straight to 16 kHz mono float32 PCM through the ffmpeg CLI.
    That works with any ffmpeg version and covers every declared container
    (mp3, wav, m4a, flac, ogg, mp4, mkv, avi).
    """

    TARGET_SAMPLING_RATE: int = 16000

    waveform: torch.Tensor = None
    sr: int = TARGET_SAMPLING_RATE

    @staticmethod
    def _ffmpeg_binary() -> str:
        binary = os.environ.get("NOTECAST_FFMPEG") or shutil.which("ffmpeg")
        if not binary:
            raise AudioLoadError(
                "ffmpeg executable not found. Install ffmpeg "
                "(conda env ships it; or set NOTECAST_FFMPEG=/path/to/ffmpeg)."
            )
        return binary

    def load(self, filepath: str) -> "Audio":
        """
        Loads audio from file's path as 16 kHz mono float32 waveform.
        """
        if not os.path.isfile(filepath):
            raise AudioLoadError(f"Input file not found: {filepath}")

        result = subprocess.run(
            [
                self._ffmpeg_binary(),
                "-nostdin",
                "-v", "error",
                "-i", filepath,
                "-vn",                      # drop video streams
                "-ac", "1",                 # mono
                "-ar", str(self.TARGET_SAMPLING_RATE),
                "-f", "f32le",              # raw float32 PCM
                "pipe:1",
            ],
            capture_output=True,
        )
        if result.returncode != 0:
            raise AudioLoadError(
                f"ffmpeg failed to decode {filepath!r}: "
                f"{result.stderr.decode(errors='replace').strip()}"
            )

        samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
        if samples.size == 0:
            raise AudioLoadError(f"No audio stream decoded from {filepath!r}")

        self.waveform = torch.from_numpy(samples).unsqueeze(0)  # (1, N)
        self.sr = self.TARGET_SAMPLING_RATE
        return self
