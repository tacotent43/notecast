from dataclasses import dataclass
import os
import shutil
import subprocess

import numpy as np
import torch

from utils.exceptions import AudioLoadError


@dataclass
class Audio:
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

        stdout = result.stdout
        result = None
        samples = np.frombuffer(stdout, dtype=np.float32).copy()
        del stdout
        if samples.size == 0:
            raise AudioLoadError(f"No audio stream decoded from {filepath!r}")

        self.waveform = torch.from_numpy(samples).unsqueeze(0)  # (1, N)
        self.sr = self.TARGET_SAMPLING_RATE
        return self
