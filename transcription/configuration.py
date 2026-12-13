from dataclasses import dataclass, field

import torch


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Configuration:
    # add new models
    device: str = field(default_factory=_default_device)
    modelName: str = "openai/whisper-large-v3-turbo"
    chunkSize: int = 30
    batchSize: int = 16
    dataType: str = "torch.float16"

    _dtype_map = {
        "torch.float16": torch.float16,
        "torch.float32": torch.float32,
        "torch.bfloat16": torch.bfloat16,
    }

    dType: torch.dtype = None

    def __post_init__(self):
        self.dType = self._dtype_map[self.dataType]
