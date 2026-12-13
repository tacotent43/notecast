# from logging import Logger
import ctypes
import gc
import sys

import transformers
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from transcription.engines.base_engine import BaseEngine

_DTYPE_KWARG = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"


def release_free_memory() -> None:
    gc.collect()
    if sys.platform == "darwin":
        try:
            ctypes.CDLL(None).malloc_zone_pressure_relief(None, 0)
        except (OSError, AttributeError):
            pass


class WhisperEngine(BaseEngine):
    def loadModel(self) -> None:
        self.processor = WhisperProcessor.from_pretrained(self.modelName)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.modelName,
            **{_DTYPE_KWARG: self.dType},
        ).to(self.device)

    def unloadModel(self) -> None:
        self.model = None
        self.processor = None
        release_free_memory()

        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

    def transcribeBatch(
        self,
        batch,
    ) -> str:
        assert self.processor is not None
        assert self.model is not None

        inputs = self.processor(
            batch,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )

        input_features = inputs.input_features.to(self.device).to(self.dType)

        attention_mask = None
        if len({int(chunk.shape[-1]) for chunk in batch}) > 1:
            attention_mask = getattr(inputs, "attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

        with torch.no_grad():
            predicted_ids = self.model.generate(
                input_features,
                attention_mask=attention_mask,
                language=self.language,
                task="transcribe",
                temperature=0.0,
            )

        batchText = self.processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True,
        )

        inputs = None
        input_features = None
        predicted_ids = None
        gc.collect()

        # maybe do here something with MPS?
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()

        return " ".join(batchText)
