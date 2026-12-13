"""Real-time meeting transcriber.

Pipeline: sounddevice input -> silero-vad utterance boundaries -> bounded
utterance queue -> faster-whisper (CPU int8) -> on_segment callbacks.
Latency target: a finished sentence appears ~1 s after it is spoken.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, List, Optional

import numpy as np

TARGET_RATE = 16000
MAX_UTTERANCE_S = 15.0      # hard cut keeps latency bounded
MIN_UTTERANCE_S = 0.35      # shorter blips are noise


class LiveTranscriber:
    """One instance per meeting session."""

    def __init__(
        self,
        model_name: str = "small",
        language: Optional[str] = "ru",
        device_index: Optional[int] = None,
        on_segment: Optional[Callable[[str, float, float], None]] = None,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model_name = model_name
        self.language = language
        self.device_index = device_index
        self.on_segment = on_segment
        self.on_log = on_log or (lambda msg: None)

        self._model = None
        self._vad = None
        self._stream = None
        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._utt_q: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue()
        self._threads: List[threading.Thread] = []
        self._stop = threading.Event()
        self.running = False
        self.started_at = 0.0

        # VAD bookkeeping (guarded by the audio thread only)
        self._in_utterance = False
        self._utt_buffer: List[np.ndarray] = []
        self._utt_start_ts = 0.0
        self._cursor = 0.0  # seconds of audio seen since start

    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        try:
            self.on_log(msg)
        except Exception:  # noqa: BLE001 — logging must never kill audio
            pass

    def start(self) -> None:
        if self.running:
            return
        self._start_core()

        import sounddevice as sd

        def _cb(indata, frames, _time_info, status):
            if status:
                self._log(f"audio: {status}")
            self._audio_q.put(indata[:, :1].copy())

        self._stream = sd.InputStream(
            samplerate=TARGET_RATE,
            channels=1,
            dtype="float32",
            device=self.device_index,
            blocksize=512,
            callback=_cb,
        )
        try:
            self._stream.start()
        except Exception:
            self.stop()
            raise
        src = "default device" if self.device_index is None else f"device {self.device_index}"
        self._log(f"Listening on {src}. Speak; finished sentences appear below.")

    def _start_core(self) -> None:
        """Load model/VAD and start worker threads (no mic needed)."""
        if self.running:
            return
        from silero_vad import VADIterator, load_silero_vad

        self._log(f"Loading live model faster-whisper/{self.model_name} (cpu, int8)...")
        t0 = time.time()
        from faster_whisper import WhisperModel
        self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        self._log(f"Live model ready in {time.time() - t0:.1f}s")

        self._vad = VADIterator(
            load_silero_vad(),
            sampling_rate=TARGET_RATE,
            threshold=0.5,
            min_silence_duration_ms=500,
            speech_pad_ms=150,
        )
        self._stop.clear()
        self._cursor = 0.0
        self.started_at = time.time()

        self._threads = [
            threading.Thread(target=self._vad_loop, daemon=True, name="nc-vad"),
            threading.Thread(target=self._worker_loop, daemon=True, name="nc-live-tt"),
        ]
        for t in self._threads:
            t.start()
        self.running = True

    def stop(self) -> None:
        if not self.running and self._stream is None:
            return
        self.running = False
        self._stop.set()
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        finally:
            self._stream = None
            for t in self._threads:
                t.join(timeout=3)
            self._threads = []
            self._model = None
            self._vad = None
            self._log(f"Session ended after {int(time.time() - self.started_at)}s.")

    # ------------------------------------------------------------------
    def _vad_loop(self) -> None:
        import torch
        window = 512
        leftover = np.zeros(0, dtype=np.float32)
        while not self._stop.is_set():
            try:
                block = self._audio_q.get(timeout=0.25)
            except queue.Empty:
                continue
            leftover = np.concatenate((leftover, block.reshape(-1)))
            pos = 0
            while pos + window <= len(leftover):
                chunk = leftover[pos: pos + window]
                pos += window
                self._cursor += window / TARGET_RATE
                if self._in_utterance:
                    self._utt_buffer.append(chunk)
                event = self._vad(torch.from_numpy(chunk).float())
                if event and "start" in event and not self._in_utterance:
                    self._in_utterance = True
                    # speech_pad shifts start back; clamp to what we have
                    self._utt_start_ts = max(self._cursor - window / TARGET_RATE, 0.0)
                    self._utt_buffer = [chunk]
                elif self._in_utterance:
                    dur = self._cursor - self._utt_start_ts
                    ended = bool(event) and "end" in event
                    if ended or dur >= MAX_UTTERANCE_S:
                        if ended:
                            self._vad.reset_states()
                        self._emit(dur)
                        self._in_utterance = False
            leftover = leftover[pos:]
        if self._in_utterance and self._utt_buffer:
            self._emit(self._cursor - self._utt_start_ts)

    def _emit(self, duration: float) -> None:
        audio = np.concatenate(self._utt_buffer)
        self._utt_buffer = []
        if duration >= MIN_UTTERANCE_S:
            self._utt_q.put((self._utt_start_ts, audio))

    def _worker_loop(self) -> None:
        while not self._stop.is_set() or not self._utt_q.empty():
            try:
                start_ts, audio = self._utt_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if self._model is None:
                continue
            try:
                segments, _info = self._model.transcribe(
                    audio,
                    language=self.language or None,
                    beam_size=1,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                text = " ".join(s.text.strip() for s in segments).strip()
            except Exception as e:  # noqa: BLE001 — one bad utterance must live on
                self._log(f"transcribe failed: {e}")
                continue
            if text and self.on_segment is not None:
                try:
                    self.on_segment(text, start_ts, start_ts + len(audio) / TARGET_RATE)
                except Exception:  # noqa: BLE001
                    pass
