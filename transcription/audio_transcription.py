import logging
import os
import time
from typing import Callable, Dict, List, Optional

from transcription.audio import Audio
from transcription.preprocessing.audio_preprocessor import AudioPreprocessor
from transcription.preprocessing.splitter import Splitter
from transcription.engines.whisper import WhisperEngine, release_free_memory
from transcription.configuration import Configuration


def _fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


# maybe inherit from AudioTranscription and rename to something like WhisperTranscription?
class AudioTranscription:
    """
    One AudioTranscription object is one session: the Whisper model is loaded
    once and reused for every file passed to transcribeFiles().
    """

    # add multimodel ability
    def __init__(
        self,
        config: Configuration,
        language,
        filepath: Optional[str] = None,
        stop_flag=None,
        logger: Optional[logging.Logger] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        file_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        self.filepath = filepath
        self.language = language
        self.stop_flag = stop_flag
        self.logger = logger
        self.progress_cb = progress_cb
        self.file_cb = file_cb

        self.audio = Audio()
        self.preprocessor = AudioPreprocessor()
        self.splitter = Splitter(
            chunkSize=config.chunkSize,
            batchSize=config.batchSize,
        )
        self.engine = WhisperEngine(
            modelName=config.modelName,
            language=self.language,
            dType=config.dType,
            device=config.device,
        )

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)

    def _stopped(self) -> bool:
        return self.stop_flag is not None and self.stop_flag.is_set()

    def stop(self) -> None:
        """Request a stop (safe to call from the UI thread)."""
        if self.stop_flag is not None:
            self.stop_flag.set()

    def transcribeFiles(
        self,
        filepaths: List[str],
        on_file_done: Optional[Callable[[str, str], object]] = None,
    ) -> Dict[str, str]:
        """
        Transcribes every file in the queue with a single model load.
        Returns {path: text} for successfully transcribed files.
        on_file_done(path, text) is called after each successful file
        (queue order is preserved; a failed file is logged and skipped).
        """
        started = time.time()
        total_files = len(filepaths)
        results: Dict[str, str] = {}

        self._log(
            f"Stage 1/5 — loading model: {self.engine.modelName} "
            f"(device={self.engine.device}, dtype={self.engine.dType})"
        )
        t0 = time.time()
        self.engine.loadModel()
        self._log(f"Model loaded in {time.time() - t0:.1f} s")

        batches_done = 0
        batches_total = 0
        try:
            for file_num, path in enumerate(filepaths, start=1):
                if self._stopped():
                    self._log(f"Stopped on user request before file {file_num}/{total_files}")
                    break

                tag = f"[file {file_num}/{total_files}]"
                if self.file_cb is not None:
                    self.file_cb(file_num, total_files, os.path.basename(path))

                try:
                    self._log(f"{tag} Stage 2/5 — decoding audio: {path}")
                    t0 = time.time()
                    self.preprocessor.prepare(self.audio.load(path))
                    duration = self.audio.waveform.shape[-1] / self.audio.sr
                    self._log(
                        f"{tag} Decoded {_fmt_duration(duration)} of audio in "
                        f"{time.time() - t0:.1f} s (mono, {self.audio.sr} Hz)"
                    )

                    batches = self.splitter.split(self.audio.waveform)
                    # waveform is fully copied into chunks now — don't keep it
                    # resident for the whole transcription of this file
                    self.audio.waveform = None
                    chunks_count = sum(len(b) for b in batches)
                    batches_total += len(batches)
                    self._log(
                        f"{tag} Stage 3/5 — {chunks_count} chunks of "
                        f"<= {self.splitter.chunkSize // 16000} s -> {len(batches)} batches "
                        f"(queue: {batches_total} batches)"
                    )

                    texts: list = []
                    for batch_num_in_file, batch in enumerate(batches, start=1):
                        if self._stopped():
                            self._log(
                                f"{tag} Stopped on user request "
                                f"(queue batches {batches_done}/{batches_total})"
                            )
                            break

                        self._log(
                            f"{tag} Stage 4/5 — batch {batch_num_in_file}/{len(batches)} "
                            f"({len(batch)} chunk(s)) | queue batches "
                            f"{batches_done}/{batches_total} | "
                            f"elapsed {_fmt_duration(time.time() - started)}"
                        )
                        t0 = time.time()
                        batchText: str = self.engine.transcribeBatch(batch)
                        texts.append(batchText)
                        batches_done += 1
                        self._log(
                            f"{tag} Batch {batch_num_in_file}/{len(batches)} "
                            f"done in {time.time() - t0:.1f} s"
                        )

                        if self.progress_cb is not None:
                            self.progress_cb(batches_done, batches_total)

                        if self._stopped():
                            break

                    text = str(" ".join(texts))
                    del batches  # chunks of this file are no longer needed
                    release_free_memory()
                    self._log(f"{tag} Transcribed — {len(text)} chars")

                    if on_file_done is not None:
                        on_file_done(path, text)
                    results[path] = text
                except Exception as e:
                    if self.logger is None:
                        raise
                    self.logger.error(f"{tag} Failed: {e} — skipping file")

                if self._stopped():
                    break
        finally:
            self._log("Stage 5/5 — unloading model")
            self.engine.unloadModel()

        self._log(
            f"Queue finished in {_fmt_duration(time.time() - started)} — "
            f"{len(results)}/{total_files} file(s) transcribed"
        )
        return results

    # maybe add something like temperature here?
    def transcribeAudio(self) -> str:
        """Back-compat single-file entry point."""
        if self.filepath is None:
            raise ValueError("transcribeAudio() requires a filepath")
        results = self.transcribeFiles([self.filepath])
        return str(results.get(self.filepath, ""))
