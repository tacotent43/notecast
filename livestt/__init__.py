"""Live (just-in-time) meeting transcription for Notecast.

mic/device -> VAD utterance segmentation -> faster-whisper -> segments.
Runs on CPU int8 so it never fights the MPS batch queue for memory.
"""
from livestt.live_transcriber import LiveTranscriber

__all__ = ["LiveTranscriber"]
