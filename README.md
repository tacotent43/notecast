# Notecast

**Notecast** is a desktop tool/application which bestowes you the ability to transcribe audio and video files into text. 

## Features
1. **Audio/Video transcription** - file selection, support for multiple file formats (mp3, wav, m4a, flac, ogg, mp4, mkv, avi)
2. **Multimodel support for summaries** - optional integration with LLM for generating a summary
3. **Settings** - adjustable parameters such as chunk size, batch size, model type, etc.

## Dependencies
```
pytorch       (torch / torchaudio)
transformers  (WhisperForConditionalGeneration, WhisperProcessor)
ffmpeg        (audio decoding, ships with the conda envs)
customtkinter (GUI)
openai        (LLM API-client)
jinja2        (prompts templating)
```

## Python environment setup
This project requires conda.

```bash
# CPU / Metal Performance Shaders (Apple Silicon)
conda env create -f env.yml

# CUDA (NVIDIA GPU)
conda env create -f env_cuda.yml
```

## Running

```bash
# classic desktop UI (customtkinter)
python main.py

# web UI — local app: native window
python -m webui

# web UI — headless server, open http://<host>:8080 in a browser
python -m webui --server [--port N] [--host 127.0.0.1]
```

Web UI: files are added via upload (browser or webview), results can be
downloaded or written to an output directory. Single shared job queue;
the transcription core is the same as in the desktop UI.

## Live meetings (just-in-time transcription)

The web UI has a **STT LIVE** tab: pick an input (microphone, or a loopback device
like BlackHole / Teams Audio to catch online meetings), press GO — utterances
are segmented by silero-vad and transcribed by faster-whisper (CPU int8,
loads in ~1s, ~0.4 GB) about a second after each sentence ends. Stop saves
the timestamped transcript (output dir and/or download). First run asks for
macOS microphone permission for your terminal/app.