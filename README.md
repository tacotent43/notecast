# Notecast

**Notecast** is a desktop tool/application which bestowes you the ability to transcribe audio and video files into text. 

## Features
1. **Audio/Video transcription** - file selection, support for multiple file formats (mp3, wav, m4a, flac, ogg, mp4, mkv, avi)
2. **Multimodel support for summaries** - optional integration with LLM for generating a summary
3. **Settings** - adjustable parameters such as chunk size, batch size, model type, etc.

## Dependencies
```
pytorch       (torch / torchvision / torchaudio)
transformers  (WhisperForConditionalGeneration, WhisperProcessor)
ffmpeg        (audio processing, ffmpeg-python, torchaudio)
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