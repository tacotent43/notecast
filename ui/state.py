import tkinter as tk
import torch

class State:
    def __init__(self, root):
        # transcription
        self.model = tk.StringVar(master=root, value="openai/whisper-large-v3-turbo")
        self.batch = tk.StringVar(master=root, value="32")
        self.chunk = tk.StringVar(master=root, value="30")
        self.dtype = tk.StringVar(master=root, value="torch.float16")
        self.language = tk.StringVar(master=root, value="ru")

        # llm
        self.api_key = tk.StringVar(master=root, value="")
        self.api_model = tk.StringVar(master=root, value="")
        self.base_url = tk.StringVar(master=root, value="")
        self.conspect_lang = tk.StringVar(master=root, value="Russian")

        # flags
        self.create_conspect = tk.BooleanVar(master=root, value=False)
        self.remove_transcription = tk.BooleanVar(master=root, value=False)

        # files
        self.input_file = tk.StringVar(master=root)
        self.output_file = tk.StringVar(master=root)

        # device
        devices = []
        if torch.cuda.is_available():
            devices.append("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append("mps")
        devices.append("cpu")

        self.device_opts = devices
        self.device = tk.StringVar(master=root, value=devices[0])
