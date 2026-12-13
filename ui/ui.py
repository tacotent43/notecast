import os
import queue
import sys
import json
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk

import customtkinter as ctk
import torch

from transcription.audio_transcription import AudioTranscription
from transcription.configuration import Configuration
from transcription.torch_checker import checkTorch
from ui.tooltip import ToolTip
from ui.ui_log_handler import setup_ui_logger
from utils.requests_to_api import LLMrequest

WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 725

class TranscriberApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Notecast")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        # TODO: fix this stuff        
        base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        icon_path = os.path.join(base_path, "assets", "logo.ico")
        if sys.platform == "darwin":
            icon_img = Image.open(icon_path)
            self._icon_photo = ImageTk.PhotoImage(icon_img)
            self.iconphoto(False, self._icon_photo)
        else:
            self.iconbitmap(icon_path)

        # states
        self.progress_queue = queue.Queue()
        self.transcribe_thread = None
        self.stop_flag = threading.Event()
        self.active_transcription = None

        # USER VARIABLES
        # transcription model settings
        self.model_var = tk.StringVar(value="openai/whisper-large-v3-turbo")
        self.batch_var = tk.StringVar(value="8")
        self.chunk_var = tk.StringVar(value="30")
        self.dtype_var = tk.StringVar(value="torch.float16")
        self.transcription_lang_var = tk.StringVar(value="ru")
        # llm settings
        self.conspect_transcription_lang_var = tk.StringVar(value="Russian")
        self.api_key_var = tk.StringVar(value="")
        self.base_url_var = tk.StringVar(value="")
        self.api_model_var = tk.StringVar(value="")
        # checkboxes
        self.create_conspect = tk.BooleanVar(value=False)
        self.remove_transcription = tk.BooleanVar(value=False)
        self.latex_compiler = tk.StringVar(value="")

        # settings device options
        device_opts = []
        if torch.cuda.is_available():
            device_opts.append("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_opts.append("mps")
        device_opts.append("cpu")
        self.device_var = tk.StringVar(value=device_opts[0])
        self.device_opts = device_opts

        # input queue & output directory
        self.input_files: list[str] = []
        self.output_dir_var = tk.StringVar()
        self._file_text = ""

        # tabs packing
        self.tabview = ctk.CTkTabview(self)
        self.tabview.pack(expand=True, fill="both", padx=10, pady=10)

        self.transcript_tab = self.tabview.add("Transcription")
        self.settings_tab = self.tabview.add("Settings")

        self._build_transcription_tab()
        self._build_settings_tab()

        # logger
        self.ui_logger = setup_ui_logger(self.log_box)
        self._last_run_stopped = False
        self._last_run_errored = False
        self.after(250, self._poll_progress)

    ### PROGRESS
    def _report_progress(self, done: int, total: int) -> None:
        """Called from the worker thread — queue only, no widget access."""
        self.progress_queue.put(("batch", done, total))

    def _report_file(self, index: int, total: int, name: str) -> None:
        self.progress_queue.put(("file", index, total, name))

    def _poll_progress(self):
        try:
            while True:
                item = self.progress_queue.get_nowait()
                if item[0] == "file":
                    _, index, total, name = item
                    self._file_text = f"file {index}/{total} · {name[:40]}"
                elif item[0] == "batch":
                    _, done, total = item
                    self.progress_bar.set(done / max(total, 1))
                    self.progress_label.configure(
                        text=f"{self._file_text} | batches {done}/{total}"
                    )
        except queue.Empty:
            pass
        self.after(250, self._poll_progress)

    ### TRANSCRIPTION TAB
    def _build_transcription_tab(self):
        # input queue
        file_frame = ctk.CTkFrame(self.transcript_tab, corner_radius=10)
        file_frame.pack(padx=20, pady=10, fill="x")

        queue_header = ctk.CTkFrame(file_frame, fg_color="transparent")
        queue_header.pack(fill="x", padx=5, pady=(5, 0))
        ctk.CTkLabel(queue_header, text="Input queue:").pack(side="left", padx=5)
        self.queue_count_label = ctk.CTkLabel(queue_header, text="0 files", text_color="gray")
        self.queue_count_label.pack(side="left", padx=5)
        ctk.CTkButton(queue_header, text="Add files", width=90,
                      command=self._add_files).pack(side="right", padx=5)
        ctk.CTkButton(queue_header, text="Clear", width=70,
                      command=self._clear_files).pack(side="right", padx=5)

        self.queue_list = ctk.CTkScrollableFrame(file_frame, height=110)
        self.queue_list.pack(fill="x", padx=5, pady=5)
        self._refresh_queue_ui()

        out_frame = ctk.CTkFrame(self.transcript_tab, corner_radius=10)
        out_frame.pack(padx=20, pady=5, fill="x")
        ctk.CTkLabel(out_frame, text="Output directory:").pack(side="left", padx=5, pady=5)
        ctk.CTkEntry(out_frame, textvariable=self.output_dir_var, width=400).pack(
            side="left", padx=5, pady=5, expand=True, fill="x"
        )
        ctk.CTkButton(out_frame, text="Browse", command=self._browse_output_dir).pack(
            side="left", padx=5, pady=5
        )

        # controls
        ctrl_frame = ctk.CTkFrame(self.transcript_tab, corner_radius=10)
        ctrl_frame.pack(padx=20, pady=10, fill="x")

        ctk.CTkButton(ctrl_frame, text="Check Torch", command=self._check_torch).pack(
            side="left", padx=10, pady=5
        )
        self.start_button = ctk.CTkButton(
            ctrl_frame, text="Start", command=self._start_transcription
        )
        self.start_button.pack(side="left", padx=10, pady=5)

        self.stop_button = ctk.CTkButton(
            ctrl_frame, text="Stop", command=self._stop_transcription, state="disabled"
        )
        self.stop_button.pack(side="left", padx=10, pady=5)

        self.create_conspect_checkbox = ctk.CTkCheckBox(
            ctrl_frame,
            text="Create conspect",
            variable=self.create_conspect,
            onvalue=True,
            offvalue=False,
        )
        self.create_conspect_checkbox.pack(side="left", padx=10, pady=5)
        
        self.remove_transcription_checkbox = ctk.CTkCheckBox(
            ctrl_frame,
            text="Remove transcription file after",
            variable=self.remove_transcription,
            onvalue=True,
            offvalue=False,
        )
        self.remove_transcription_checkbox.pack(side="left", padx=10, pady=5)

        # TODO: add unload model button here

        # progress (updated only from the main thread via progress_queue)
        self.status_frame = ctk.CTkFrame(self.transcript_tab, corner_radius=10)
        self.status_frame.pack(padx=20, pady=(0, 5), fill="x")
        self.progress_bar = ctk.CTkProgressBar(self.status_frame)
        self.progress_bar.set(0)
        self.progress_bar.pack(side="left", padx=10, pady=6, fill="x", expand=True)
        self.progress_label = ctk.CTkLabel(self.status_frame, text="idle", width=180)
        self.progress_label.pack(side="right", padx=10)

        # log box
        mono_font = ("Menlo", 13) if sys.platform == "darwin" else ("Consolas", 16)
        self.log_box = scrolledtext.ScrolledText(
            self.transcript_tab,
            wrap="word",
            height=20,
            font=mono_font,
        )
        self.log_box.pack(padx=20, pady=10, expand=True, fill="both")

    ### SETTINGS TAB
    def _build_settings_tab(self):
        pad = 20

        def add_setting(parent, row, col, text, tooltip, variable, values: list | None):
            frame = ctk.CTkFrame(parent)
            frame.grid(row=row, column=col, padx=pad, pady=(pad, 5), sticky="nsew")

            label = ctk.CTkLabel(frame, text=text)
            label.grid(row=0, column=0, sticky="w")
            help_icon = ctk.CTkLabel(frame, text="?", width=20, cursor="question_arrow")
            help_icon.grid(row=0, column=1, sticky="w", padx=(5, 0))
            ToolTip(help_icon, tooltip)

            if values:
                ctk.CTkOptionMenu(frame, variable=variable, values=values).grid(
                    row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0)
                )
            else:
                ctk.CTkEntry(frame, textvariable=variable).grid( 
                    row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0)
                )

            frame.grid_columnconfigure(0, weight=1)

        grid = ctk.CTkFrame(self.settings_tab)
        grid.pack(fill="both", expand=True)

        # first row
        ### Model setting
        add_setting(
            parent=grid,
            row=0,
            col=0,
            text="Model:",
            tooltip="Choose model for speech recognition",
            variable=self.model_var,
            values=[
                "openai/whisper-large-v3-turbo",
                "openai/whisper-large-v2",
                "openai/whisper-large",
                "openai/whisper-medium",
                "openai/whisper-small",
                "openai/whisper-tiny",
            ],
        )
        ### Batch size setting
        add_setting(
            parent=grid,
            row=0,
            col=1,
            text="Batch size:",
            tooltip="Chunks count for one iteration.\nBig batches are faster but eat\nmemory quadratically in the encoder\n(32 chunks ~ 30s each ≈ 10+ GB).\nKeep <= 8 on a 16 GB machine.",
            variable=self.batch_var,
            values=["8", "16", "32", "4", "2"],
        )

        # second row
        ### Data type setting
        add_setting(
            parent=grid,
            row=1,
            col=0,
            text="Data type:",
            tooltip="Data type for calculations",
            variable=self.dtype_var,
            values=["torch.float16", "torch.float32", "torch.bfloat16"],
        )
        ### Chunk Length setting
        add_setting(
            parent=grid,
            row=1,
            col=1,
            text="Chunk length (s):",
            tooltip="Maximum length of processing audio fragment",
            variable=self.chunk_var,
            values=["30", "24", "20", "14", "10", "6"],
        )

        # third row
        ### Device setting
        add_setting(
            parent=grid,
            row=2,
            col=0,
            text="Device:",
            tooltip="Choose device\n- CUDA for CUDA & ROCm\n- MPS for Apple Silicon  \n- CPU for CPU-only mode",
            variable=self.device_var,
            values=self.device_opts,
        )
        ### Transcription language setting
        add_setting(
            parent=grid,
            row=2,
            col=1,
            text="Transcription language:",
            tooltip="Choose the transcription language",
            variable=self.transcription_lang_var,
            values=["ru", "en"],
        )

        # fourth row
        ### OpenAI API key setting
        add_setting(
            parent=grid,
            row=3,
            col=0,
            text="Insert OpenAI API key here:",
            tooltip="Give this programm access to LLM that would create a fully prepared conspect with AI overviews",
            variable=self.api_key_var,
            values=None,
        )
        ### Model name setting
        add_setting(
            parent=grid,
            row=3,
            col=1,
            text="Model name:",
            tooltip="Name of the model that you are going to use",
            variable=self.api_model_var,
            values=None,
        )

        # fifth row
        ### Base URL setting
        add_setting(
            parent=grid,
            row=4,
            col=0,
            text="Base URL:",
            tooltip="OpenAI base URL. Blank for None.",
            variable=self.base_url_var,
            values=None,
        )
        ### Output (conspect) language setting
        add_setting(
            parent=grid,
            row=4,
            col=1,
            text="Conspect language:",
            tooltip="Conspect language. Blank for English (default)",
            variable=self.conspect_transcription_lang_var,
            values=None,
        )
        add_setting(
            parent=grid,
            row=5,
            col=0,
            text="LaTeX compiler:",
            tooltip="Choose LaTeX compiler",
            variable=self.latex_compiler,
            values=[
                "latexmk",
                "lualatex",
                "xelatex",
                "bibtex"
            ]
        )

        ### Custom Prompt setting
        customPromptFrame = ctk.CTkFrame(grid)
        customPromptFrame.grid(
            row=6, column=0, columnspan=2, padx=20, pady=(20, 5), sticky="nsew"
        )

        label = ctk.CTkLabel(customPromptFrame, text="Custom Prompt:")
        label.grid(row=0, column=0, sticky="w")

        help_icon = ctk.CTkLabel(
            customPromptFrame, text="?", width=20, cursor="question_arrow"
        )
        help_icon.grid(row=0, column=1, sticky="w", padx=(5, 0))
        ToolTip(
            help_icon,
            "Enter your custom prompt for model.",
        )

        self.custom_prompt_textbox = ctk.CTkTextbox(
            customPromptFrame, width=400, height=150
        )
        self.custom_prompt_textbox.grid(
            row=1, column=0, columnspan=2, sticky="nsew", pady=(5, 0)
        )

        customPromptFrame.grid_columnconfigure(0, weight=1)
        customPromptFrame.grid_rowconfigure(1, weight=1)

        grid.grid_columnconfigure((0, 1), weight=1)

    # action buttons
    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select input audio/video files",
            filetypes=[
                ("Media files", "*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mkv *.avi"),
                ("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg"),
                ("Video files", "*.mp4 *.mkv *.avi"),
                ("All files", "*.*"),
            ],
        )
        added = 0
        for path in paths:
            if path not in self.input_files:
                self.input_files.append(path)
                added += 1
        self._refresh_queue_ui()
        self.ui_logger.info(f"Added {added} file(s) to queue ({len(self.input_files)} total).")

    def _clear_files(self):
        self.input_files.clear()
        self._refresh_queue_ui()

    def _remove_input_file(self, path: str):
        if path in self.input_files:
            self.input_files.remove(path)
            self._refresh_queue_ui()

    def _refresh_queue_ui(self):
        for child in self.queue_list.winfo_children():
            child.destroy()
        for row, path in enumerate(self.input_files):
            row_frame = ctk.CTkFrame(self.queue_list, fg_color="transparent")
            row_frame.pack(fill="x", padx=2, pady=1)
            ctk.CTkLabel(row_frame, text=os.path.basename(path), anchor="w").pack(
                side="left", padx=5, fill="x", expand=True
            )
            ctk.CTkLabel(row_frame, text=os.path.dirname(path),
                         text_color="gray", anchor="w", width=320).pack(side="left", padx=5)
            ctk.CTkButton(row_frame, text="✕", width=28,
                          command=lambda p=path: self._remove_input_file(p)).pack(
                side="right", padx=2)
        if hasattr(self, "queue_count_label"):
            self.queue_count_label.configure(text=f"{len(self.input_files)} file(s)")

    def _browse_output_dir(self):
        directory = filedialog.askdirectory(
            title="Select output directory",
        )
        if directory:
            self.output_dir_var.set(directory)

    def _check_torch(self):
        checkTorch(self.ui_logger)
        
        self.ui_logger.info(f"==== Transcription ====")
        self.ui_logger.info(f"Transcription model: {self.model_var.get()}")
        self.ui_logger.info(f"Batch size (in chunks): {self.batch_var.get()}")
        self.ui_logger.info(f"Chunk size (in seconds): {self.chunk_var.get()}")
        self.ui_logger.info(f"Data type: {self.dtype_var.get()}")
        self.ui_logger.info(f"Transcription language: {self.transcription_lang_var.get()}")
        self.ui_logger.info(f"=======================")
        
        debug_api_key_var: str = self.api_key_var.get() if self.api_key_var.get() else "Not set"
        debug_api_model_var: str = self.api_model_var.get() if self.api_model_var.get() else "Not set"
        debug_base_url_var: str = self.base_url_var.get() if self.base_url_var.get() else "Not set"
        debug_transcription_lang_var = self.transcription_lang_var.get() if self.transcription_lang_var.get() else "Not set"
        debug_custom_prompt_var: str = self.custom_prompt_textbox.get() if self.custom_prompt_textbox.get() else "Not set"
        
        self.ui_logger.info(f"===== LLM Setting =====")
        self.ui_logger.info(f"API key: {debug_api_key_var}")
        self.ui_logger.info(f"Model name setting: {debug_api_model_var}")
        self.ui_logger.info(f"Base URL setting: {debug_base_url_var}")
        # self.ui_logger.info(f"Custom prompt: {debug_transcription_lang_var}") # <-- issue here
        self.ui_logger.info(f"=======================")
        

    def _start_transcription(self):
        files = list(self.input_files)
        if not files:
            messagebox.showerror("Error", "Add at least one input file to the queue.")
            return

        missing = [f for f in files if not os.path.isfile(f)]
        if missing:
            messagebox.showerror(
                "Error",
                "Some queued files no longer exist:\n" + "\n".join(missing[:5]),
            )
            return

        out_dir = self.output_dir_var.get().strip()
        if out_dir and not os.path.isdir(out_dir):
            messagebox.showerror("Error", f"Output directory does not exist:\n{out_dir}")
            return

        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress_bar.set(0)
        self.progress_label.configure(text="starting...")
        self._last_run_stopped = False
        self._last_run_errored = False
        self.ui_logger.info(
            f"Starting transcription of {len(files)} file(s)"
            + (f", output dir: {out_dir}" if out_dir else " (saving next to sources)")
            + "..."
        )

        self.stop_flag.clear()
        self.transcribe_thread = threading.Thread(
            target=self._transcribe_worker, args=(files, out_dir), daemon=True
        )
        self.transcribe_thread.start()

    def _stop_transcription(self):
        self.stop_flag.set()
        if self.active_transcription is not None:
            self.active_transcription.stop()
        self.ui_logger.info("Stop requested — finishing current batch...")

    def _transcribe_worker(self, files: list, out_dir: str):
        try:
            config = Configuration(
                device=self.device_var.get(),
                modelName=self.model_var.get(),
                batchSize=int(self.batch_var.get()),
                chunkSize=int(self.chunk_var.get()),
                dataType=self.dtype_var.get(),
            )
            self.active_transcription = AudioTranscription(
                config=config,
                language=self.transcription_lang_var.get(),
                stop_flag=self.stop_flag,
                logger=self.ui_logger,
                progress_cb=self._report_progress,
                file_cb=self._report_file,
            )
            results = self.active_transcription.transcribeFiles(
                files,
                on_file_done=lambda p, t: self._save_transcription(p, t, out_dir),
            )
            self._last_run_stopped = self.stop_flag.is_set()

            if self.stop_flag.is_set():
                self.ui_logger.info(
                    f"Queue stopped by user — {len(results)}/{len(files)} file(s) saved."
                )

            if self.remove_transcription.get() and not self.create_conspect.get():
                self.ui_logger.info(
                    "'Remove transcription file' only applies when a conspect "
                    "is created — the files were kept."
                )
            
            # if self.create_conspect.get():
            #     # TODO: add custom prompt ability here
            #     # TODO: add logging here
            #     # TODO: add progressbar instead of tqdm
            #     self.ui_logger.info(f"Starting creating conspect via {self.api_model_var.get()}...")
            #     with open("utils/prompts/default_prompt.txt", "r", encoding="utf-8") as f:
            #         default_prompt = "\n".join(f.readlines())
                
            #     # if self.custom_prompt_textbox.get(): # <-- issue here
            #     #     prompt = transcription + "\n" + self.custom_prompt_textbox.get()
            #     # else:
            #     #     prompt = transcription + "\n" + default_prompt
                
            #     prompt = transcription + "\n" + default_prompt

            #     request = LLMrequest(
            #         api_key=self.api_key_var.get(),
            #         model_name=self.api_model_var.get(),
            #         base_url=self.base_url_var.get(),
            #     )
            #     response = request.get_response(prompt=prompt)
            #     outfile += ".md"
            #     with open(outfile, "w", encoding="utf-8") as f:
            #         f.write(response)
                
            #     self.ui_logger.info(f"Conspect saved to {outfile}.")

        except Exception as e:
            self._last_run_errored = True
            self.ui_logger.error(f"Error: {e}")
            self.after(0, lambda e=e: messagebox.showerror("Error", str(e)))
        finally:
            self.active_transcription = None
            # Tk widgets may only be touched from the main thread
            self.after(0, self._reset_buttons)

    def _save_transcription(self, src_path: str, text: str, out_dir: str) -> str:
        """Called from the worker thread after each successfully transcribed file."""
        name = os.path.splitext(os.path.basename(src_path))[0] + ".txt"
        target = (
            os.path.join(out_dir, name)
            if out_dir
            else os.path.splitext(src_path)[0] + ".txt"
        )
        with open(target, "w", encoding="utf-8") as f:
            f.write(text)
        self.ui_logger.info(f"Transcription saved to {target}.")
        return target

    def _reset_buttons(self):
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self._last_run_errored:
            self.progress_label.configure(text="error")
        elif self._last_run_stopped:
            self.progress_label.configure(text="stopped")
        else:
            self.progress_bar.set(1.0)
            self.progress_label.configure(text="finished")
