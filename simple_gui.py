"""
Simple Man GUI for converting Gemma 4 E2B .gguf -> .litertlm (for Handy AI & Edge Gallery).
Uses Python's built-in tkinter, with optional drag-and-drop via tkinterdnd2.
"""

from __future__ import annotations

import os
import platform
import queue
import subprocess
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # Drag-and-drop is an enhancement; Browse still works without it.
    DND_FILES = None  # type: ignore[assignment]
    TkinterDnD = None  # type: ignore[assignment]

from converter_core import (
    ConversionCancelled,
    ConversionConfig,
    HfGgufFile,
    check_environment,
    convert_to_litertlm,
    format_bytes,
    inspect_gguf,
    list_hf_gguf_files,
    parse_drop_paths,
    suggest_output_path,
)

_TkBase = TkinterDnD.Tk if TkinterDnD is not None else tk.Tk

BG = "#111317"
SURFACE = "#1B1F27"
SURFACE_ALT = "#242A35"
ACCENT = "#F2B94B"
ACCENT_DARK = "#111317"
TEXT = "#F4F1EA"
MUTED = "#A7B0C0"
SUCCESS = "#4ADE80"
WARN = "#FBBF24"
ERROR = "#F87171"


class SimpleConverterApp(_TkBase):  # type: ignore[valid-type,misc]
    def __init__(self) -> None:
        super().__init__()
        self.title("Simple GGUF -> LiteRT-LM Converter (Handy AI)")
        self.geometry("760x790")
        self.minsize(680, 680)
        self.configure(bg=BG)

        self.log_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.hf_text_files: list[HfGgufFile] = []
        self.hf_vision_files: list[HfGgufFile] = []
        self.last_output_path: Path | None = None

        self.input_var = tk.StringVar()
        self.vision_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.hf_repo_var = tk.StringVar(value="HauhauCS/Gemma-4-E2B-Uncensored-HauhauCS-Aggressive")
        self.cleanup_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready — pick a Gemma 4 E2B .gguf file or Hugging Face repo.")
        self.env_var = tk.StringVar(value="Checking environment...")

        self._configure_styles()
        self._build_ui()
        self.after(150, self._refresh_environment)
        self.after(100, self._drain_queue)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TProgressbar", troughcolor=SURFACE_ALT, background=ACCENT, bordercolor=SURFACE_ALT)
        style.configure("TCombobox", fieldbackground=SURFACE_ALT, background=SURFACE_ALT, foreground=TEXT)

    def _build_ui(self) -> None:
        container = tk.Frame(self, bg=BG, padx=20, pady=16)
        container.pack(fill=tk.BOTH, expand=True)

        # Header
        header = tk.Frame(container, bg=BG)
        header.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            header,
            text="GGUF  ->  LiteRT-LM (.litertlm)",
            font=("Segoe UI", 18, "bold"),
            fg=ACCENT,
            bg=BG,
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Simple converter for Gemma 4 E2B models (works with Handy AI & Google AI Edge Gallery).",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=BG,
        ).pack(anchor="w", pady=(2, 0))

        # Environment status bar
        env_bar = tk.Frame(container, bg=SURFACE, padx=12, pady=8, highlightbackground="#2E3545", highlightthickness=1)
        env_bar.pack(fill=tk.X, pady=(0, 12))
        self.env_label = tk.Label(env_bar, textvariable=self.env_var, font=("Segoe UI", 9, "bold"), fg=MUTED, bg=SURFACE)
        self.env_label.pack(side=tk.LEFT)
        tk.Button(
            env_bar,
            text="Refresh",
            command=self._refresh_environment,
            bg=SURFACE_ALT,
            fg=TEXT,
            relief=tk.FLAT,
            padx=10,
            pady=2,
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(6, 0))
        tk.Button(
            env_bar,
            text="Get Docker Desktop",
            command=lambda: webbrowser.open("https://www.docker.com/products/docker-desktop/"),
            bg=SURFACE_ALT,
            fg=ACCENT,
            relief=tk.FLAT,
            padx=10,
            pady=2,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # Optional Hugging Face quick-lookup card
        hf_card = tk.Frame(container, bg=SURFACE, padx=14, pady=12, highlightbackground="#2E3545", highlightthickness=1)
        hf_card.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            hf_card,
            text="OPTION A — Pull straight from Hugging Face (optional)",
            font=("Segoe UI", 9, "bold"),
            fg=ACCENT,
            bg=SURFACE,
        ).pack(anchor="w")

        hf_row = tk.Frame(hf_card, bg=SURFACE)
        hf_row.pack(fill=tk.X, pady=(6, 0))
        tk.Entry(
            hf_row,
            textvariable=self.hf_repo_var,
            bg=SURFACE_ALT,
            fg=TEXT,
            insertbackground=ACCENT,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 8))
        self.hf_btn = tk.Button(
            hf_row,
            text="Find GGUFs",
            command=self._lookup_hf,
            bg=ACCENT,
            fg=ACCENT_DARK,
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=12,
            pady=5,
            cursor="hand2",
        )
        self.hf_btn.pack(side=tk.RIGHT)

        self.hf_picker_frame = tk.Frame(hf_card, bg=SURFACE)
        self.hf_text_combo = ttk.Combobox(self.hf_picker_frame, state="readonly", width=48)
        self.hf_text_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_hf_selection())
        self.hf_vision_combo = ttk.Combobox(self.hf_picker_frame, state="readonly", width=48)
        self.hf_vision_combo.bind("<<ComboboxSelected>>", lambda _e: self._apply_hf_selection())

        # Main Model & Output Card
        main_card = tk.Frame(container, bg=SURFACE, padx=14, pady=12, highlightbackground="#2E3545", highlightthickness=1)
        main_card.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            main_card,
            text="OPTION B — Or pick local .gguf files on your PC",
            font=("Segoe UI", 9, "bold"),
            fg=ACCENT,
            bg=SURFACE,
        ).pack(anchor="w", pady=(0, 6))

        drop_text = (
            "DROP .GGUF HERE — settings auto-fill"
            if DND_FILES is not None
            else "Drag-and-drop unavailable — install tkinterdnd2 or use Browse below"
        )
        self.drop_zone = tk.Label(
            main_card,
            text=drop_text,
            font=("Segoe UI", 11, "bold"),
            fg=ACCENT,
            bg=SURFACE_ALT,
            padx=16,
            pady=18,
            highlightbackground=ACCENT,
            highlightthickness=1,
        )
        self.drop_zone.pack(fill=tk.X, pady=(0, 10))
        if DND_FILES is not None:
            self.drop_zone.drop_target_register(DND_FILES)  # type: ignore[attr-defined]
            self.drop_zone.dnd_bind("<<Drop>>", self._on_drop)  # type: ignore[attr-defined]
            self.drop_target_register(DND_FILES)  # type: ignore[attr-defined]
            self.dnd_bind("<<Drop>>", self._on_drop)  # type: ignore[attr-defined]

        self._add_file_row(
            main_card,
            label="Text model (.gguf):",
            var=self.input_var,
            btn_text="Browse...",
            command=self._browse_input,
        )
        self._add_file_row(
            main_card,
            label="Vision mmproj (optional):",
            var=self.vision_var,
            btn_text="Browse...",
            command=self._browse_vision,
            clear_cmd=lambda: self._clear_vision(),
        )
        self._add_file_row(
            main_card,
            label="Save .litertlm as:",
            var=self.output_var,
            btn_text="Change...",
            command=self._browse_output,
        )

        tk.Checkbutton(
            main_card,
            text="Auto-clean temporary files after conversion (saves ~15 GB disk space)",
            variable=self.cleanup_var,
            bg=SURFACE,
            fg=MUTED,
            selectcolor=SURFACE_ALT,
            activebackground=SURFACE,
            activeforeground=TEXT,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(6, 0))

        # Action Row
        action_row = tk.Frame(container, bg=BG)
        action_row.pack(fill=tk.X, pady=(4, 8))
        self.convert_btn = tk.Button(
            action_row,
            text="Convert to .litertlm",
            command=self._start_conversion,
            bg=ACCENT,
            fg=ACCENT_DARK,
            font=("Segoe UI", 12, "bold"),
            relief=tk.FLAT,
            padx=20,
            pady=10,
            cursor="hand2",
        )
        self.convert_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.cancel_btn = tk.Button(
            action_row,
            text="Cancel",
            command=self._cancel_conversion,
            bg=SURFACE_ALT,
            fg=ERROR,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=16,
            pady=10,
            state=tk.DISABLED,
            cursor="hand2",
        )
        self.cancel_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.open_folder_btn = tk.Button(
            action_row,
            text="Open Output Folder",
            command=self._open_output_folder,
            bg=SURFACE_ALT,
            fg=SUCCESS,
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=14,
            pady=10,
            state=tk.DISABLED,
            cursor="hand2",
        )
        self.open_folder_btn.pack(side=tk.LEFT, padx=(10, 0))

        # Progress bar + status
        self.progress_bar = ttk.Progressbar(container, mode="determinate", maximum=6)
        self.progress_bar.pack(fill=tk.X, pady=(2, 4))
        tk.Label(container, textvariable=self.status_var, font=("Segoe UI", 9, "bold"), fg=TEXT, bg=BG).pack(
            anchor="w", pady=(0, 6)
        )

        # Live log console
        self.log_box = scrolledtext.ScrolledText(
            container,
            height=12,
            bg="#0B0D11",
            fg="#DCE3F0",
            insertbackground=ACCENT,
            relief=tk.FLAT,
            font=("Consolas", 9),
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _add_file_row(
        self,
        parent: tk.Frame,
        label: str,
        var: tk.StringVar,
        btn_text: str,
        command,
        clear_cmd=None,
    ) -> None:
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill=tk.X, pady=3)
        tk.Label(row, text=label, width=22, anchor="w", font=("Segoe UI", 9), fg=TEXT, bg=SURFACE).pack(side=tk.LEFT)
        tk.Entry(
            row,
            textvariable=var,
            bg=SURFACE_ALT,
            fg=TEXT,
            insertbackground=ACCENT,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=5, padx=(0, 6))
        if clear_cmd:
            tk.Button(
                row,
                text="Clear",
                command=clear_cmd,
                bg=SURFACE_ALT,
                fg=MUTED,
                relief=tk.FLAT,
                padx=8,
                pady=4,
                cursor="hand2",
            ).pack(side=tk.RIGHT, padx=(4, 0))
        tk.Button(
            row,
            text=btn_text,
            command=command,
            bg=SURFACE_ALT,
            fg=TEXT,
            relief=tk.FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, text + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _refresh_environment(self) -> None:
        def worker() -> None:
            env = check_environment(Path(__file__).resolve().parent)
            self.log_queue.put(("env", env))

        threading.Thread(target=worker, daemon=True).start()

    def _on_drop(self, event) -> None:
        paths = [p for p in parse_drop_paths(event.data) if p.suffix.lower() == ".gguf"]
        if not paths:
            messagebox.showwarning("Drop a .gguf file", "That drop did not contain a .gguf model file.")
            return
        # Apply mmproj files last so a text+vision pair dropped together ends
        # with the vision-aware output filename.
        for path in sorted(paths, key=lambda p: "mmproj" in p.name.lower()):
            self._apply_local_path(path)

    def _apply_local_path(self, path: Path) -> None:
        if not path.is_file():
            messagebox.showerror("File not found", f"Could not find:\n{path}")
            return
        info = inspect_gguf(path)
        self._append_log(f"Auto-detected: {info.summary()}")
        self._append_log(info.message)

        if info.is_mmproj:
            self.vision_var.set(str(path))
            if self.input_var.get().strip():
                self.output_var.set(str(suggest_output_path(self.input_var.get().strip(), with_vision=True)))
            self.status_var.set("Vision mmproj paired — ready when the text model is selected.")
            return

        self.input_var.set(str(path))
        if info.matching_mmproj is not None:
            self.vision_var.set(str(info.matching_mmproj))
        elif not self.vision_var.get().strip():
            self.vision_var.set("")
        if info.suggested_output is not None:
            self.output_var.set(str(info.suggested_output))
        self.cleanup_var.set(True)
        self.status_var.set(info.message)
        if info.compatibility == "unsupported":
            messagebox.showwarning("Probably unsupported model", info.message)

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Gemma 4 E2B .gguf file",
            filetypes=[("GGUF model files", "*.gguf"), ("All files", "*.*")],
        )
        if path:
            self._apply_local_path(Path(path))

    def _browse_vision(self) -> None:
        path = filedialog.askopenfilename(
            title="Select optional Gemma 4 mmproj .gguf file",
            filetypes=[("GGUF vision files", "*.gguf"), ("All files", "*.*")],
        )
        if path:
            self._apply_local_path(Path(path))

    def _clear_vision(self) -> None:
        self.vision_var.set("")
        if self.input_var.get().strip():
            self.output_var.set(str(suggest_output_path(self.input_var.get().strip(), with_vision=False)))

    def _browse_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save converted .litertlm file",
            defaultextension=".litertlm",
            filetypes=[("LiteRT-LM model", "*.litertlm"), ("All files", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def _lookup_hf(self) -> None:
        repo = self.hf_repo_var.get().strip()
        if not repo:
            return
        self.hf_btn.configure(state=tk.DISABLED, text="Searching...")
        self._append_log(f"Looking up GGUF files in {repo}...")

        def worker() -> None:
            try:
                files = list_hf_gguf_files(repo)
                self.log_queue.put(("hf_ok", files))
            except Exception as exc:
                self.log_queue.put(("hf_err", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_hf_selection(self) -> None:
        t_idx = self.hf_text_combo.current()
        if 0 <= t_idx < len(self.hf_text_files):
            chosen = self.hf_text_files[t_idx]
            self.input_var.set(chosen.download_url)
        v_idx = self.hf_vision_combo.current()
        if v_idx > 0 and (v_idx - 1) < len(self.hf_vision_files):
            self.vision_var.set(self.hf_vision_files[v_idx - 1].download_url)
        else:
            self.vision_var.set("")
        if self.input_var.get().strip():
            self.output_var.set(
                str(suggest_output_path(self.input_var.get().strip(), with_vision=bool(self.vision_var.get().strip())))
            )

    def _start_conversion(self) -> None:
        inp = self.input_var.get().strip()
        if not inp:
            messagebox.showwarning("Pick a model first", "Choose a Gemma 4 E2B .gguf file or pick one from Hugging Face.")
            return
        vis = self.vision_var.get().strip() or None
        out_str = self.output_var.get().strip()
        out_path = Path(out_str) if out_str else suggest_output_path(inp, with_vision=vis is not None)
        self.output_var.set(str(out_path))

        self.cancel_event.clear()
        self.convert_btn.configure(state=tk.DISABLED, text="Converting...")
        self.cancel_btn.configure(state=tk.NORMAL)
        self.open_folder_btn.configure(state=tk.DISABLED)
        self.progress_bar["value"] = 0
        self.status_var.set("Starting conversion...")
        self._append_log("------------------------------------------------------------")

        cfg = ConversionConfig(
            input_source=inp,
            output_path=out_path,
            vision_source=vis,
            cleanup_work=self.cleanup_var.get(),
            project_root=Path(__file__).resolve().parent,
        )

        def worker() -> None:
            try:
                final_path = convert_to_litertlm(
                    cfg,
                    on_progress=lambda idx, total, msg: self.log_queue.put(("progress", (idx, total, msg))),
                    on_log=lambda line: self.log_queue.put(("log", line)),
                    cancel_event=self.cancel_event,
                )
                self.log_queue.put(("done", final_path))
            except ConversionCancelled as exc:
                self.log_queue.put(("cancelled", str(exc)))
            except Exception as exc:
                self.log_queue.put(("error", str(exc)))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _cancel_conversion(self) -> None:
        self.cancel_event.set()
        self.status_var.set("Cancelling...")
        self._append_log("Cancel requested — stopping safely...")

    def _open_output_folder(self) -> None:
        target = self.last_output_path.parent if self.last_output_path else Path.cwd()
        if not target.exists():
            return
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys_name == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def _drain_queue(self) -> None:
        while True:
            try:
                kind, payload = self.log_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "log":
                self._append_log(str(payload))
            elif kind == "progress":
                idx, total, msg = payload  # type: ignore[misc]
                self.progress_bar["maximum"] = total
                self.progress_bar["value"] = idx
                self.status_var.set(f"Step {idx}/{total}: {msg}")
            elif kind == "env":
                env = payload  # type: ignore[assignment]
                if env["local_litert_torch"]:
                    self.env_var.set("Ready: Local litert-torch detected (fast native mode)")
                    self.env_label.configure(fg=SUCCESS)
                elif env["docker_running"]:
                    cached = "cached image ready" if env["docker_image_cached"] else "image will build once on first run"
                    self.env_var.set(f"Ready: Docker Desktop running ({cached})")
                    self.env_label.configure(fg=SUCCESS)
                elif env["docker_installed"]:
                    self.env_var.set("Docker Desktop is installed — please open Docker Desktop before converting")
                    self.env_label.configure(fg=WARN)
                else:
                    self.env_var.set("Docker Desktop not found — install Docker Desktop OR use our 1-click Google Colab notebook!")
                    self.env_label.configure(fg=WARN)
            elif kind == "hf_ok":
                self.hf_btn.configure(state=tk.NORMAL, text="Find GGUFs")
                files: list[HfGgufFile] = payload  # type: ignore[assignment]
                self.hf_text_files = [f for f in files if not f.is_mmproj]
                self.hf_vision_files = [f for f in files if f.is_mmproj]
                if not self.hf_text_files:
                    messagebox.showinfo("No GGUFs found", "No text .gguf files were found in that Hugging Face repo.")
                    continue
                self.hf_picker_frame.pack(fill=tk.X, pady=(8, 0))
                for child in self.hf_picker_frame.winfo_children():
                    child.pack_forget()
                tk.Label(self.hf_picker_frame, text="Pick GGUF:", font=("Segoe UI", 9), fg=MUTED, bg=SURFACE).pack(anchor="w")
                self.hf_text_combo["values"] = [f"{f.filename}  ({format_bytes(f.size_bytes)})" for f in self.hf_text_files]
                self.hf_text_combo.current(0)
                self.hf_text_combo.pack(fill=tk.X, pady=(2, 6))

                tk.Label(self.hf_picker_frame, text="Pick Vision mmproj (optional):", font=("Segoe UI", 9), fg=MUTED, bg=SURFACE).pack(anchor="w")
                vis_labels = ["(None — Text-only model)"] + [
                    f"{f.filename}  ({format_bytes(f.size_bytes)})" for f in self.hf_vision_files
                ]
                self.hf_vision_combo["values"] = vis_labels
                self.hf_vision_combo.current(1 if self.hf_vision_files else 0)
                self.hf_vision_combo.pack(fill=tk.X, pady=(2, 0))
                self._apply_hf_selection()
                self._append_log(f"Found {len(self.hf_text_files)} text GGUF(s) and {len(self.hf_vision_files)} vision mmproj file(s).")
            elif kind == "hf_err":
                self.hf_btn.configure(state=tk.NORMAL, text="Find GGUFs")
                self._append_log(f"Hugging Face lookup failed: {payload}")
                messagebox.showerror("Lookup failed", str(payload))
            elif kind == "done":
                final_path: Path = payload  # type: ignore[assignment]
                self.last_output_path = final_path
                self.progress_bar["value"] = self.progress_bar["maximum"]
                self.status_var.set(f"Done! Saved {final_path.name}")
                self.convert_btn.configure(state=tk.NORMAL, text="Convert to .litertlm")
                self.cancel_btn.configure(state=tk.DISABLED)
                self.open_folder_btn.configure(state=tk.NORMAL)
                messagebox.showinfo(
                    "Conversion complete!",
                    f"Your LiteRT-LM model is ready:\n\n{final_path}\n\nCopy it to your phone and import it in Handy AI -> Toolbox -> Studio!",
                )
            elif kind == "cancelled":
                self.status_var.set("Cancelled.")
                self.convert_btn.configure(state=tk.NORMAL, text="Convert to .litertlm")
                self.cancel_btn.configure(state=tk.DISABLED)
            elif kind == "error":
                self.status_var.set("Conversion failed — see log below.")
                self._append_log(f"\nERROR: {payload}")
                self.convert_btn.configure(state=tk.NORMAL, text="Convert to .litertlm")
                self.cancel_btn.configure(state=tk.DISABLED)
                messagebox.showerror("Conversion failed", str(payload))

        self.after(100, self._drain_queue)


if __name__ == "__main__":
    app = SimpleConverterApp()
    app.mainloop()
