#!/usr/bin/env python3
r"""
HTR Launcher -- a small window for running htr_transcribe.py and htr_tables.py
==============================================================================
Put this file in the same folder as htr_transcribe.py and htr_tables.py and
double-click it. (.pyw files open without a console window.)

It fills in the options, shows the matching command line, runs the script,
and streams its progress into the window. Settings are remembered between
sessions in htr_launcher_settings.json beside this file.

Part of Local HTR. MIT License, see LICENSE.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import urllib.request
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
SETTINGS = HERE / "htr_launcher_settings.json"
OLLAMA = "http://localhost:11434"

TASKS = {
    "text": {
        "label": "Transcribe to text",
        "script": "htr_transcribe.py",
        "default_model": "glm-ocr-htr",
        "out_suffix": "_transcripts",
        "desc_label": "Document description",
        "desc_help": "Given to the model as context, e.g. Handwritten court minutes, 1840s",
    },
    "tables": {
        "label": "Tables to HTML",
        "script": "htr_tables.py",
        "default_model": "richardyoung/lightonocr-3-4b",
        "out_suffix": "_html",
        "desc_label": "Title for the HTML pages",
        "desc_help": "Labels the output only, e.g. Register of copyright entries, 1870",
    },
}


def python_exe() -> str:
    """Use python.exe for the child even when this window runs under pythonw.exe."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def quote(arg: str) -> str:
    return f'"{arg}"' if (" " in arg or not arg) else arg


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HTR Launcher")
        self.minsize(760, 640)
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.last_out: Path | None = None

        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Hint.TLabel", foreground="#6b6a64")
        style.configure("Run.TButton", padding=(18, 4))

        self.v = {k: tk.StringVar() for k in
                  ("task", "input", "output", "model", "fallback", "desc",
                   "pages", "limit", "workers", "cmd", "status")}
        self.b = {k: tk.BooleanVar() for k in
                  ("recursive", "images", "redo", "html_only", "no_pre")}
        self._build()
        self._load()
        self.refresh_models(quiet=True)
        for var in list(self.v.values()) + list(self.b.values()):
            var.trace_add("write", lambda *_: self.update_cmd())
        self.v["task"].trace_add("write", lambda *_: self.on_task())
        self.on_task(initial=True)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.drain)

    # ── layout ────────────────────────────────────────────────────────────────
    def _build(self):
        pad = {"padx": 8, "pady": 4}
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)

        r = 0
        ttk.Label(root, text="Task").grid(row=r, column=0, sticky="w", **pad)
        tf = ttk.Frame(root)
        tf.grid(row=r, column=1, columnspan=3, sticky="w", **pad)
        for key, t in TASKS.items():
            ttk.Radiobutton(tf, text=t["label"], value=key,
                            variable=self.v["task"]).pack(side="left", padx=(0, 16))

        r += 1
        ttk.Label(root, text="Input").grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(root, textvariable=self.v["input"]).grid(row=r, column=1, sticky="ew", **pad)
        bf = ttk.Frame(root)
        bf.grid(row=r, column=2, columnspan=2, sticky="w")
        ttk.Button(bf, text="PDF / image…", command=self.pick_file).pack(side="left", padx=2)
        ttk.Button(bf, text="Folder…", command=self.pick_folder).pack(side="left", padx=2)

        r += 1
        ttk.Label(root, text="Output folder").grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(root, textvariable=self.v["output"]).grid(row=r, column=1, sticky="ew", **pad)
        ttk.Button(root, text="Browse…", command=self.pick_output).grid(row=r, column=2, sticky="w", padx=2)
        r += 1
        self.out_hint = ttk.Label(root, style="Hint.TLabel")
        self.out_hint.grid(row=r, column=1, columnspan=3, sticky="w", padx=8)

        r += 1
        ttk.Label(root, text="Model").grid(row=r, column=0, sticky="w", **pad)
        self.model_cb = ttk.Combobox(root, textvariable=self.v["model"])
        self.model_cb.grid(row=r, column=1, sticky="ew", **pad)
        ttk.Button(root, text="Refresh list", command=self.refresh_models).grid(
            row=r, column=2, sticky="w", padx=2)

        r += 1
        self.fb_label = ttk.Label(root, text="Fallback model")
        self.fb_label.grid(row=r, column=0, sticky="w", **pad)
        self.fb_cb = ttk.Combobox(root, textvariable=self.v["fallback"])
        self.fb_cb.grid(row=r, column=1, sticky="ew", **pad)
        self.fb_hint = ttk.Label(root, text="optional: retries pages the main model fumbles",
                                 style="Hint.TLabel")
        self.fb_hint.grid(row=r, column=2, columnspan=2, sticky="w")

        r += 1
        self.desc_label = ttk.Label(root)
        self.desc_label.grid(row=r, column=0, sticky="w", **pad)
        ttk.Entry(root, textvariable=self.v["desc"]).grid(row=r, column=1, columnspan=3, sticky="ew", **pad)
        r += 1
        self.desc_hint = ttk.Label(root, style="Hint.TLabel")
        self.desc_hint.grid(row=r, column=1, columnspan=3, sticky="w", padx=8)

        r += 1
        of = ttk.LabelFrame(root, text="Options", padding=8)
        of.grid(row=r, column=0, columnspan=4, sticky="ew", pady=(8, 4))
        self.cb_recursive = ttk.Checkbutton(of, text="Include subfolders (one .txt per PDF)",
                                            variable=self.b["recursive"])
        self.cb_images = ttk.Checkbutton(of, text="Show scans beside the text",
                                         variable=self.b["images"])
        self.cb_html = ttk.Checkbutton(of, text="Rebuild HTML only (no OCR)",
                                       variable=self.b["html_only"])
        self.cb_redo = ttk.Checkbutton(of, text="Retry flagged pages",
                                       variable=self.b["redo"])
        self.cb_pre = ttk.Checkbutton(of, text="Skip contrast boost",
                                      variable=self.b["no_pre"])
        self.cb_recursive.grid(row=0, column=0, sticky="w", padx=4)
        self.cb_images.grid(row=0, column=1, sticky="w", padx=4)
        self.cb_html.grid(row=0, column=2, sticky="w", padx=4)
        self.cb_redo.grid(row=1, column=0, sticky="w", padx=4, pady=(4, 0))
        self.cb_pre.grid(row=1, column=1, sticky="w", padx=4, pady=(4, 0))

        nf = ttk.Frame(of)
        nf.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(nf, text="Pages at once").pack(side="left", padx=(4, 4))
        ttk.Spinbox(nf, from_=1, to=6, width=4, textvariable=self.v["workers"]).pack(side="left")
        ttk.Label(nf, text="PDF pages").pack(side="left", padx=(16, 4))
        ttk.Entry(nf, width=12, textvariable=self.v["pages"]).pack(side="left")
        ttk.Label(nf, text="e.g. 1-20", style="Hint.TLabel").pack(side="left", padx=(4, 0))
        ttk.Label(nf, text="Stop after").pack(side="left", padx=(16, 4))
        ttk.Entry(nf, width=6, textvariable=self.v["limit"]).pack(side="left")
        ttk.Label(nf, text="pages (blank = all)", style="Hint.TLabel").pack(side="left", padx=(4, 0))

        r += 1
        cf = ttk.Frame(root)
        cf.grid(row=r, column=0, columnspan=4, sticky="ew", pady=(6, 2))
        cf.columnconfigure(1, weight=1)
        ttk.Label(cf, text="Command").grid(row=0, column=0, sticky="w", padx=8)
        ttk.Entry(cf, textvariable=self.v["cmd"], state="readonly").grid(row=0, column=1, sticky="ew")
        ttk.Button(cf, text="Copy", command=self.copy_cmd).grid(row=0, column=2, padx=4)

        r += 1
        af = ttk.Frame(root)
        af.grid(row=r, column=0, columnspan=4, sticky="ew", pady=(8, 4))
        self.run_btn = ttk.Button(af, text="Run", style="Run.TButton", command=self.run)
        self.run_btn.pack(side="left", padx=(8, 4))
        self.stop_btn = ttk.Button(af, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        ttk.Button(af, text="Open output folder", command=self.open_output).pack(side="left", padx=4)
        ttk.Label(af, textvariable=self.v["status"], style="Hint.TLabel").pack(side="left", padx=12)

        r += 1
        root.rowconfigure(r, weight=1)
        lf = ttk.Frame(root)
        lf.grid(row=r, column=0, columnspan=4, sticky="nsew", pady=(4, 0))
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        self.log = tk.Text(lf, height=14, wrap="none", font=("Consolas", 9),
                           state="disabled", relief="solid", borderwidth=1)
        self.log.grid(row=0, column=0, sticky="nsew")
        ys = ttk.Scrollbar(lf, orient="vertical", command=self.log.yview)
        ys.grid(row=0, column=1, sticky="ns")
        xs = ttk.Scrollbar(lf, orient="horizontal", command=self.log.xview)
        xs.grid(row=1, column=0, sticky="ew")
        self.log.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.log.tag_configure("err", foreground="#a32d2d")
        self.log.tag_configure("note", foreground="#185fa5")

    # ── settings ──────────────────────────────────────────────────────────────
    def _load(self):
        data = {}
        try:
            data = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except Exception:
            pass
        self.v["task"].set(data.get("task", "text"))
        self.v["workers"].set(data.get("workers", "2"))
        for k in ("input", "output", "model", "fallback", "desc", "pages", "limit"):
            self.v[k].set(data.get(k, ""))
        for k in self.b:
            self.b[k].set(bool(data.get(k, False)))
        self.models_by_task = data.get("models_by_task", {})
        self.desc_by_task = data.get("desc_by_task", {})
        self.geometry(data.get("geometry", "820x720"))

    def _save(self):
        data = {k: self.v[k].get() for k in
                ("task", "input", "output", "model", "fallback", "desc", "pages", "limit", "workers")}
        data.update({k: self.b[k].get() for k in self.b})
        self.models_by_task[self.v["task"].get()] = self.v["model"].get()
        data["models_by_task"] = self.models_by_task
        self.desc_by_task[self.v["task"].get()] = self.v["desc"].get()
        data["desc_by_task"] = self.desc_by_task
        data["geometry"] = self.geometry()
        try:
            SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ── behaviour ─────────────────────────────────────────────────────────────
    def on_task(self, initial=False):
        key = self.v["task"].get()
        if key not in TASKS:
            key = "text"
            self.v["task"].set(key)
        t = TASKS[key]
        if not initial:
            # remember the model chosen for the other task, restore this one's
            other = "tables" if key == "text" else "text"
            self.models_by_task[other] = self.v["model"].get()
            self.desc_by_task[other] = self.v["desc"].get()
            self.v["desc"].set(self.desc_by_task.get(key, ""))
        if not initial or not self.v["model"].get():
            self.v["model"].set(self.models_by_task.get(key) or t["default_model"])
        self.desc_label.configure(text=t["desc_label"])
        self.desc_hint.configure(text=t["desc_help"])
        text_mode = key == "text"
        for w in (self.fb_label, self.fb_cb, self.fb_hint):
            w.grid() if text_mode else w.grid_remove()
        self.cb_recursive.configure(state="normal" if text_mode else "disabled")
        self.cb_images.configure(state="disabled" if text_mode else "normal")
        self.cb_html.configure(state="disabled" if text_mode else "normal")
        self.update_cmd()

    def refresh_models(self, quiet=False):
        try:
            with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as r:
                names = sorted(m["name"] for m in json.load(r).get("models", []))
            names = [n[:-7] if n.endswith(":latest") else n for n in names]
            self.model_cb["values"] = names
            self.fb_cb["values"] = [""] + names
            self.v["status"].set(f"Ollama: {len(names)} models available")
        except Exception:
            self.v["status"].set("Ollama isn't responding: start it, then Refresh list")
            if not quiet:
                messagebox.showwarning("HTR Launcher",
                                       "Couldn't reach Ollama at localhost:11434.\n"
                                       "Start Ollama from the Start menu and try again.")

    def pick_file(self):
        f = filedialog.askopenfilename(
            title="Choose a PDF or image",
            filetypes=[("PDFs and images", "*.pdf *.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp"),
                       ("All files", "*.*")])
        if f:
            self.v["input"].set(str(Path(f)))

    def pick_folder(self):
        d = filedialog.askdirectory(title="Choose a folder")
        if d:
            self.v["input"].set(str(Path(d)))

    def pick_output(self):
        d = filedialog.askdirectory(title="Choose the output folder")
        if d:
            self.v["output"].set(str(Path(d)))

    def default_output(self) -> Path | None:
        inp = self.v["input"].get().strip()
        if not inp:
            return None
        p = Path(inp)
        stem = p.stem if p.suffix else p.name
        return p.parent / f"{stem}{TASKS[self.v['task'].get()]['out_suffix']}"

    def build_args(self) -> list[str]:
        key = self.v["task"].get()
        t = TASKS[key]
        args = [str(HERE / t["script"]), "--input", self.v["input"].get().strip()]
        if self.v["output"].get().strip():
            args += ["--output", self.v["output"].get().strip()]
        model = self.v["model"].get().strip()
        if model and model != t["default_model"]:
            args += ["--model", model]
        # always pass the description/title so the script never waits for typing
        args += ["--description" if key == "text" else "--title", self.v["desc"].get().strip()]
        if key == "text" and self.v["fallback"].get().strip():
            args += ["--fallback", self.v["fallback"].get().strip()]
        w = self.v["workers"].get().strip()
        if w.isdigit() and w != "2":
            args += ["--workers", w]
        if self.v["pages"].get().strip():
            args += ["--pages", self.v["pages"].get().strip()]
        if self.v["limit"].get().strip().isdigit():
            args += ["--limit", self.v["limit"].get().strip()]
        if self.b["redo"].get():
            args.append("--redo-flagged")
        if self.b["no_pre"].get():
            args.append("--no-preprocess")
        if key == "text" and self.b["recursive"].get():
            args.append("--recursive")
        if key == "tables" and self.b["images"].get():
            args.append("--images")
        if key == "tables" and self.b["html_only"].get():
            args.append("--html-only")
        return args

    def update_cmd(self):
        if self.v["task"].get() not in TASKS:
            return
        args = self.build_args()
        shown = ["python", Path(args[0]).name] + args[1:]
        self.v["cmd"].set(" ".join(quote(a) for a in shown))
        d = self.default_output()
        if self.v["output"].get().strip():
            self.out_hint.configure(text="")
        elif d:
            self.out_hint.configure(text=f"Blank = {d}")
        else:
            self.out_hint.configure(text="Blank = a new folder next to the input")

    def copy_cmd(self):
        self.clipboard_clear()
        self.clipboard_append(self.v["cmd"].get())
        self.v["status"].set("Command copied. Paste it into a terminal opened in the scripts folder.")

    def write_log(self, text: str, tag: str | None = None):
        self.log.configure(state="normal")
        self.log.insert("end", text, tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def run(self):
        if self.proc:
            return
        key = self.v["task"].get()
        script = HERE / TASKS[key]["script"]
        if not script.exists():
            messagebox.showerror("HTR Launcher", f"Can't find {script.name}.\n"
                                 f"Keep this launcher in the same folder as the scripts:\n{HERE}")
            return
        inp = self.v["input"].get().strip()
        if not inp or not Path(inp).exists():
            messagebox.showerror("HTR Launcher", "Choose an input PDF, image or folder first.")
            return
        if self.b["recursive"].get() and key == "text" and not Path(inp).is_dir():
            messagebox.showerror("HTR Launcher", "\"Include subfolders\" needs a folder as the input.")
            return
        self._save()
        self.last_out = Path(self.v["output"].get().strip()) if self.v["output"].get().strip() \
            else self.default_output()

        cmd = [python_exe(), "-u"] + self.build_args()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.write_log(self.v["cmd"].get() + "\n\n", "note")
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(HERE), env=env, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace",
                                         bufsize=1, creationflags=flags)
        except Exception as e:
            self.write_log(f"Couldn't start: {e}\n", "err")
            self.proc = None
            return
        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.v["status"].set("Running…")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen):
        for line in proc.stdout:
            self.lines.put(line)
        proc.wait()
        self.lines.put(None)

    def drain(self):
        try:
            while True:
                line = self.lines.get_nowait()
                if line is None:
                    code = self.proc.returncode if self.proc else 0
                    self.proc = None
                    self.run_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    if code == 0:
                        self.v["status"].set("Finished.")
                        self.write_log("\nFinished.\n", "note")
                    else:
                        self.v["status"].set(f"Stopped (exit code {code}). Run again to resume.")
                        self.write_log(f"\nStopped (exit code {code}). Running again resumes "
                                       f"where it left off.\n", "err")
                    break
                tag = "err" if ("ERROR" in line or "Traceback" in line) else None
                self.write_log(line, tag)
                if line.startswith("["):
                    self.v["status"].set(line.split("]")[0].strip("[ ").replace("  ", " "))
        except queue.Empty:
            pass
        self.after(100, self.drain)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.v["status"].set("Stopping…")

    def open_output(self):
        target = self.last_out or (Path(self.v["output"].get().strip())
                                   if self.v["output"].get().strip() else self.default_output())
        if not target or not target.exists():
            messagebox.showinfo("HTR Launcher", "No output folder yet. Run a job first.")
            return
        if sys.platform == "win32":
            os.startfile(target)
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("HTR Launcher",
                                       "A job is still running. Stop it and close?\n"
                                       "(Running it again later resumes where it stopped.)"):
                return
            self.proc.terminate()
        self._save()
        self.destroy()


if __name__ == "__main__":
    Launcher().mainloop()
