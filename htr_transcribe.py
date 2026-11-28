#!/usr/bin/env python3
r"""
HTR Transcription -- handwriting and text to .txt with Ollama OCR models
=========================================================================
Transcribes a folder of images, a folder of PDFs, a single PDF, or a single
image. Asks what the document is before starting and feeds that to the model.

Usage:
  python htr_transcribe.py --input scans
  python htr_transcribe.py --input scan.pdf
  python htr_transcribe.py --input scans --workers 3
  python htr_transcribe.py --input scans --fallback firered-ocr-q8
  python htr_transcribe.py --input scan.pdf --pages 10-25
  python htr_transcribe.py --input scans --description "Handwritten court minutes, 1840s"
  python htr_transcribe.py --input D:\Archive --recursive      (every PDF in every subfolder)
  python htr_transcribe.py --input scan.pdf --model richardyoung/lightonocr-3-4b

Output (default: <input>_transcripts next to the input):
  <page>.txt                one file per page
  <pdfname>_full.txt        all pages of a PDF joined, with page markers
  transcription_log.jsonl   per-page status, timing, flags
  run_info.json             description + settings, reused on re-runs

With --recursive, the output folder mirrors the input's subfolders and holds
one .txt per PDF (D:\Archive\1870\vol2.pdf -> D:\Archive_transcripts\1870\vol2.txt).
Page-by-page working files go in _work\ so an interrupted run can resume.

Re-running skips pages already transcribed. Pages that came back flagged
(loop, empty, no image) can be redone with --redo-flagged.

Requirements:  python -m pip install -r requirements.txt

Part of Local HTR. MIT License, see LICENSE.
"""

import argparse
import base64
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

if sys.platform == "win32":
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = _io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

Image.MAX_IMAGE_PIXELS = None   # large microfilm scans are legitimate

DEFAULT_MODEL = "glm-ocr-htr"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Models that need their own prompt grammar rather than an English instruction.
PROMPT_OVERRIDES = {
    "deepseek-ocr": "<|grounding|>Convert the document to markdown.",
    # LightOnOCR is trained on the bare image; any instruction is out of distribution.
    "lightonocr": "",
}

# Per-model request settings. LightOnOCR: its own sampling settings (no
# temperature override), no repeat penalty (it punishes legitimately repeated
# table values), larger images, room for dense pages, thinking off.
DEFAULT_PROFILE = {"dims": [1600, 1200, 900], "num_ctx": 10240, "min_predict": 0,
                   "options": {"temperature": 0, "repeat_penalty": 1.3}, "think": None}
MODEL_PROFILES = {
    "lightonocr": {"dims": [2048, 1536, 1120], "num_ctx": 16384, "min_predict": 8192,
                   "options": {}, "think": False},
}


def profile_for(model: str) -> dict:
    for key, prof in MODEL_PROFILES.items():
        if key in model.lower():
            return prof
    return DEFAULT_PROFILE

# ── Prompt ────────────────────────────────────────────────────────────────────

def build_prompt(description: str) -> str:
    d = description.strip().rstrip(".")
    context = f"This is a page from: {d}. " if d else ""
    return (
        f"{context}"
        "Transcribe all text exactly as it appears in the image. "
        "Preserve line breaks. "
        "If the page has a two-column layout, separate the columns with a pipe (|) character. "
        "Include any numbers or labels in the margins. "
        "Mark illegible words with [?]. "
        "Output the transcription only, with no commentary, notes, or explanations."
    )


def prompt_for(model: str, default_prompt: str) -> str:
    for key, p in PROMPT_OVERRIDES.items():
        if key in model.lower():
            return p
    return default_prompt

# ── Image handling ────────────────────────────────────────────────────────────

def preprocess(img: Image.Image) -> Image.Image:
    """Greyscale + mild histogram stretch to lift faded ink."""
    try:
        import numpy as np
        arr = np.asarray(img.convert("L"), dtype=np.float32)
        lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo) * 255, 0, 255)
        return Image.fromarray(arr.astype("uint8")).convert("RGB")
    except ImportError:
        return img.convert("RGB")


def to_b64(img: Image.Image, max_dim: int) -> str:
    w, h = img.size
    if max(w, h) > max_dim:
        s = max_dim / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


_pdf_lock = threading.Lock()   # pdfium isn't thread-safe; rendering is quick anyway


def pdf_page_count(path: Path) -> int:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        from pdf2image import pdfinfo_from_path
        return int(pdfinfo_from_path(str(path))["Pages"])
    with _pdf_lock:
        doc = pdfium.PdfDocument(str(path))
        try:
            return len(doc)
        finally:
            doc.close()


def render_pdf_page(path: Path, page_no: int, dpi: int) -> Image.Image:
    """Render one page (1-based) on demand, so big PDFs never sit in RAM whole."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        from pdf2image import convert_from_path
        return convert_from_path(str(path), dpi=dpi,
                                 first_page=page_no, last_page=page_no)[0]
    with _pdf_lock:
        doc = pdfium.PdfDocument(str(path))
        try:
            return doc[page_no - 1].render(scale=dpi / 72).to_pil()
        finally:
            doc.close()

# ── Output cleanup & quality checks ───────────────────────────────────────────

COMMENTARY_MARKERS = [
    "president's notes", "final check:", "transcription notes", "notes:",
    "note:", "summary:", "analysis:", "this document has been",
    "this text appears to", "in practice, converting", "handwriting style suggests",
    "legal terms such as", "i'm now transcribing", "i have transcribed",
]
REFUSALS = ["please provide the image", "no image", "did not appear",
            "i cannot see", "i can't see", "please upload"]
BAD_FLAGS = {"loop_cut", "no_image", "empty", "failed"}


def clean_output(text: str) -> tuple[str, list[str]]:
    """Strip code fences, cut trailing commentary, truncate repetition loops."""
    flags: list[str] = []
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*\n", "", t)
    t = re.sub(r"\n```\s*$", "", t)

    # Commentary: cut at the first line (after the first) starting with a marker
    lines = t.split("\n")
    for i, line in enumerate(lines):
        low = line.strip().lower().lstrip("#*>- ")
        if i > 0 and any(low.startswith(m) for m in COMMENTARY_MARKERS):
            t = "\n".join(lines[:i]).rstrip()
            flags.append("commentary_cut")
            break

    # Repetition loop: a 20+ char line seen a third time -> keep up to its first copy
    seen: dict[str, int] = {}
    lines = t.split("\n")
    for line in lines:
        k = line.strip()
        if len(k) < 20:
            continue
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= 3:
            first = next(j for j, l in enumerate(lines) if l.strip() == k)
            t = "\n".join(lines[:first + 1]).rstrip()
            flags.append("loop_cut")
            break

    if any(r in t.lower() for r in REFUSALS):
        flags.append("no_image")
    if len(t.split()) < 5:
        flags.append("empty")
    return t, flags

# ── Ollama ────────────────────────────────────────────────────────────────────

class Ollama:
    def __init__(self, api: str, keep_alive: str = "15m"):
        import requests
        self.api = api.rstrip("/")
        self.keep_alive = keep_alive
        self.http = requests.Session()

    def has(self, model: str) -> bool:
        r = self.http.get(f"{self.api}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        return any(n == model or n.startswith(model + ":") for n in names)

    def warm(self, model: str) -> None:
        """Load the model once up front; it then stays resident between pages."""
        try:
            self.http.post(f"{self.api}/api/generate",
                           json={"model": model, "keep_alive": self.keep_alive},
                           timeout=300)
        except Exception:
            pass

    def unload(self, model: str) -> None:
        try:
            self.http.post(f"{self.api}/api/generate",
                           json={"model": model, "keep_alive": 0}, timeout=15)
        except Exception:
            pass

    def transcribe(self, model: str, img: Image.Image, prompt: str,
                   num_predict: int) -> str:
        import requests
        prof = profile_for(model)
        last_err = ""
        dims = list(prof["dims"])
        send_think = prof["think"] is not None
        while dims:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt,
                              "images": [to_b64(img, dims[0])]}],
                "options": {**prof["options"], "num_ctx": prof["num_ctx"],
                            "num_predict": max(num_predict, prof["min_predict"])},
                "keep_alive": self.keep_alive,
                "stream": False,
            }
            if send_think:
                payload["think"] = prof["think"]
            try:
                r = self.http.post(f"{self.api}/api/chat", json=payload, timeout=900)
                if r.status_code == 400 and send_think and "think" in r.text.lower():
                    send_think = False            # Ollama without thinking support
                    continue
                if r.status_code == 500:
                    last_err = r.text[:200]
                    dims.pop(0)                   # retry with a smaller image
                    continue
                r.raise_for_status()
                text = r.json()["message"]["content"]
                return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            except requests.RequestException as e:
                last_err = str(e)
                break
        return f"[ERROR: {last_err}]"

# ── Pages ─────────────────────────────────────────────────────────────────────

class Page:
    def __init__(self, key: str, loader: Callable[[], Image.Image], label: str,
                 work: Path, group: Optional[Path] = None, page_no: int = 0):
        self.key = key            # unique id used in the log
        self.loader = loader      # returns a PIL image
        self.label = label        # shown in progress output
        self.work = work          # per-page text file
        self.group = group        # combined text file for the source PDF
        self.page_no = page_no


def parse_range(spec: str, n: int) -> list[int]:
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a or 1), int(b or n) + 1))
        elif part:
            pages.add(int(part))
    return sorted(p for p in pages if 1 <= p <= n)


def collect_pages(inp: Path, out_dir: Path, dpi: int, page_spec: Optional[str],
                  recursive: bool) -> tuple[list[Page], list[str]]:
    """Returns (pages, problems). problems lists PDFs that couldn't be opened."""
    problems: list[str] = []

    def pdf_pages(pdf: Path, rel: Optional[Path]) -> list[Page]:
        try:
            n = pdf_page_count(pdf)
        except Exception as e:
            problems.append(f"{rel or pdf.name}: {e}")
            return []
        nums = parse_range(page_spec, n) if page_spec else range(1, n + 1)
        width = len(str(n))
        out = []
        for i in nums:
            loader = (lambda p=pdf, i=i: render_pdf_page(p, i, dpi))
            if rel is None:   # flat layout: page files sit beside a _full.txt
                stem = f"{pdf.stem}-p{i:0{width}d}"
                out.append(Page(stem, loader, f"{pdf.name} p{i}", out_dir / f"{stem}.txt",
                                group=out_dir / f"{pdf.stem}_full.txt", page_no=i))
            else:             # mirrored tree: one .txt per PDF, page files in _work
                work = out_dir / "_work" / rel.parent / pdf.stem / f"p{i:0{width}d}.txt"
                out.append(Page(f"{rel.as_posix()}#p{i}", loader, f"{rel.as_posix()} p{i}",
                                work, group=out_dir / rel.with_suffix(".txt"), page_no=i))
        return out

    def img_page(p: Path) -> Page:
        return Page(p.stem, (lambda p=p: Image.open(p)), p.name, out_dir / f"{p.stem}.txt")

    if inp.is_file():
        pages = pdf_pages(inp, None) if inp.suffix.lower() == ".pdf" else [img_page(inp)]
        return pages, problems

    pages: list[Page] = []
    if recursive:
        out_res = out_dir.resolve()
        pdfs = sorted((f for f in inp.rglob("*")
                       if f.is_file() and f.suffix.lower() == ".pdf"
                       and out_res not in f.resolve().parents),
                      key=lambda f: [x.lower() for x in f.relative_to(inp).parts])
        for f in pdfs:
            pages.extend(pdf_pages(f, f.relative_to(inp)))
        return pages, problems

    for p in sorted(inp.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            pages.append(img_page(p))
        elif p.suffix.lower() == ".pdf":
            pages.extend(pdf_pages(p, None))
    return pages, problems


def write_combined(group: Path, plist: list[Page]) -> bool:
    """Join a PDF's pages into one text file. Returns True if every page was done."""
    parts, complete = [], True
    for p in sorted(plist, key=lambda x: x.page_no):
        if p.work.exists():
            body = p.work.read_text(encoding="utf-8").rstrip()
        else:
            body, complete = "[not yet transcribed]", False
        parts.append(f"===== Page {p.page_no} =====\n{body}\n")
    group.parent.mkdir(parents=True, exist_ok=True)
    group.write_text("\n".join(parts), encoding="utf-8")
    return complete

# ── Main ──────────────────────────────────────────────────────────────────────

def ask_description(prev: str) -> str:
    print("\nWhat is this document? (given to the model as context)")
    print("  e.g.  Handwritten court minutes, 1840s")
    print("        19th-century land deeds, cursive English")
    if prev:
        print(f'\n  Enter = reuse "{prev}"     - = no description')
    else:
        print("\n  Enter = skip")
    try:
        ans = input("\nDescription: ").strip()
    except (EOFError, KeyboardInterrupt):
        ans = ""
    if ans == "-":
        return ""
    return ans or prev


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Transcribe images or PDFs with an Ollama OCR model",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--input", required=True,
                    help="Image folder, PDF, folder of PDFs, or single image")
    ap.add_argument("--recursive", action="store_true",
                    help="Read every PDF in the folder and its subfolders; write one .txt per PDF, "
                         "mirroring the subfolders in the output folder")
    ap.add_argument("--output", help="Output folder (default: <input>_transcripts)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"Primary model (default: {DEFAULT_MODEL})")
    ap.add_argument("--fallback",
                    help="Second model, tried only on pages the primary flags (e.g. firered-ocr-q8)")
    ap.add_argument("--description", help="Document description (skips the question)")
    ap.add_argument("--workers", type=int, default=2,
                    help="Pages in flight at once (default 2; needs OLLAMA_NUM_PARALLEL >= this)")
    ap.add_argument("--pages", help="PDF page range, e.g. 1-20 or 3,7,10-12")
    ap.add_argument("--limit", type=int, help="Stop after N pages")
    ap.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default 200)")
    ap.add_argument("--max-tokens", type=int, default=2000,
                    help="Output cap per page (default 2000)")
    ap.add_argument("--no-preprocess", action="store_true", help="Skip contrast normalisation")
    ap.add_argument("--redo-flagged", action="store_true",
                    help="Re-transcribe pages the log marks as failed/looped/empty")
    ap.add_argument("--no-combine", action="store_true",
                    help="Don't write the joined _full.txt for PDFs")
    ap.add_argument("--ollama-api", default="http://localhost:11434")
    args = ap.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        sys.exit(f"ERROR: '{inp}' not found.")

    # ── Ollama & models ──
    ol = Ollama(args.ollama_api)
    for m in [args.model] + ([args.fallback] if args.fallback else []):
        try:
            ok = ol.has(m)
        except Exception as e:
            sys.exit(f"ERROR: can't reach Ollama at {args.ollama_api} ({e}). Is it running?")
        if not ok:
            sys.exit(f"ERROR: model '{m}' isn't in Ollama. Run setup_htr.bat, or: ollama pull {m}")

    # ── Pages ──
    if args.recursive and not inp.is_dir():
        sys.exit("ERROR: --recursive needs a folder as --input.")
    default_out = inp.parent / f"{inp.stem if inp.is_file() else inp.name}_transcripts"
    out_dir = Path(args.output) if args.output else default_out
    if args.recursive:
        print("Scanning for PDFs ...", flush=True)
    try:
        pages, problems = collect_pages(inp, out_dir, args.dpi, args.pages, args.recursive)
    except ImportError:
        sys.exit("ERROR: PDF support needs pypdfium2:  python -m pip install pypdfium2")
    for msg in problems:
        print(f"  SKIPPED (can't open): {msg}")
    if not pages:
        sys.exit(f"ERROR: no {'PDFs' if args.recursive else 'images or PDFs'} found in '{inp}'.")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "transcription_log.jsonl"
    info_path = out_dir / "run_info.json"

    # Latest log entry per page decides whether it's still flagged
    still_flagged: set[str] = set()
    if args.redo_flagged and log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if set(rec.get("flags", [])) & BAD_FLAGS:
                still_flagged.add(rec["page"])
            else:
                still_flagged.discard(rec["page"])

    existing = {p.key for p in pages if p.work.exists()}
    todo = [p for p in pages if p.key not in existing or p.key in still_flagged]
    if args.limit:
        todo = todo[:args.limit]

    print(f"\nInput         : {inp}")
    n_pdfs = len({p.group for p in pages if p.group})
    if n_pdfs:
        print(f"PDFs found    : {n_pdfs}")
    print(f"Pages found   : {len(pages)}")
    print(f"Already done  : {len(existing)}")
    print(f"To transcribe : {len(todo)}")
    if not todo:
        print("\nNothing to do.")
        return

    # ── Description (remembered per output folder) ──
    prev = ""
    if info_path.exists():
        try:
            prev = json.loads(info_path.read_text(encoding="utf-8")).get("description", "")
        except Exception:
            pass
    description = args.description if args.description is not None else ask_description(prev)
    base_prompt = build_prompt(description)
    info_path.write_text(json.dumps({
        "description": description, "model": args.model, "fallback": args.fallback,
        "updated": datetime.now().isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")

    print(f"\nContext       : {description or '(none)'}")
    print(f"Model         : {args.model}" + (f"  (fallback: {args.fallback})" if args.fallback else ""))
    print(f"Workers       : {args.workers}")
    print(f"Output        : {out_dir.resolve()}")
    print("\nLoading model ...", flush=True)
    ol.warm(args.model)
    print(f"Started       : {datetime.now():%Y-%m-%d %H:%M:%S}\n")

    def work(page: Page) -> dict:
        t0 = time.time()
        try:
            img = page.loader()
            img = img.convert("RGB") if args.no_preprocess else preprocess(img)
        except Exception as e:
            return {"page": page, "text": f"[ERROR loading page: {e}]",
                    "flags": ["failed"], "model": "-", "seconds": time.time() - t0}

        raw = ol.transcribe(args.model, img, prompt_for(args.model, base_prompt), args.max_tokens)
        text, flags = (raw, ["failed"]) if raw.startswith("[ERROR") else clean_output(raw)
        used = args.model

        if args.fallback and set(flags) & BAD_FLAGS:
            raw2 = ol.transcribe(args.fallback, img, prompt_for(args.fallback, base_prompt),
                                 args.max_tokens)
            if not raw2.startswith("[ERROR"):
                text2, flags2 = clean_output(raw2)
                if not set(flags2) & BAD_FLAGS:
                    text, flags, used = text2, flags2 + ["fallback"], args.fallback
        return {"page": page, "text": text, "flags": flags, "model": used,
                "seconds": time.time() - t0}

    # Pages still to do per PDF, so each PDF's text file is written the
    # moment its last page finishes rather than at the very end.
    groups: dict[Path, list[Page]] = {}
    for p in pages:
        if p.group:
            groups.setdefault(p.group, []).append(p)
    remaining: dict[Path, int] = {}
    for p in todo:
        if p.group:
            remaining[p.group] = remaining.get(p.group, 0) + 1

    done = failed = flagged = 0
    flagged_pages: list[str] = []
    started = time.time()
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = [pool.submit(work, p) for p in todo]

    with open(log_path, "a", encoding="utf-8", newline="\n") as log_fh:
        try:
            for fut in as_completed(futures):
                res = fut.result()
                page: Page = res["page"]
                page.work.parent.mkdir(parents=True, exist_ok=True)
                page.work.write_text(res["text"] + "\n", encoding="utf-8")
                if page.group and not args.no_combine:
                    remaining[page.group] -= 1
                    if remaining[page.group] == 0:
                        write_combined(page.group, groups[page.group])

                done += 1
                bad = set(res["flags"]) & BAD_FLAGS
                if "failed" in res["flags"]:
                    failed += 1
                elif bad:
                    flagged += 1
                if bad:
                    flagged_pages.append(page.key)

                rate = done / max(time.time() - started, 0.1)   # real throughput
                eta = datetime.now() + timedelta(seconds=(len(todo) - done) / rate)
                tag = ",".join(res["flags"]) or "ok"
                print(f"[{done:5d}/{len(todo)}  ETA {eta:%H:%M}]  {page.label:<34} "
                      f"{res['seconds']:5.1f}s  [{tag}]", flush=True)

                log_fh.write(json.dumps({
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "page": page.key, "model": res["model"],
                    "flags": res["flags"], "seconds": round(res["seconds"], 1),
                }) + "\n")
                log_fh.flush()
        except KeyboardInterrupt:
            print("\nInterrupted. Finishing pages already in flight; re-run to continue.")
            pool.shutdown(wait=True, cancel_futures=True)
    pool.shutdown(wait=True)

    ol.unload(args.model)
    if args.fallback:
        ol.unload(args.fallback)

    # ── Joined file per PDF (also covers PDFs finished on earlier runs) ──
    incomplete = []
    if not args.no_combine:
        for g, plist in groups.items():
            if not write_combined(g, plist):
                incomplete.append(g)

    elapsed = time.time() - started
    print(f"\n{'=' * 60}")
    print(f"Done: {done} pages in {elapsed / 60:.1f} min "
          f"({elapsed / max(done, 1):.1f}s/page effective)")
    print(f"Failed: {failed}   Flagged: {flagged}")
    if flagged_pages:
        shown = ", ".join(sorted(flagged_pages)[:10])
        more = f" (+{len(flagged_pages) - 10} more)" if len(flagged_pages) > 10 else ""
        print(f"Check: {shown}{more}")
        print("Retry them with --redo-flagged (add --fallback firered-ocr-q8 for a second opinion).")
    if groups and not args.no_combine:
        print(f"PDFs written: {len(groups) - len(incomplete)} complete"
              + (f", {len(incomplete)} unfinished (re-run to complete)" if incomplete else ""))
    if args.recursive:
        print(f"Page-by-page files are in {(out_dir / '_work').resolve()}; "
              "delete that folder once you're happy with the results.")
    print(f"Output: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
