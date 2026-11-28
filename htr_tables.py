#!/usr/bin/env python3
"""
Tables to HTML -- LightOnOCR-3 via Ollama
=========================================
Transcribes a folder of images, a folder of PDFs, a single PDF, or a single
image with LightOnOCR-3, and writes the results as formatted HTML pages with
real tables. Built for lists, registers and other tabular documents.

Usage:
  python htr_tables.py --input list_1870.pdf
  python htr_tables.py --input scans_folder --workers 3
  python htr_tables.py --input list_1870.pdf --pages 1-20 --images
  python htr_tables.py --input list_1870.pdf --html-only     (rebuild HTML, no OCR)

Output (default: <input>_html next to the input):
  <name>.html            the whole document: contents + every page
  <name>_tables.csv      every table row, with page and table number
  pages/<page>.html      one page per file (with --images: scan beside the text)
  pages/<page>.md        cleaned model output (what the HTML is built from)
  raw/<page>.txt         untouched model output, kept for checking
  transcription_log.jsonl, run_info.json

Notes on the model:
  LightOnOCR-3 is trained to take ONLY an image, with no instructions, so the
  document title you give is used for the HTML pages, not sent to the model.
  Re-running skips finished pages; --redo-flagged retries looped/truncated ones.

Requirements:  python -m pip install -r requirements.txt

Part of Local HTR. MIT License, see LICENSE.
"""

import argparse
import base64
import csv
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

if sys.platform == "win32":
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = _io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

Image.MAX_IMAGE_PIXELS = None

DEFAULT_MODEL = "richardyoung/lightonocr-3-4b"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
BAD_FLAGS = {"loop_cut", "truncated", "empty", "no_image", "failed"}

# ═════════════════════════════════════════════════════════════════════════════
# Images and PDFs
# ═════════════════════════════════════════════════════════════════════════════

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


def resized(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    s = max_dim / max(w, h)
    return img.resize((int(w * s), int(h * s)), Image.LANCZOS)


def to_b64(img: Image.Image, max_dim: int) -> str:
    buf = BytesIO()
    resized(img, max_dim).save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


_pdf_lock = threading.Lock()   # pdfium isn't thread-safe


def pdf_page_count(path: Path) -> int:
    import pypdfium2 as pdfium
    with _pdf_lock:
        doc = pdfium.PdfDocument(str(path))
        try:
            return len(doc)
        finally:
            doc.close()


def render_pdf_page(path: Path, page_no: int, dpi: int) -> Image.Image:
    import pypdfium2 as pdfium
    with _pdf_lock:
        doc = pdfium.PdfDocument(str(path))
        try:
            return doc[page_no - 1].render(scale=dpi / 72).to_pil()
        finally:
            doc.close()


class Page:
    def __init__(self, stem: str, loader: Callable[[], Image.Image], label: str):
        self.stem = stem      # output filename stem
        self.loader = loader  # returns a PIL image
        self.label = label    # human-readable name


def parse_range(spec: str, n: int) -> list[int]:
    nums: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            nums.update(range(int(a or 1), int(b or n) + 1))
        elif part:
            nums.add(int(part))
    return sorted(x for x in nums if 1 <= x <= n)


def collect_pages(inp: Path, dpi: int, spec: Optional[str]) -> list[Page]:
    def pdf_pages(pdf: Path) -> list[Page]:
        n = pdf_page_count(pdf)
        nums = parse_range(spec, n) if spec else range(1, n + 1)
        w = len(str(n))
        return [Page(f"{pdf.stem}-p{i:0{w}d}",
                     (lambda p=pdf, i=i: render_pdf_page(p, i, dpi)),
                     f"{pdf.name}, page {i}") for i in nums]

    def img_page(p: Path) -> Page:
        return Page(p.stem, (lambda p=p: Image.open(p)), p.name)

    if inp.is_file():
        return pdf_pages(inp) if inp.suffix.lower() == ".pdf" else [img_page(inp)]
    pages: list[Page] = []
    for p in sorted(inp.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            pages.append(img_page(p))
        elif p.suffix.lower() == ".pdf":
            pages.extend(pdf_pages(p))
    return pages

# ═════════════════════════════════════════════════════════════════════════════
# Ollama
# ═════════════════════════════════════════════════════════════════════════════

class Ollama:
    def __init__(self, api: str, num_ctx: int, keep_alive: str = "15m"):
        import requests
        self.api = api.rstrip("/")
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.http = requests.Session()
        self.send_think = True   # LightOnOCR-3 4B is Qwen3.5-based: thinking off

    def has(self, model: str) -> bool:
        r = self.http.get(f"{self.api}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        return any(n == model or n.startswith(model + ":") for n in names)

    def warm(self, model: str) -> None:
        try:
            self.http.post(f"{self.api}/api/generate",
                           json={"model": model, "keep_alive": self.keep_alive}, timeout=300)
        except Exception:
            pass

    def unload(self, model: str) -> None:
        try:
            self.http.post(f"{self.api}/api/generate",
                           json={"model": model, "keep_alive": 0}, timeout=15)
        except Exception:
            pass

    def ocr(self, model: str, img: Image.Image, prompt: str,
            max_dim: int, num_predict: int) -> tuple[str, str]:
        """Returns (text, done_reason). text starts with [ERROR on failure."""
        import requests
        dims = [max_dim, int(max_dim * 0.75), int(max_dim * 0.55)]
        last = ""
        i = 0
        while i < len(dims):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt,
                              "images": [to_b64(img, dims[i])]}],
                # No temperature / repeat-penalty overrides: the model's own
                # settings are tuned for it, and a repeat penalty would punish
                # tables, where repeated values ("do.", dates) are legitimate.
                "options": {"num_ctx": self.num_ctx, "num_predict": num_predict},
                "keep_alive": self.keep_alive,
                "stream": False,
            }
            if self.send_think:
                payload["think"] = False
            try:
                r = self.http.post(f"{self.api}/api/chat", json=payload, timeout=900)
            except requests.RequestException as e:
                return f"[ERROR: {e}]", ""
            if r.status_code == 400 and "think" in r.text.lower() and self.send_think:
                self.send_think = False          # older Ollama / no thinking support
                continue
            if r.status_code == 500:
                last = r.text[:200]
                i += 1                           # retry with a smaller image
                continue
            if not r.ok:
                return f"[ERROR: HTTP {r.status_code} {r.text[:200]}]", ""
            data = r.json()
            return data["message"]["content"], data.get("done_reason", "")
        return f"[ERROR: {last}]", ""

# ═════════════════════════════════════════════════════════════════════════════
# Cleaning model output
# ═════════════════════════════════════════════════════════════════════════════

REFUSALS = ["please provide the image", "no image was", "i cannot see", "please upload"]


def clean_output(text: str, done_reason: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    t = re.sub(r"^\s*</?think>\s*", "", t).strip()
    t = re.sub(r"^```[a-zA-Z]*\s*\n", "", t)
    t = re.sub(r"\n```\s*$", "", t)

    # Repetition loops: runs of identical lines. Long runs are cut anywhere;
    # shorter runs only when the output also hit the token limit (a loop
    # almost always runs until it does). Keeps one copy of the line.
    lines = t.split("\n")
    out: list[str] = []
    run = 0
    cut = False
    hit_limit = done_reason == "length"
    for line in lines:
        key = line.strip()
        if out and key and key == out[-1].strip() and len(key) >= 10:
            run += 1
            if run >= 6 or (hit_limit and run >= 3):
                cut = True
                break
            out.append(line)
        else:
            run = 1
            out.append(line)
    if cut:
        while len(out) > 1 and out[-1].strip() == out[-2].strip():
            out.pop()
        flags.append("loop_cut")
        t = "\n".join(out).rstrip()
    elif hit_limit:
        flags.append("truncated")

    if any(r in t.lower() for r in REFUSALS):
        flags.append("no_image")
    if len(re.sub(r"<[^>]+>|[|\-\s:]", " ", t).split()) < 3:
        flags.append("empty")
    return t, flags

# ═════════════════════════════════════════════════════════════════════════════
# Markdown -> safe HTML
# ═════════════════════════════════════════════════════════════════════════════

def fix_latex(s: str) -> str:
    """The model writes superscripts like 9$^{th}$; turn those into <sup>."""
    s = re.sub(r"\$\s*\^\s*\{([^}$\n]{1,12})\}\s*\$", r"<sup>\1</sup>", s)
    s = re.sub(r"\$\s*\^\s*([A-Za-z0-9]{1,6})\s*\$", r"<sup>\1</sup>", s)
    s = re.sub(r"\$\s*_\s*\{([^}$\n]{1,12})\}\s*\$", r"<sub>\1</sub>", s)
    s = re.sub(r"\$\s*\\text\{([^}$\n]{1,40})\}\s*\$", r"\1", s)
    return s


ALLOWED_TAGS = {"p", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li",
                "blockquote", "pre", "code", "em", "strong", "b", "i", "u", "s", "sup",
                "sub", "span", "div", "table", "thead", "tbody", "tfoot", "tr", "th",
                "td", "caption", "colgroup", "col"}
VOID_TAGS = {"br", "hr", "col"}
DROP_WITH_CONTENT = {"script", "style", "iframe", "object", "embed", "svg", "math",
                     "noscript", "template", "head", "title"}


class Sanitizer(HTMLParser):
    """Keep a small allowlist of formatting/table tags; everything else becomes
    plain text. Model output is data, so nothing active survives."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[str] = []
        self.skip = 0

    def _attrs(self, tag: str, attrs) -> str:
        keep = []
        for k, v in attrs:
            k = k.lower()
            v = v or ""
            if k in ("colspan", "rowspan") and v.strip().isdigit() and 0 < int(v) < 100:
                keep.append(f'{k}="{int(v)}"')
            elif k == "align" and v.lower() in ("left", "right", "center"):
                keep.append(f'style="text-align:{v.lower()}"')
            elif k == "style":
                m = re.fullmatch(r"\s*text-align:\s*(left|right|center);?\s*", v, re.I)
                if m:
                    keep.append(f'style="text-align:{m.group(1).lower()}"')
        return (" " + " ".join(keep)) if keep else ""

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in DROP_WITH_CONTENT:
            self.skip += 1
            return
        if self.skip or tag not in ALLOWED_TAGS:
            return
        if tag == "table":
            self.out.append('<div class="tbl">')
        self.out.append(f"<{tag}{self._attrs(tag, attrs)}>")
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag.lower() not in VOID_TAGS and self.stack and self.stack[-1] == tag.lower():
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in DROP_WITH_CONTENT:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip or tag not in self.stack:
            return
        while self.stack:
            t = self.stack.pop()
            self.out.append(f"</{t}>")
            if t == "table":
                self.out.append("</div>")
            if t == tag:
                break

    def handle_data(self, data):
        if not self.skip:
            self.out.append(html.escape(data, quote=False))

    def result(self) -> str:
        self.close()
        while self.stack:
            t = self.stack.pop()
            self.out.append(f"</{t}>")
            if t == "table":
                self.out.append("</div>")
        return "".join(self.out)


def md_to_html(md_text: str) -> str:
    import markdown
    s = fix_latex(md_text)
    # Raw HTML tables need blank lines around them to pass through Markdown intact
    s = re.sub(r"[ \t]*(<table\b)", r"\n\n\1", s, flags=re.I)
    s = re.sub(r"(</table>)[ \t]*", r"\1\n\n", s, flags=re.I)
    body = markdown.markdown(s, extensions=["tables", "sane_lists", "nl2br"])
    san = Sanitizer()
    san.feed(body)
    return san.result()


class TableGrabber(HTMLParser):
    """Pull rows out of (sanitized) HTML tables, for the CSV."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[str]]] = []
        self.depth = 0
        self.row: Optional[list[str]] = None
        self.cell: Optional[list[str]] = None
        self.span = 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.tables.append([])
        elif self.depth == 1 and tag == "tr":
            self.row = []
        elif self.depth == 1 and tag in ("td", "th") and self.row is not None:
            self.cell = []
            span = dict(attrs).get("colspan", "1")
            self.span = int(span) if span and span.isdigit() else 1
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag == "table":
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            text = re.sub(r"\s+", " ", "".join(self.cell)).strip()
            self.row.extend([text] + [""] * (self.span - 1))
            self.cell = None
        elif self.depth == 1 and tag == "tr" and self.row is not None:
            if any(c for c in self.row):
                self.tables[-1].append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

# ═════════════════════════════════════════════════════════════════════════════
# HTML pages
# ═════════════════════════════════════════════════════════════════════════════

CSS = """
:root{--ink:#1d1d1b;--muted:#6b6a64;--rule:#cfcdc4;--head:#ece9df;--zebra:#f8f7f2;
--flag:#a32d2d;--flagbg:#fcebeb;--bg:#fffefb;--link:#185fa5}
@media (prefers-color-scheme:dark){:root{--ink:#e8e6df;--muted:#a3a19a;--rule:#45443f;
--head:#2c2b28;--zebra:#232320;--flag:#f09595;--flagbg:#3a1d1d;--bg:#1a1a18;--link:#85b7eb}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 Georgia,"Iowan Old Style","Times New Roman",serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:21px}h2{font-size:18px}
header h1{font-size:26px;font-weight:normal;margin:0 0 4px}
header p{margin:0;color:var(--muted);font:13px/1.5 system-ui,sans-serif}
a{color:var(--link)}
nav.pager{display:flex;gap:16px;font:13px system-ui,sans-serif;margin:12px 0 20px}
.toc{columns:3 220px;font:13px/1.8 system-ui,sans-serif;padding:0;list-style:none;margin:16px 0}
.toc .flag{color:var(--flag)}
section.page{border-top:2px solid var(--rule);margin-top:40px;padding-top:10px}
section.page>h2{font:600 13px system-ui,sans-serif;letter-spacing:.04em;color:var(--muted);
text-transform:uppercase;margin:0 0 12px;display:flex;gap:12px;align-items:baseline}
.badge{font:12px system-ui,sans-serif;color:var(--flag);background:var(--flagbg);
padding:2px 8px;border-radius:4px;text-transform:none;letter-spacing:0}
.tbl{overflow-x:auto;margin:12px 0 20px}
table{border-collapse:collapse;font-size:14px;line-height:1.4}
th,td{border:1px solid var(--rule);padding:4px 8px;vertical-align:top;text-align:left}
thead th,tr:first-child th{background:var(--head);font-weight:600}
tbody tr:nth-child(even){background:var(--zebra)}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:start}
.split figure{margin:0;position:sticky;top:12px}
.split img{width:100%;height:auto;border:1px solid var(--rule)}
@media (max-width:900px){.split{grid-template-columns:1fr}.split figure{position:static}}
@media print{nav,.toc{display:none}section.page{break-before:page;border:0}
thead{display:table-header-group}tr{break-inside:avoid}body{background:#fff;color:#000}}
"""


def page_doc(title: str, heading: str, sub: str, body: str) -> str:
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>"
            f"<header><h1>{html.escape(heading)}</h1><p>{sub}</p></header>"
            f"{body}</main></body></html>\n")


def badge(flags: list[str]) -> str:
    bad = [f for f in flags if f in BAD_FLAGS]
    if not bad:
        return ""
    words = {"loop_cut": "repetition removed, check end of page",
             "truncated": "cut off, page may be incomplete",
             "empty": "no text found", "no_image": "model did not see the image",
             "failed": "transcription failed"}
    return f'<span class="badge">{html.escape("; ".join(words.get(b, b) for b in bad))}</span>'


def build_outputs(pages: list[Page], out_dir: Path, name: str, title: str,
                  model: str, flags_by_page: dict[str, list[str]], with_images: bool) -> dict:
    pdir = out_dir / "pages"
    done = [p for p in pages if (pdir / f"{p.stem}.md").exists()]
    sub_base = (f"Transcribed with {html.escape(model)}. Machine transcription: "
                f"check names and numbers against the original.")

    sections, toc, csv_rows = [], [], []
    for idx, p in enumerate(done):
        md = (pdir / f"{p.stem}.md").read_text(encoding="utf-8")
        frag = md_to_html(md) if md.strip() else '<p><em>[No text found on this page]</em></p>'
        flags = flags_by_page.get(p.stem, [])
        anchor = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)

        # tables -> CSV
        g = TableGrabber()
        g.feed(frag)
        for t_no, table in enumerate(g.tables, 1):
            for row in table:
                csv_rows.append([p.label, t_no] + row)

        # per-page file
        prev_l = f'<a href="{done[idx - 1].stem}.html">&larr; Previous</a>' if idx else "<span></span>"
        next_l = (f'<a href="{done[idx + 1].stem}.html">Next &rarr;</a>'
                  if idx + 1 < len(done) else "<span></span>")
        nav = (f'<nav class="pager">{prev_l}<a href="../{html.escape(name)}.html#{anchor}">'
               f"Whole document</a>{next_l}</nav>")
        img_rel = f"../images/{p.stem}.jpg"
        if with_images and (out_dir / "images" / f"{p.stem}.jpg").exists():
            inner = (f'<div class="split"><figure><a href="{img_rel}"><img src="{img_rel}" '
                     f'alt="Scan of {html.escape(p.label)}"></a></figure><div>{frag}</div></div>')
        else:
            inner = frag
        (pdir / f"{p.stem}.html").write_text(
            page_doc(f"{title}: {p.label}", title,
                     f"{html.escape(p.label)} &middot; {sub_base} {badge(flags)}",
                     nav + inner), encoding="utf-8")

        # combined document
        sections.append(f'<section class="page" id="{anchor}"><h2>{html.escape(p.label)} '
                        f'<a href="pages/{p.stem}.html">open page</a>{badge(flags)}</h2>'
                        f"{frag}</section>")
        cls = ' class="flag"' if set(flags) & BAD_FLAGS else ""
        toc.append(f'<li{cls}><a href="#{anchor}">{html.escape(p.label)}</a></li>')

    pending = len(pages) - len(done)
    sub = (f"{len(done)} pages" + (f", {pending} not yet transcribed" if pending else "")
           + f" &middot; {sub_base} &middot; Built {datetime.now():%Y-%m-%d %H:%M}")
    body = f'<ul class="toc">{"".join(toc)}</ul>' + "".join(sections)
    (out_dir / f"{name}.html").write_text(page_doc(title, title, sub, body), encoding="utf-8")

    csv_path = out_dir / f"{name}_tables.csv"
    if csv_rows:
        width = max(len(r) for r in csv_rows)
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["page", "table"] + [f"col{i}" for i in range(1, width - 1)])
            for r in csv_rows:
                w.writerow(r + [""] * (width - len(r)))
    return {"pages": len(done), "rows": len(csv_rows),
            "html": out_dir / f"{name}.html", "csv": csv_path if csv_rows else None}

# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def read_log(log_path: Path) -> dict[str, list[str]]:
    latest: dict[str, list[str]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                latest[rec["page"]] = rec.get("flags", [])
            except (json.JSONDecodeError, KeyError):
                continue
    return latest


def ask_title(prev: str, fallback: str) -> str:
    print("\nTitle for the HTML pages (e.g. 'Register of copyright entries, 1870').")
    print("This labels the output only; LightOnOCR is not given instructions.")
    default = prev or fallback
    try:
        ans = input(f'Title [Enter = "{default}"]: ').strip()
    except (EOFError, KeyboardInterrupt):
        ans = ""
    return ans or default


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Transcribe tabular documents to HTML with LightOnOCR-3",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--input", required=True, help="PDF, image, or folder of either")
    ap.add_argument("--output", help="Output folder (default: <input>_html)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default: {DEFAULT_MODEL})")
    ap.add_argument("--title", help="Title for the HTML (skips the question)")
    ap.add_argument("--workers", type=int, default=2,
                    help="Pages in flight at once (default 2; needs OLLAMA_NUM_PARALLEL >= this)")
    ap.add_argument("--pages", help="PDF page range, e.g. 1-20 or 3,7,10-12")
    ap.add_argument("--limit", type=int, help="Stop after N pages")
    ap.add_argument("--dpi", type=int, default=300, help="PDF render DPI (default 300)")
    ap.add_argument("--max-dim", type=int, default=2048,
                    help="Longest image edge sent to the model (default 2048, LightOn's setting)")
    ap.add_argument("--max-tokens", type=int, default=8192, help="Output cap per page (default 8192)")
    ap.add_argument("--num-ctx", type=int, default=16384, help="Context window (default 16384)")
    ap.add_argument("--images", action="store_true",
                    help="Save page scans and show them beside the text in pages/*.html")
    ap.add_argument("--no-preprocess", action="store_true", help="Skip contrast normalisation")
    ap.add_argument("--redo-flagged", action="store_true",
                    help="Re-transcribe pages the log marks as looped/truncated/empty/failed")
    ap.add_argument("--html-only", action="store_true",
                    help="Don't run the model; just rebuild the HTML and CSV")
    ap.add_argument("--prompt", default="",
                    help="Text sent with each image (default: none, as LightOn recommends)")
    ap.add_argument("--ollama-api", default="http://localhost:11434")
    args = ap.parse_args()

    try:
        import markdown  # noqa: F401
    except ImportError:
        sys.exit("ERROR: needs the markdown package:  python -m pip install markdown")

    inp = Path(args.input)
    if not inp.exists():
        sys.exit(f"ERROR: '{inp}' not found.")
    try:
        pages = collect_pages(inp, args.dpi, args.pages)
    except ImportError:
        sys.exit("ERROR: PDF support needs pypdfium2:  python -m pip install pypdfium2")
    if not pages:
        sys.exit(f"ERROR: no images or PDFs found in '{inp}'.")

    name = inp.stem if inp.is_file() else inp.name
    out_dir = Path(args.output) if args.output else inp.parent / f"{name}_html"
    for sub in ("pages", "raw") + (("images",) if args.images else ()):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "transcription_log.jsonl"
    info_path = out_dir / "run_info.json"

    info = {}
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    flags_by_page = read_log(log_path)
    existing = {p.stem for p in pages if (out_dir / "pages" / f"{p.stem}.md").exists()}
    redo = {s for s, f in flags_by_page.items() if set(f) & BAD_FLAGS} if args.redo_flagged else set()
    todo = [] if args.html_only else [p for p in pages if p.stem not in existing or p.stem in redo]
    if args.limit:
        todo = todo[:args.limit]

    print(f"\nInput         : {inp}")
    print(f"Pages found   : {len(pages)}")
    print(f"Already done  : {len(existing)}")
    print(f"To transcribe : {len(todo)}")

    if args.title:
        title = args.title
    elif todo:
        title = ask_title(info.get("title", ""), name)
    else:
        title = info.get("title") or name
    info.update({"title": title, "model": args.model,
                 "updated": datetime.now().isoformat(timespec="seconds")})
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    if todo:
        ol = Ollama(args.ollama_api, args.num_ctx)
        try:
            ok = ol.has(args.model)
        except Exception as e:
            sys.exit(f"ERROR: can't reach Ollama at {args.ollama_api} ({e}). Is it running?")
        if not ok:
            sys.exit(f"ERROR: model '{args.model}' isn't in Ollama. Run: ollama pull {args.model}")

        print(f"\nModel         : {args.model}")
        print(f"Workers       : {args.workers}")
        print(f"Output        : {out_dir.resolve()}")
        print("\nLoading model ...", flush=True)
        ol.warm(args.model)
        print(f"Started       : {datetime.now():%Y-%m-%d %H:%M:%S}\n")

        def work(page: Page) -> dict:
            t0 = time.time()
            try:
                src = page.loader()
                img = src.convert("RGB") if args.no_preprocess else preprocess(src)
                if args.images:
                    resized(src.convert("RGB"), 1800).save(
                        out_dir / "images" / f"{page.stem}.jpg", quality=85)
            except Exception as e:
                return {"page": page, "raw": f"[ERROR loading page: {e}]",
                        "text": "", "flags": ["failed"], "seconds": time.time() - t0}
            raw, reason = ol.ocr(args.model, img, args.prompt, args.max_dim, args.max_tokens)
            if raw.startswith("[ERROR"):
                return {"page": page, "raw": raw, "text": "", "flags": ["failed"],
                        "seconds": time.time() - t0}
            text, flags = clean_output(raw, reason)
            return {"page": page, "raw": raw, "text": text, "flags": flags,
                    "seconds": time.time() - t0}

        done = n_bad = 0
        started = time.time()
        pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
        futures = [pool.submit(work, p) for p in todo]
        with open(log_path, "a", encoding="utf-8", newline="\n") as log_fh:
            try:
                for fut in as_completed(futures):
                    res = fut.result()
                    page: Page = res["page"]
                    (out_dir / "raw" / f"{page.stem}.txt").write_text(res["raw"], encoding="utf-8")
                    if "failed" not in res["flags"]:   # blank pages count as done
                        (out_dir / "pages" / f"{page.stem}.md").write_text(
                            res["text"] + "\n", encoding="utf-8")
                    flags_by_page[page.stem] = res["flags"]
                    done += 1
                    if set(res["flags"]) & BAD_FLAGS:
                        n_bad += 1
                    rate = done / max(time.time() - started, 0.1)
                    eta = datetime.now() + timedelta(seconds=(len(todo) - done) / rate)
                    print(f"[{done:5d}/{len(todo)}  ETA {eta:%H:%M}]  {page.label:<36} "
                          f"{res['seconds']:6.1f}s  [{','.join(res['flags']) or 'ok'}]", flush=True)
                    log_fh.write(json.dumps({
                        "ts": datetime.now().isoformat(timespec="seconds"),
                        "page": page.stem, "flags": res["flags"],
                        "seconds": round(res["seconds"], 1)}) + "\n")
                    log_fh.flush()
            except KeyboardInterrupt:
                print("\nInterrupted. Finishing pages in flight; re-run to continue.")
                pool.shutdown(wait=True, cancel_futures=True)
        pool.shutdown(wait=True)
        ol.unload(args.model)
        elapsed = time.time() - started
        print(f"\nTranscribed {done} pages in {elapsed / 60:.1f} min "
              f"({elapsed / max(done, 1):.1f}s/page effective); {n_bad} flagged.")

    print("\nBuilding HTML ...", flush=True)
    res = build_outputs(pages, out_dir, name, title, args.model, flags_by_page,
                        args.images or (out_dir / "images").exists())
    print(f"\n{'=' * 60}")
    print(f"Document : {res['html'].resolve()}")
    if res["csv"]:
        print(f"Tables   : {res['csv'].resolve()}  ({res['rows']} rows)")
    print(f"Pages    : {(out_dir / 'pages').resolve()}")
    bad = sorted(s for s, f in flags_by_page.items() if set(f) & BAD_FLAGS)
    if bad:
        print(f"Flagged  : {', '.join(bad[:10])}" + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""))
        print("           Re-run with --redo-flagged to retry them.")


if __name__ == "__main__":
    main()
