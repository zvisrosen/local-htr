#!/usr/bin/env python3
r"""
HTR Benchmark -- compare Ollama models on your own pages
=========================================================
Runs each model over a small set of sample pages, scores the output against
your own hand-made transcriptions, and writes a side-by-side report. Use it
to pick the best model for a particular kind of document before committing
to a long run.

Setup:
  1. Put 5-20 representative page images in a folder (e.g. samples\).
     Pick a mix: clean pages, faded ones, dense ones.
  2. Optionally, type up a correct transcription of each page as a .txt file
     with the same name in another folder (e.g. truth\page01.txt for
     samples\page01.jpg). Without these you still get timings and the
     side-by-side outputs, just no accuracy score.

Usage:
  python htr_benchmark.py --samples samples --truth truth
  python htr_benchmark.py --samples samples --truth truth --models glm-ocr-htr firered-ocr-q8
  python htr_benchmark.py --samples samples --description "Parish registers, 1790s"

Output (default: benchmark_results\):
  report.md               summary table and per-page scores
  results.jsonl           one record per model and page
  side_by_side\<page>\    each model's transcription of that page, for reading

Scoring is character error rate (CER): the share of characters that would
have to be changed to turn the model's output into your transcription.
0.05 is excellent, 0.15 needs light correction, above 0.30 is rough. Runs of
spaces and line breaks are treated as a single space before scoring, so a
model isn't penalised for wrapping lines differently from you.

Models are sent the same requests htr_transcribe.py sends (same prompt and
per-model settings), so the scores reflect what you'd get in a real run.
This script must sit in the same folder as htr_transcribe.py.

Part of Local HTR. MIT License, see LICENSE.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import htr_transcribe as ht   # also sets up UTF-8 console output on Windows
except ImportError:
    sys.exit("ERROR: htr_benchmark.py needs htr_transcribe.py in the same folder.")

DEFAULT_MODELS = ["glm-ocr-htr"]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def cer(hyp: str, ref: str) -> float:
    """Character error rate: edit distance / reference length."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(ref) + 1))
    for i, hc in enumerate(hyp, 1):
        cur = [i]
        for j, rc in enumerate(ref, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (hc != rc)))
        prev = cur
    return prev[-1] / len(ref)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare Ollama OCR models on your own sample pages",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--samples", required=True, help="Folder of sample page images")
    ap.add_argument("--truth", help="Folder of correct .txt transcriptions (same names)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help=f"Ollama models to compare (default: {' '.join(DEFAULT_MODELS)})")
    ap.add_argument("--description", default="",
                    help="Document description, given to models that accept one")
    ap.add_argument("--output", default="benchmark_results", help="Report folder")
    ap.add_argument("--max-tokens", type=int, default=2000, help="Output cap per page")
    ap.add_argument("--no-preprocess", action="store_true", help="Skip contrast normalisation")
    ap.add_argument("--ollama-api", default="http://localhost:11434")
    args = ap.parse_args()

    samples = Path(args.samples)
    if not samples.is_dir():
        sys.exit(f"ERROR: '{samples}' isn't a folder.")
    images = sorted(p for p in samples.iterdir() if p.suffix.lower() in ht.IMAGE_EXTS)
    if not images:
        sys.exit(f"ERROR: no images in '{samples}'.")
    truth_dir = Path(args.truth) if args.truth else None
    if truth_dir and not truth_dir.is_dir():
        sys.exit(f"ERROR: '{truth_dir}' isn't a folder.")
    truths: dict[str, str] = {}
    if truth_dir:
        for img in images:
            f = truth_dir / f"{img.stem}.txt"
            if f.exists():
                truths[img.stem] = f.read_text(encoding="utf-8")
        print(f"Reference transcriptions found for {len(truths)} of {len(images)} pages.")

    ol = ht.Ollama(args.ollama_api)
    models = []
    for m in args.models:
        try:
            ok = ol.has(m)
        except Exception as e:
            sys.exit(f"ERROR: can't reach Ollama at {args.ollama_api} ({e}). Is it running?")
        if ok:
            models.append(m)
        else:
            print(f"SKIPPING {m}: not installed in Ollama (ollama pull {m})")
    if not models:
        sys.exit("ERROR: none of the requested models are installed.")

    out = Path(args.output)
    side = out / "side_by_side"
    side.mkdir(parents=True, exist_ok=True)
    base_prompt = ht.build_prompt(args.description)
    pages = []
    for p in images:
        img = Image.open(p)
        pages.append((p, img.convert("RGB") if args.no_preprocess else ht.preprocess(img)))

    records = []
    with open(out / "results.jsonl", "a", encoding="utf-8", newline="\n") as log:
        for m in models:
            label = re.sub(r"[^A-Za-z0-9._-]", "_", m)
            print(f"\n=== {m} ===\nLoading ...", flush=True)
            ol.warm(m)
            prompt = ht.prompt_for(m, base_prompt)
            for p, img in pages:
                t0 = time.time()
                raw = ol.transcribe(m, img, prompt, args.max_tokens)
                secs = time.time() - t0
                text, flags = (raw, ["failed"]) if raw.startswith("[ERROR") else ht.clean_output(raw)
                score: Optional[float] = None
                if p.stem in truths and "failed" not in flags:
                    score = round(cer(normalise(text), normalise(truths[p.stem])), 4)
                (side / p.stem).mkdir(exist_ok=True)
                (side / p.stem / f"{label}.txt").write_text(text + "\n", encoding="utf-8")
                rec = {"ts": datetime.now().isoformat(timespec="seconds"), "model": m,
                       "page": p.name, "seconds": round(secs, 1), "cer": score,
                       "words": len(text.split()), "flags": flags}
                records.append(rec)
                log.write(json.dumps(rec) + "\n")
                shown = f"CER {score:.3f}" if score is not None else ""
                print(f"  {p.name:<32} {secs:5.1f}s  {shown:<10} [{','.join(flags) or 'ok'}]",
                      flush=True)
            ol.unload(m)
    for p, _ in pages:            # your transcription next to the models', for reading
        if p.stem in truths:
            (side / p.stem).mkdir(exist_ok=True)
            (side / p.stem / "_reference.txt").write_text(truths[p.stem], encoding="utf-8")

    # ── report ──
    summary = []
    for m in models:
        rs = [r for r in records if r["model"] == m]
        scored = [r["cer"] for r in rs if r["cer"] is not None]
        bad = sum(1 for r in rs if set(r["flags"]) & ht.BAD_FLAGS)
        summary.append([m, f"{sum(scored) / len(scored):.3f}" if scored else "n/a",
                        f"{max(scored):.3f}" if scored else "n/a",
                        f"{sum(r['seconds'] for r in rs) / len(rs):.1f}", str(bad)])
    summary.sort(key=lambda r: float(r[1]) if r[1] != "n/a" else 9)

    per_page = []
    for p, _ in pages:
        row = [p.name]
        for m in models:
            r = next(x for x in records if x["model"] == m and x["page"] == p.name)
            cell = f"{r['cer']:.3f}" if r["cer"] is not None else f"{r['words']} words"
            if set(r["flags"]) & ht.BAD_FLAGS:
                cell += " (" + ",".join(sorted(set(r["flags"]) & ht.BAD_FLAGS)) + ")"
            row.append(cell)
        per_page.append(row)

    report = [f"# HTR benchmark, {datetime.now():%Y-%m-%d %H:%M}", "",
              f"{len(pages)} pages, {len(models)} models"
              + (f", scored against {len(truths)} reference transcriptions" if truths else
                 " (no reference transcriptions, so no accuracy scores)"), "",
              "## Summary", "", "Lower CER is better. Sorted best first.", "",
              md_table(["Model", "Average CER", "Worst page", "Seconds/page", "Flagged pages"],
                       summary), "",
              "## Per page", "", md_table(["Page"] + models, per_page), "",
              "Read the transcriptions side by side in `side_by_side/`. "
              "Scores are a guide: a model can score worse yet read better, "
              "for example if it keeps line breaks you didn't.", ""]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\n{'=' * 60}")
    for row in summary:
        print(f"  {row[0]:<36} avg CER {row[1]:<7} {row[3]}s/page  flagged {row[4]}")
    print(f"\nReport: {(out / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
