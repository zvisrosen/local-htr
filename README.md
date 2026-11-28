# Local HTR

Transcribe handwritten and printed historical documents on your own computer, using free vision models run through [Ollama](https://ollama.com). Nothing is uploaded anywhere, and there's no per-page cost.

It was built for archival work: microfilm scans of 19th-century court records, registers and lists. It handles PDFs and image files, a single page or whole folders of them.

![The HTR Launcher window](docs/launcher.png)

## What it does

- **Transcribe to text.** PDFs and images become plain text: one `.txt` per page, plus a combined file for each PDF with page markers. It can also work through a whole folder tree and write one `.txt` per PDF in matching subfolders.
- **Tables to HTML.** Lists, registers and ledgers become formatted HTML pages with real tables, plus a CSV of every table row for opening in Excel. Optionally, each page's scan is shown beside its transcription for checking.
- **Benchmark.** Compare models on a handful of your own pages before committing to a long run.

You can use all of it from a small Windows launcher window, or from the command line.

## How good is it?

Good enough to search and to work from as a first draft, not good enough to trust unchecked. In testing on 19th-century handwritten US Supreme Court minute books (National Archives microfilm), the default model typically got the structure of a page right and most of the words, but slipped on names, dates and numbers. Character error rates were around 0.2 to 0.35 on most pages and worse on the densest ones. Results depend heavily on the handwriting and the scan, so try the benchmark on a few of your own pages first.

Always check names, dates and figures against the original.

## What you need

- **Windows 10 or 11.** The scripts also run on Mac and Linux; see [below](#mac-and-linux).
- **Python 3.10 or newer**, from [python.org](https://www.python.org/downloads/). Tick "Add python.exe to PATH" when installing.
- **Ollama**, from [ollama.com/download](https://ollama.com/download).
- **A graphics card helps a lot.** It was developed on an NVIDIA card with 16 GB of memory. The default models are small and should run on much less, but without a supported graphics card transcription will be slow.

## Setup on Windows

1. Install Python and Ollama.
2. Download this repository (green **Code** button, then **Download ZIP**) and unzip it somewhere permanent.
3. Double-click **`setup_htr.bat`**. It:
   - installs the Python packages in `requirements.txt`;
   - asks where Ollama should store models (useful if your C: drive is short on space);
   - lets Ollama work on several pages at once, then restarts Ollama;
   - downloads the main model and creates `glm-ocr-htr`, a version tuned not to add commentary;
   - offers two optional models: LightOnOCR-3 for tables, and FireRed-OCR as a second opinion on difficult pages.
4. Double-click **`htr_launcher.pyw`**.

Setup is safe to run again. It skips anything already done.

## Using the launcher

1. Pick a task: **Transcribe to text** or **Tables to HTML**.
2. Choose a PDF, image or folder as the input.
3. Leave the output folder blank to create one next to the input, or choose your own.
4. For text, describe the document (for example, *Handwritten court minutes, 1840s*). The model uses this as context. For tables, give a title for the HTML pages.
5. Click **Run**. Progress appears in the window. **Stop** ends the job, and running it again picks up where it stopped.
6. **Open output folder** shows the results.

The **Command** box shows the equivalent command line, so you can copy it into a script or run it yourself.

## Command line

Run these from a command prompt in this folder.

```
python htr_transcribe.py --input scans                      # folder of images and/or PDFs
python htr_transcribe.py --input book.pdf --pages 1-20      # part of a PDF
python htr_transcribe.py --input D:\Archive --recursive     # every PDF in every subfolder
python htr_transcribe.py --input scans --fallback firered-ocr-q8
python htr_transcribe.py --input scans --redo-flagged        # retry pages that came back bad

python htr_tables.py --input register.pdf --images          # tables to HTML, scans alongside
python htr_tables.py --input register.pdf --html-only       # rebuild the HTML without re-running OCR

python htr_benchmark.py --samples samples --truth truth --models glm-ocr-htr firered-ocr-q8
```

Every script lists all its options with `--help`.

### Options worth knowing

| Option | What it does |
|---|---|
| `--limit 5` | Stop after five pages. Try this first on anything new. |
| `--workers 3` | Pages in progress at once. Faster on a good graphics card. |
| `--model NAME` | Use a different Ollama model. |
| `--fallback NAME` | Retry pages the main model fumbles (loops, blank output) with a second model. |
| `--redo-flagged` | Re-run only the pages a previous run flagged as bad. |
| `--description "..."` | Context for the model, so the script doesn't ask. (`--title` for tables.) |

## Output

**Transcribe to text** (default folder: `<input>_transcripts`)

```
page01.txt, page02.txt ...    one file per page
book_full.txt                 every page of book.pdf, with ===== Page N ===== markers
transcription_log.jsonl       timing and any problems, page by page
```

With `--recursive`, the output mirrors the input's subfolders and holds one `.txt` per PDF: `D:\Archive\1870\vol2.pdf` becomes `D:\Archive_transcripts\1870\vol2.txt`. Page-by-page working files go in `_work\` so an interrupted run can resume. Delete that folder once you're happy with the results.

**Tables to HTML** (default folder: `<input>_html`)

```
register.html            the whole document: contents, then every page
register_tables.csv      every table row, with page and table number
pages\                   one HTML page per scan page, with Previous/Next links
raw\                     the model's untouched output, for checking
```

Pages where something went wrong (repetition cut off, output truncated, nothing found) are marked in red in the HTML.

## Models

| Model | Used for | Notes |
|---|---|---|
| `glm-ocr-htr` | Transcribe to text (default) | GLM-OCR with settings that stop it adding commentary. The best balance of accuracy and speed in testing. |
| `richardyoung/lightonocr-3-4b` | Tables to HTML (default) | LightOnOCR-3. Can read tables, text, and handwriting. It works from the image alone, so it ignores the description. |
| `firered-ocr-q8` | Optional fallback | FireRed-OCR. Sometimes better on clean pages, but more prone to inventing text on hard ones. |

Lower parameter versions of LightOnOCR should also work.

You can use any vision model Ollama can run by typing its name in the launcher or passing `--model`. The settings for the two custom models are in `models/`.

The models are downloaded by Ollama from their publishers and come under their own licenses, which are separate from this project's. Check them before any commercial use.

## Tips

- **Start small.** Run five pages, read them, then do the rest.
- **The description matters** for the text task. Era, type of document and language all help: *Parish baptism register, 1790s, English secretary hand*.
- **Interrupting is safe.** Finished pages are kept, and the next run carries on.
- **Ollama's model folder.** If you didn't move it during setup and run short of space, set the `OLLAMA_MODELS` environment variable to another drive, move the existing folder there, and restart Ollama.

## Mac and Linux

The Python scripts work as they are. Set up by hand:

```
python3 -m pip install -r requirements.txt
ollama pull glm-ocr
ollama create glm-ocr-htr -f models/glm-ocr-htr.Modelfile

ollama pull richardyoung/lightonocr-3-4b                    # optional, for tables
ollama pull hf.co/prithivMLmods/FireRed-OCR-GGUF:Q8_0       # optional fallback
ollama create firered-ocr-q8 -f models/firered-ocr-q8.Modelfile
```

The launcher needs Tkinter. It comes with the python.org installers; on Linux you may need your distribution's `python3-tk` package. Start it with `python3 htr_launcher.pyw`.

## License

MIT. See [LICENSE](LICENSE). By Zvi Rosen.  Code written by Claude by Anthropic.
