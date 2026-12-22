# SamOCR

Text recognition for scanned pages, photos of documents and PDFs. A small convolutional network finds the text lines, and a CTC transformer reads each line. An optional character n-gram model and word list correct lines the network is unsure of. Printed and handwritten text are both supported.

## How it works

![How SamOCR reads a page](https://raw.githubusercontent.com/samsingh12/SamOCR/main/docs/architecture.svg?v=4)

The line detector finds every text line on the page, and the recognizer reads each one. Lines the recognizer is unsure of are checked again against letter-sequence counts and a word list.

## Accuracy and speed

Compared with RapidOCR (PP-OCRv6 small, ONNX Runtime) and Tesseract 5.5.6 (page mode 3, English) on 290 pages of the DocLayNet test set (reports, manuals, articles, laws, patents and tenders). Each page is read three ways: clean at 150 dpi, a good scan at 200 dpi, and a poor scan at 120 dpi with blur, noise, JPEG loss and a slight tilt. Accuracy is word F1 against the words stored in each PDF; formulas and words the PDF holds but does not show count against every tool, so no tool can reach 100.

| Word F1 | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR | **94.8** | **95.0** | 89.5 |
| SamOCR, `quality="high"` | 94.7 | 94.8 | **89.8** |
| RapidOCR | 92.8 | 93.2 | 83.1 |
| Tesseract | 91.8 | 91.8 | 74.8 |

Speed: mean seconds per page on one core of a Ryzen 7 5800X3D with one thread, the tools taking turns on 48 of those pages.

| Seconds per page | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR | 2.7 | 2.7 | 3.1 |
| SamOCR, `quality="high"` | 5.0 | 5.1 | 5.4 |
| RapidOCR | 4.5 | 4.7 | 3.2 |
| Tesseract | **0.5** | **0.6** | **0.4** |

Many pages at once (`--cores`, see Use): seconds for 48 good scans on a Ryzen 7 5700X (8 cores, 16 threads). One page at a time, PyTorch spreads each page over all 16 threads; with `--cores N`, N pages are read at the same time.

| Seconds for 48 pages | One page at a time | 1 core | 2 cores | 4 cores | 8 cores |
|---|---|---|---|---|---|
| SamOCR | 72 | 151 | 93 | 59 | **44** |
| SamOCR, `quality="high"` | 111 | 264 | 144 | 88 | 71 |

### Tilted pages and photos

60 of the test pages, clean and turned by 3 to 12 degrees, and as made-up phone photos (turned 5 to 12 degrees, with slight perspective, uneven light, a desk around the page, blur, noise and JPEG loss). SamOCR 0.1.2 read each line straight across the picture; 0.1.3 turns the page straight first.

| Word F1 | Straight | 3° | 5° | 8° | 12° | -8° | Photo |
|---|---|---|---|---|---|---|---|
| SamOCR 0.1.3 | **94.9** | **94.8** | **94.3** | **94.5** | **94.7** | **94.3** | **95.0** |
| SamOCR 0.1.2 | **94.9** | 82.4 | 75.2 | 68.3 | 60.5 | 63.8 | 65.3 |
| RapidOCR | 93.0 | 93.0 | 93.3 | 93.3 | 92.8 | 93.3 | 93.4 |
| Tesseract | 91.7 | 80.4 | 63.7 | 35.9 | 13.0 | 47.4 | 36.5 |

### Handwriting

The 172 phone photos of the GNHK test set: handwritten notes, letters, lists and forms from many countries. An entry (a line, or a word or number standing alone) is read right with at most 1 letter in 10 wrong. Neighbours kept are the pairs that must follow each other (a line and the next line of its sentence, the cells of a row, a label and its value) that come out readable and next to each other. Lines cut from these photos were among the line sets used to choose between versions of the recognizer, so the SamOCR rows may be a little kind. RapidOCR is ahead on these photos, and most of SamOCR's loss is in finding the lines: given the handwritten lines as the test set marks them, it gets 13.7% of their letters wrong, against 27% when it finds the lines itself (RapidOCR 17%).

| GNHK test photos | Handwritten entries read right | Printed entries read right | Neighbours kept |
|---|---|---|---|
| SamOCR | 68.8% | 84.1% | 49.9% |
| SamOCR, `quality="high"` | 68.4% | 84.3% | 48.9% |
| RapidOCR | **73.3%** | **92.9%** | **60.0%** |

## Install

```
pip install samocr
```

On a machine without a GPU, install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The model files (about 75 MB) are downloaded on first use into `~/.cache/samocr` and checked against `src/samocr/models.json`. The larger recognizer for `quality="high"` (54 MB) is downloaded the first time it is asked for. To use files you already have, set `SAMOCR_MODELS` to their folder.

## Use

```
samocr page.png
samocr scan.pdf --pages 1-3 --json
```

```python
from samocr import OCR

ocr = OCR()
for line in ocr.read_file("page.png")[0]:
    print(line.text, line.box, line.confidence)
```

`OCR.read(image, dpi=None)` takes a grayscale or colour image as a NumPy array or PIL image. Without `dpi` the scale is guessed from the page size and checked against the height of the text. Photos are turned upright by their EXIF orientation, and a tilted page is turned straight before its lines are read. Boxes are in pixels of the input image, `(x0, y0, x1, y1)`; `polygon` gives the four corners of a line that is tilted or slanted.

Tick boxes are found in the picture and written into the text as ☑ (ticked) or ☐ (empty). Turn this off with `OCR(tick_boxes=False)` or `--no-boxes`.

Each line also lists its words: `line.words`, each with its `text`, `box`, `polygon` and a `confidence` from 0 to 1, for example for an invisible text layer. A word's box reaches from its first to its last ink. On 180 DocLayNet validation pages, 96% of the words read right on clean pages and good scans have a box that overlaps the PDF's own word box by half or more (IoU 0.5), and 90% on poor scans.

Lines come back in reading order. Pieces of text at the same height, such as the cells of a table row, share a `row` number and are read left to right, even when they sit a few pixels higher or lower or the line slopes. A note written at a slant is read in the row it begins beside. On a form, an answer written under its label is read right after that label. Where long lines stand in columns, each column is read before the next. The plain text output prints one row per line.

`OCR(quality="high")` or `--quality high` reads each line with a larger recognizer (27.1 M parameters instead of 9.0 M) and takes about twice as long. It is a little better on poor scans, level on clean pages and good scans, and no better on new handwriting (the GNHK photos above).

To read many pages at once, give the number of cores: `samocr *.png --cores 8`, or `ocr.read_files(paths, cores=8)`. That many pages are read at the same time, each in its own process with its own copy of the models (about 0.9 GB of memory each, 1.1 GB with `quality="high"`). Without `--cores`, one page is read at a time and PyTorch spreads it over all cores. Times are in the tables above. In a script on Windows or macOS, call `read_files` with `cores` under `if __name__ == "__main__":`.

## Models

| file | what it is | size |
|---|---|---|
| `detector.pt` | line detector, 0.6 M parameters | 1.3 MB |
| `recognizer.pt` | line recognizer, 9.0 M parameters | 18.1 MB |
| `recognizer_high.pt` | larger line recognizer for `quality="high"`, 27.1 M parameters (downloaded when first used) | 54.2 MB |
| `char_counts.npz` | character n-gram counts | 52.7 MB |
| `words.npz` | word list with frequencies | 1.7 MB |

The recognizer and word list are optional at run time: without `char_counts.npz` or `words.npz` the plain network output is returned.

## Training data

- Line detector: page images from DocLayNet (CDLA-Permissive-1.0).
- Line recognizer: text lines from DocLayNet and FinTabNet (CDLA-Permissive-1.0), Wikipedia text (CC BY-SA 4.0) and public-domain books printed in open fonts, NIST Special Database 19, GNHK (GoodNotes, CC BY 4.0), and other public documents and handwriting collections.
- Character counts and word list: counted from Wikipedia (CC BY-SA 4.0). Only the counts are stored, no text.

## Development

```
git clone https://github.com/samsingh12/SamOCR
cd SamOCR
pip install -e ".[test]"
pytest -q
```

See `UPDATING.md` for how changes and new model files are published.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
