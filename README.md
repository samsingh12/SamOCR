# SamOCR

Text recognition for scanned pages, photos of documents and PDFs. A small convolutional network finds the text lines, and a CTC transformer reads each line. An optional character n-gram model and word list correct lines the network is unsure of. Printed and handwritten text are both supported.

## How it works

![How SamOCR reads a page](https://raw.githubusercontent.com/samsingh12/SamOCR/main/docs/architecture.svg?v=3)

The line detector finds every text line on the page, and the recognizer reads each one. Lines the recognizer is unsure of are checked again against letter-sequence counts and a word list.

## Install

```
pip install samocr
```

On a machine without a GPU, install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The model files (about 75 MB) are downloaded on first use into `~/.cache/samocr` and checked against `src/samocr/models.json`. To use files you already have, set `SAMOCR_MODELS` to their folder.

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

`OCR.read(image, dpi)` takes a grayscale or colour image as a NumPy array or PIL image. Boxes are in pixels of the input image, `(x0, y0, x1, y1)`.

Lines come back in reading order. Pieces of text at the same height, such as the cells of a table row, share a `row` number and are read left to right, even when they sit a few pixels higher or lower or the line slopes. Where long lines stand in columns, each column is read before the next. The plain text output prints one row per line.

## Models

| file | what it is | size |
|---|---|---|
| `detector.pt` | line detector, 1.4 M parameters | 2.8 MB |
| `recognizer.pt` | line recognizer, 9.0 M parameters | 18.1 MB |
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
