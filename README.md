# SamOCR

SamOCR reads text from scanned pages, phone photos of documents and PDFs, printed and handwritten. Getting the words right is only half of it. I wanted the lines to come back in the order a person would read them, with table rows, form answers and notes kept together.

## Why I made it

I needed OCR for scanned pages in a document project I am working on. The open tools I tried were good on clean print but weaker on handwriting and poor scans, and they often split up things that belong together, like the cells of a table row. So SamOCR has its own line finder and line reader, trained on public data and tested on real scans, photos, forms and handwritten notes. It's free under Apache 2.0.

## How it works

![How SamOCR reads a page](https://raw.githubusercontent.com/samsingh12/SamOCR/main/docs/architecture.svg?v=5)

A small convolutional network finds the text lines and a CTC transformer reads each one. If the reader is unsure about a line, it checks it again against letter counts and a word list.

## How it compares

290 pages of the DocLayNet test set (reports, manuals, articles, laws, patents), each read clean at 150 dpi, as a good scan at 200 dpi and as a poor scan at 120 dpi with blur, noise and a slight tilt. The score is word F1 against the words stored in each PDF. 100 is not reachable, some words in a PDF never show on the page. RapidOCR is PP-OCRv6 small on ONNX Runtime, Tesseract is 5.5.6.

| Word F1 | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR light | 94.8 | 94.9 | 88.4 |
| SamOCR standard | 94.9 | 95.0 | 89.1 |
| SamOCR large | **95.1** | **95.2** | **90.3** |
| RapidOCR | 92.8 | 93.2 | 83.1 |
| Tesseract | 91.8 | 91.8 | 74.8 |

Seconds a page on one core of a Ryzen 7 5800X3D, 47 or 48 of those pages at each level:

| Seconds per page | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR light | 1.4 | 1.4 | 1.9 |
| SamOCR standard | 1.6 | 1.6 | 2.1 |
| SamOCR large | 2.8 | 2.8 | 3.2 |
| RapidOCR | 4.5 | 4.7 | 3.2 |
| Tesseract | **0.5** | **0.6** | **0.4** |

Tesseract is much faster. All three SamOCR sizes are more accurate, most of all on poor scans.

`--cores N` reads N pages at the same time. 48 good scans on a Ryzen 7 5700X (8 cores), measured with 0.1.3, whose recognizer is now the large one:

| Seconds for 48 pages | One page at a time | 1 core | 2 cores | 4 cores | 8 cores |
|---|---|---|---|---|---|
| SamOCR | 72 | 151 | 93 | 59 | **44** |

### Tilted pages and photos

60 of the test pages turned 3 to 12 degrees, and the same pages as made-up phone photos. Since 0.1.3 the page is turned straight before reading. 0.1.2 read each line straight across the picture.

| Word F1 | Straight | 3° | 5° | 8° | 12° | -8° | Photo |
|---|---|---|---|---|---|---|---|
| SamOCR light | 94.8 | 94.5 | 94.6 | **94.6** | 94.7 | 94.6 | 94.5 |
| SamOCR standard | 94.8 | **94.6** | 94.7 | **94.6** | 94.7 | 94.7 | 94.6 |
| SamOCR large | **95.1** | **94.6** | **94.9** | **94.6** | **94.9** | **94.8** | **95.1** |
| SamOCR 0.1.2 | 94.9 | 82.4 | 75.2 | 68.3 | 60.5 | 63.8 | 65.3 |
| RapidOCR | 93.0 | 93.0 | 93.3 | 93.3 | 92.8 | 93.3 | 93.4 |
| Tesseract | 91.7 | 80.4 | 63.7 | 35.9 | 13.0 | 47.4 | 36.5 |

### Handwriting

The 172 phone photos of the GNHK test set: notes, letters, lists and forms from many countries. An entry counts as read right with at most 1 letter in 10 wrong. Neighbours kept means things that belong together, like the cells of a row or a label and its value, come out next to each other. Lines from these photos helped choose between recognizer versions, so the SamOCR numbers may be a bit generous.

| GNHK test photos | Handwritten entries read right | Printed entries read right | Neighbours kept |
|---|---|---|---|
| SamOCR light | 85.4% | 91.2% | 77.1% |
| SamOCR standard | 85.9% | 91.6% | 78.3% |
| SamOCR large | **86.4%** | 91.2% | **79.5%** |
| RapidOCR | 73.3% | **92.9%** | 66.8% |

## Three sizes

New in 0.1.4, the recognizer comes in three sizes. Pick one with `--quality light`, `standard` or `large`, or `OCR(quality="large")`:

| | light | standard (default) | large |
|---|---|---|---|
| Recognizer weights | 2.9 M | 3.8 M | 9.0 M |
| Model file | 5.8 MB | 7.6 MB | 18.1 MB |
| Seconds a page, good scan | **1.4** | 1.6 | 2.8 |
| Word F1, good scan | 94.9 | 95.0 | **95.2** |
| Word F1, poor scan | 88.4 | 89.1 | **90.3** |
| Tick boxes read right | 98.1% | **99.7%** | 95.7% |
| Units and formulas read exactly | 90.2% | **94.7%** | 88.9% |

Times and word F1 are from the test pages above, tick boxes from 100 made-up filled forms (372 boxes), units and formulas such as mL or CuSO4 from 225 of them on made-up pages that were not used in training. The forms also helped me choose the 0.1.5 recognizers that these were trained from, so their tick-box numbers may be a bit generous.

Large is the recognizer of 0.1.3, so choose it to keep the results of 0.1.3. It is still the best on poor scans and handwriting. Standard is the default: it takes 34 to 43% less time a page than large and is a little less accurate on poor scans, and since 0.1.5 it reads tick boxes, units and table cells better than large. Light takes another 10 to 13% less time and reads tick boxes nearly as well as standard. Light and large are downloaded the first time you use them.

## Install

```
pip install samocr
```

No GPU? Install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The model files (about 82 MB) download on first use into `~/.cache/samocr` and are checked against `src/samocr/models.json`. The light and large recognizers (6 and 18 MB more) and the three layout files for `--html` and `--to` (25 MB together) download the first time you ask for them. To use files you already have, set `SAMOCR_MODELS` to their folder.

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

- `OCR.read(image, dpi=None)` takes a NumPy array or a PIL image. Without `dpi` the scale is guessed from the page.
- Boxes are `(x0, y0, x1, y1)` in pixels of the input. `line.polygon` has the corners of a tilted line, and `line.words` has each word with its own box and confidence.
- Lines come back in reading order. The cells of a table row share a `row` number, and on a form an answer written under its label comes right after it.
- `--turned sideways` or `OCR(turned="sideways")` also reads text turned on its side, and `--turned drawing` text at any angle (see Engineering drawings). Both are off by default because the page is read several times.
- Tick boxes come out as ☑ or ☐ (`--no-boxes` or `OCR(tick_boxes=False)` to turn off).
- `--quality light`, `standard` or `large`, or `OCR(quality="large")`, picks the recognizer size (see Three sizes). Standard is the default.
- Very unsure lines, mostly marks and picture texture, are left out (`--keep-unsure` or `OCR(keep_unsure=True)` keeps them). Page numbers at the top and bottom edge get a second look by another recognizer (`--no-edge-check` or `OCR(edge_check=False)` turns it off).
- `samocr *.png --cores 8` or `ocr.read_files(paths, cores=8)` reads 8 pages at once, with about 0.9 GB of memory each. On Windows and macOS call it under `if __name__ == "__main__":` in a script.

## Scan to HTML and other files

`--html` writes each scan as a web page that keeps its headings, paragraphs, lists, tables and pictures. `--to` writes other kinds of files from the same reading:

```
samocr scan.pdf --html
samocr scan.pdf --to pdf,docx,xlsx
```

```python
from samocr import OCR
from samocr.formats import convert

files = convert(OCR(), "scan.pdf", to=["html", "docx"])
open("scan.docx", "wb").write(files["docx"])
```

`html`, `md` and `txt` come back as text, `pdf`, `docx` and `xlsx` as bytes.

| `--to` | what you get |
|---|---|
| `html` | a web page (the same as `--html`): headings with their levels, paragraphs, lists, tables with merged cells, pictures with captions, running heads and page numbers marked as such |
| `pdf` | a searchable PDF: each page's picture with its words laid invisibly over it, so you can search, select and copy, and bookmarks for the title and headings |
| `docx` | a Word file with Title and Heading styles (the navigation pane and tables of contents work), lists, tables with merged cells and a repeated header row, pictures with their captions |
| `xlsx` | an Excel workbook with a sheet for each table, where numbers and amounts like $3.50 or 12.5% are numbers and codes like 007 stay text, and a sheet with all the text |
| `md`, `txt` | Markdown, or plain text with a form feed between pages |

How the layout is found:

- A page finder (`roles.pt`, two networks) looks at the grey page and the word boxes and marks headings, text, lists, tables, pictures, captions, footnotes, and page headers and footers. A leaning page is straightened first.
- The reading order comes from the white space: the page is split at its longest white gap between two pieces of text, and each part is split again the same way. Tables and boxed text stay whole.
- Line networks (`lines.pt`) look at each line with its neighbours and decide what is a heading and where a paragraph ends.
- Table networks (`tables.pt`) decide which words share a cell, a row and a column and which cells span several. Drawn lines, pale lines and shaded cells help them, but a table does not need any.
- Contents pages come out as lists, captions beside a picture stay with it, and footnotes come after the last column. A bullet the reader left out is looked for in the picture.
- A table, paragraph or list item that runs over the end of a page comes out in one piece. Only the searchable PDF and the plain text keep the pages as they are.

How it compares, on 84 Word, web and e-book files printed to PDF and made to look scanned, none of them used while building it. The key is each file's own structure, scored with the measures of [OpenDataLoader Bench](https://github.com/opendataloader-project/opendataloader-bench): reading order, tables (TEDS, on the 36 files that have one) and headings (on the 62 that have them).

| | overall | reading order | tables | headings |
|---|---|---|---|---|
| SamOCR 0.1.7 | **0.851** | **0.959** | **0.649** | **0.793** |
| SamOCR 0.1.6 | 0.798 | 0.947 | 0.488 | 0.735 |
| Docling 2.150.1 | 0.782 | 0.923 | 0.470 | 0.738 |

Tables alone, 566 of them on 460 more pages made to look scanned: annual reports and medical articles from [FinTabNet](https://developer.ibm.com/exchanges/data/all/fintabnet/) and [PubTables-1M](https://github.com/microsoft/table-transformer), whose cells are known. No page comes from a document used in training. The table networks learned from other pages of the same two collections, so this is their home ground. 1.0 means every cell, span and word is right (TEDS), and a table that was not found counts as 0.

| | annual reports | medical articles |
|---|---|---|
| SamOCR 0.1.7 | **0.914** | **0.888** |
| SamOCR 0.1.6 | 0.533 | 0.554 |
| Docling 2.150.1 | 0.833 | 0.788 |

On the 200 OpenDataLoader Bench pages I built it on, also made to look scanned, it gets 0.934 overall against 0.888 for Docling (0.1.6: 0.872). Weak spots: tables inside tables, forms with boxes side by side, words inside charts and screenshots that come out as text, and bold lines that look like headings but were not meant as one.

Finding the layout adds about half of the reading time: 0.8 s a page on one core of a Ryzen 7 5700X.

The `examples` folder has three scans and the web pages made from them, and the order form in every format (`order_form.pdf`, `.docx`, `.xlsx`, `.md` and `.txt`).

## Engineering drawings

`--turned drawing` reads dimensions and notes at any angle and keeps signs like Ø, ±, ° and R. On the seven sample drawings of [eDOCr2](https://github.com/javvi51/edocr2), which were not used in training, a dimension counts when every number and sign in it is right:

| | dimensions right, of 80 |
|---|---|
| SamOCR 0.1.7, `--turned drawing` | **59** |
| SamOCR 0.1.7 | 38 |
| SamOCR 0.1.6 | 29 |

It reads the page several times, so a sheet takes about six times as long: 7 seconds instead of 1 on one core. Tolerance frames and very small or crossed-out dimensions are still often missed.

## Models

| file | what it is | size |
|---|---|---|
| `detector.pt` | line detector, 0.6 M parameters | 1.3 MB |
| `recognizer.pt` | line recognizer, standard size, 3.8 M parameters | 7.6 MB |
| `recognizer_light.pt` | light recognizer, 2.9 M parameters, only downloaded when used | 5.8 MB |
| `recognizer_large.pt` | large recognizer (the one in 0.1.3), 9.0 M parameters, only downloaded when used | 18.1 MB |
| `edges.pt` | second recognizer for page numbers at the edges, 9.0 M parameters | 18.1 MB |
| `roles.pt` | page finder for `--html` and `--to`, two networks of 2.0 M and 3.2 M parameters, only downloaded when used | 10.3 MB |
| `tables.pt` | table networks for `--html` and `--to`, six of 0.5 to 1.4 M parameters, only downloaded when used | 10.2 MB |
| `lines.pt` | line networks for `--html` and `--to`, two of 0.7 M and 1.7 M parameters, only downloaded when used | 4.7 MB |
| `char_counts.npz` | character n-gram counts | 52.7 MB |
| `words.npz` | word list with frequencies | 1.7 MB |

Without `char_counts.npz` or `words.npz` you get the plain network output.

## Training data

- Line detector: page images from DocLayNet (CDLA-Permissive-1.0).
- Page finder: DocLayNet's labelled pages (CDLA-Permissive-1.0).
- Line recognizer: text lines from DocLayNet and FinTabNet (CDLA-Permissive-1.0), Wikipedia text (CC BY-SA 4.0) and public-domain books printed in open fonts, NIST Special Database 19, GNHK (GoodNotes, CC BY 4.0), and other public documents and handwriting collections.
- Character counts and word list: counted from Wikipedia (CC BY-SA 4.0). Only the counts are stored, no text.

## Tried and dropped

- Two table networks instead of six, to save 6 MB and time: medical tables 0.872 against 0.878, annual reports 0.900 against 0.905. The six stayed.
- A stricter rule for headings that end in a colon, because form labels like "Date:" were taken for headings: 19 fewer of those, but 6 real headings lost too. Not kept.
- Made-up Word and form pages as extra training for the line networks: no better. The page finder did get better with them, so they stayed there.
- An even bigger recognizer, 27 M weights instead of large's 9 M. Better on handwriting in made-up forms (94.4% of 891 entries read right against 88.9%), but no better on new people's handwriting (GNHK test lines: 14.9% of letters wrong against 13.7%) and about twice as slow. I kept the smaller one.
- The 27 M recognizer only as a second look at unsure lines: a little better on poor scans (word F1 89.9 against 89.5), a little worse on clean pages, no better on new handwriting, and 10 to 40% slower. Not kept.
- Reading each line in 8 pixel steps instead of 4, to make the recognizer faster: 40 to 55% more letters wrong. Stopped.
- A light recognizer for 0.1.3: 1.9 times faster, but 1.3 to 2.3 points lower word F1 when the bar was at most 1. It waited for the better one that is the standard size in 0.1.4.
- Averaging the weights of several fine-tuned recognizers: one or two more page numbers in boxes (100 and 102 of 126 against 99 and 100), but 0.4 to 0.6 points lower on validation pages. Not kept.
- Speed tricks that did not pay: 8-bit weights (4% faster), traced networks (1 to 2% on the recognizer, 9% on the line detector but then it only takes one picture size), and skipping the word check when every letter is sure (no faster, 3.73 against 3.71 seconds a page).
- Marking crossed-out words: a small network found 87% of strokes drawn through printed lines, but in real handwriting (GNHK test photos) only 12 of 131 crossed-out words, and it marked 23 of every 1,000 plain words. Off for now.
- A second test for tick boxes with thick borders: it found 30 more boxes but read most of them as ticked. Not taken.
- A smaller second reader for page numbers at the edges (7.4 MB against 18.1 MB): it left out more invented lines (101 against 75) but also more real ones (11 against 3, six of them page numbers). The bigger one stayed.
- Plain paper added around each line, so that a minus sign or a first letter at the very edge of a table cell is not lost: worse with every size (with a standard-size recognizer, 98.4% of 3,636 made-up cells read right fell to 95.5%). The 0.1.5 recognizers were trained on made-up table cells instead.
- The lighter line detector in 0.1.3 (0.6 M weights, down from 1.4 M) missed page numbers printed in grey or dark boxes: 160 of 252 on made-up pages. The 0.1.4 detector was trained also on page numbers in shapes and reads 199.

## Custom models

If you want me to train or fine-tune a model that works great on your own data or templates, please reach out to me at samsingh at gmail dot com.

## Development

```
git clone https://github.com/samsingh12/SamOCR
cd SamOCR
pip install -e ".[test]"
pytest -q
```

`UPDATING.md` has how changes and new model files are published.

## License

Apache License 2.0, see `LICENSE` and `NOTICE`.
