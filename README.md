# SamOCR

SamOCR reads printed and handwritten text from scanned pages, phone photos of documents and PDFs, in English and 24 other European languages. Getting the words right is only half of it. I wanted the lines to come back in the order a person would read them, with table rows, form answers and notes kept together.

## Why I made it

I needed OCR for scanned pages in a document project I am working on. The open tools I tried were good on clean print but weaker on handwriting and poor scans, and they often split up things that belong together, like the cells of a table row. So SamOCR has its own line finder and line reader, trained on public data and tested on real scans, photos, forms and handwritten notes. It's free under Apache 2.0.

## How it works

![How SamOCR reads a page](https://raw.githubusercontent.com/samsingh12/SamOCR/main/docs/architecture.svg?v=6)

A small convolutional network finds the text lines and a CTC transformer reads each one. New in 0.1.8: a line the reader is unsure of is read again by a second recognizer that sees it 64 pixels high instead of 40, and the surer of the two readings is kept (standard and large). Words that are still unsure are checked against letter counts and the word list of the page's language.

## How it compares

290 pages of the DocLayNet test set (reports, manuals, articles, laws, patents), each read clean at 150 dpi, as a good scan at 200 dpi and as a poor scan at 120 dpi with blur, noise and a slight tilt. The score is word F1 against the words stored in each PDF. 100 is not reachable, some words in a PDF never show on the page. RapidOCR is PP-OCRv6 small on ONNX Runtime, Tesseract is 5.5.6.

| Word F1 | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR light | 93.2 | 93.4 | 85.1 |
| SamOCR standard | 95.1 | 95.1 | 89.6 |
| SamOCR large | **95.2** | **95.2** | **90.2** |
| RapidOCR | 92.8 | 93.2 | 83.1 |
| Tesseract | 91.8 | 91.8 | 74.8 |

0.1.7 read these pages 94.9, 95.0 and 89.1 with standard and 95.1, 95.2 and 90.3 with large. Large is now half a point lower on poor scans: its new recognizer, which also learned handwriting and old print, lost a little on damaged modern print, and its second look does not make that up there.

Seconds a page on one core of a Ryzen 7 5800X3D, 47 or 48 of those pages at each level:

| Seconds per page | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR standard | 1.9 | 1.8 | 3.1 |
| SamOCR large | 3.0 | 3.3 | 5.2 |
| RapidOCR | 4.5 | 4.7 | 3.2 |
| Tesseract | **0.5** | **0.6** | **0.4** |

Light is a new, smaller network in 0.1.13 (see Three sizes). On 12 clean pages, one core of the same machine, it reads a page in 0.64 s where 0.1.12's light took 1.50 s, and writes the whole page as HTML in 0.86 s against 1.86 s.

Tesseract is much faster. All three SamOCR sizes are more accurate, most of all on poor scans. The second look costs most where many lines are unsure: on these poor scans standard and large take 1.5 to 1.6 times as long as in 0.1.7, on handwriting about twice as long, and large can take twice as long as 0.1.7's large on noisy scanned forms. The machine was busy when 0.1.8 was timed, so each size was read in turn with 0.1.7's on the same core, and the times above are 0.1.7's quiet times scaled by that ratio. 0.1.9 and 0.1.10 read each line with the same networks and code as 0.1.8, so these times were not measured again. 0.1.10 builds its word tables in 0.9 s instead of 4.6 s when it starts.

`--cores N` reads and lays out N pages at the same time, and many files given at once share the same processes. The output is the same whatever the number of cores. 14 scanned documents of 2 to 39 pages (240 pages), each written as HTML, PDF, Word, Excel, Markdown and text, standard quality, on a Ryzen 7 5800X3D (8 cores):

| Seconds for 240 pages | one page at a time | 2 cores | 4 cores | 8 cores |
|---|---|---|---|---|
| SamOCR 0.1.10 | 403 | 513 | 246 | **201** |
| SamOCR 0.1.9 | | | | 410 |

Most memory at 8 cores 7.5 GB, at 4 cores 4.4 GB, one page at a time 1.4 GB.

### Tilted pages and photos

60 of the test pages turned 3 to 12 degrees, and the same pages as made-up phone photos. Since 0.1.3 the page is turned straight before reading. 0.1.2 read each line straight across the picture.

| Word F1 | Straight | 3° | 5° | 8° | 12° | -8° | Photo |
|---|---|---|---|---|---|---|---|
| SamOCR light | 93.0 | 92.7 | 92.9 | 92.7 | 92.7 | 92.9 | 92.6 |
| SamOCR standard | 95.1 | **94.9** | **94.9** | 94.9 | 94.9 | **94.9** | 95.0 |
| SamOCR large | **95.2** | 94.8 | **94.9** | **95.0** | **95.0** | **94.9** | **95.1** |
| SamOCR 0.1.2 | 94.9 | 82.4 | 75.2 | 68.3 | 60.5 | 63.8 | 65.3 |
| RapidOCR | 93.0 | 93.0 | 93.3 | 93.3 | 92.8 | 93.3 | 93.4 |
| Tesseract | 91.7 | 80.4 | 63.7 | 35.9 | 13.0 | 47.4 | 36.5 |

### Receipts

The 100 validation receipts of [CORD v2](https://github.com/clovaai/cord), photographed shop receipts. Words right counted as runs of letters and digits, so a missed space or full stop between them does not count.

| CORD validation | light | standard | large |
|---|---|---|---|
| SamOCR 0.1.13 | 84.3 | **96.5** | **96.5** |
| SamOCR 0.1.12 and 0.1.11 | **93.1** | **96.5** | **96.5** |
| SamOCR 0.1.10 and 0.1.9 | 92.4 | 93.9 | 93.9 |
| SamOCR 0.1.8 | 85.8 | 87.5 | 86.4 |

### Handwriting

The 172 phone photos of the GNHK test set: notes, letters, lists and forms from many countries. An entry counts as read right with at most 1 letter in 10 wrong. Neighbours kept means things that belong together, like the cells of a row or a label and its value, come out next to each other. Lines from these photos helped choose between earlier recognizer versions, so the SamOCR numbers may be a bit generous.

| GNHK test photos | Handwritten entries read right | Printed entries read right | Neighbours kept |
|---|---|---|---|
| SamOCR light | 69.6% | 85.6% | 54.9% |
| SamOCR standard | 88.6% | 91.6% | 82.3% |
| SamOCR large | **89.1%** | 92.0% | **82.7%** |
| SamOCR 0.1.7 standard | 85.9% | 91.6% | 78.3% |
| RapidOCR | 73.3% | **92.9%** | 66.8% |


### Other languages

New in 0.1.8: the recognizers know the letters of Czech, Polish, Hungarian, Romanian and the other EU languages written in Latin letters, and they learned from made-up lines in 26 languages. The language of each page is told from its common words, and that language's word list checks the unsure words. There are word lists for 25 languages: Catalan, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Hungarian, Icelandic, Irish, Italian, Latvian, Lithuanian, Maltese, Norwegian, Polish, Portuguese, Romanian, Slovak, Slovenian, Spanish and Swedish.

109 pages of three EU laws in 22 of these languages, read clean, as a good scan and as a poor scan as above. None of the three laws was used for training or for choosing.

| Word F1 | Clean | Good scan | Poor scan |
|---|---|---|---|
| SamOCR light | 96.6 | 96.8 | 83.5 |
| SamOCR standard | 98.5 | 98.6 | 91.5 |
| SamOCR large | **98.6** | **98.6** | **92.9** |
| SamOCR 0.1.7 standard | 86.9 | 87.1 | 73.2 |

## Three sizes

New in 0.1.4, the recognizer comes in three sizes. Pick one with `--quality light`, `standard` or `large`, or `OCR(quality="large")`:

| | light | standard (default) | large |
|---|---|---|---|
| Recognizer weights | 0.84 M | 3.8 M | 9.1 M |
| Second look, weights | none | 9.2 M | 27.4 M |
| Model files | 1.7 MB | 7.7 + 18.5 MB | 18.2 + 54.9 MB |
| Seconds a page, good scan | under 1 (see above) | 1.8 | 3.3 |
| Word F1, good scan | 93.4 | 95.1 | **95.2** |
| Word F1, poor scan | 85.1 | 89.2 | **89.7** |
| Handwritten entries read right (GNHK) | 69.6% | 88.7% | **89.0%** |
| Tick boxes read right | 98.4% | 98.9% | **99.5%** |
| Units and formulas read exactly | 81.3% | 94.2% | **95.6%** |

Times and word F1 are from the test pages above, tick boxes from 100 made-up filled forms (372 boxes), units and formulas such as mL or CuSO4 from 225 of them on made-up pages at 300 dpi that were not used in training. The forms also helped me choose earlier recognizers that these were trained from, so their tick-box numbers may be a bit generous.

Standard is the default. Large reads handwriting, poor scans, tick boxes and units best and takes 1.6 to 1.8 times as long as standard. Light is for speed: since 0.1.13 it is a much smaller network (0.84 M weights) with no second look, sees the page at 60% of its size to find the lines and counts in 8 bits, so it reads a page in under a second on one core. It is about 2 points behind standard on clean pages and 5 to 8 points on poor scans, and much weaker on handwriting (about 1 in 3 handwritten entries wrong) and receipts. For those, use standard. Light and large are downloaded the first time you use them.

## Install

```
pip install samocr
```

No GPU? Install the CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The model files (about 75 MB) download on first use into `~/.cache/samocr` and are checked against `src/samocr/models.json`. The light and large recognizers (2 and 73 MB more) and the three layout files for `--html` and `--to` (55 MB together) download the first time you ask for them. Files that did not change are copied from an earlier version's download when there is one. To use files you already have, set `SAMOCR_MODELS` to their folder.

## Data and privacy

Your files never leave your machine: SamOCR reads everything locally and has no telemetry, usage reports or update check. Its only network use is fetching the model files once, from this repository's releases, and each one is checked against a SHA-256 fingerprint stored in the package. Model files are loaded so that they cannot run code (PyTorch's `weights_only=True`).

To run with no internet, copy the model files into a folder and set `SAMOCR_MODELS` to it: nothing is downloaded then. To fetch them from your own server, set `SAMOCR_MODEL_URL`. `SECURITY.md` has the details and how to report a security problem.

## Use

```
samocr page.png
samocr scan.pdf --pages 1-3 --lines-json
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

`--html` writes each scan as a web page that keeps its headings, paragraphs, lists, tables and pictures. `--to` writes other kinds of files from the same reading, and each kind also has its own flag (`--pdf`, `--docx`, `--xlsx`, `--md`, `--json`, `--txt`):

```
samocr scan.pdf --html
samocr scan.pdf --to pdf,docx,xlsx
samocr scan.pdf --docx --md
```

```python
from samocr import OCR
from samocr.formats import convert

files = convert(OCR(), "scan.pdf", to=["html", "docx"])
open("scan.docx", "wb").write(files["docx"])
```

`html`, `md`, `json` and `txt` come back as text, `pdf`, `docx` and `xlsx` as bytes. The files are marked with the language told from the text (`--lang de` or `convert(..., lang="de")` sets it).

| `--to` | what you get |
|---|---|
| `html` | a web page (the same as `--html`): headings with their levels, paragraphs, lists, tables with merged cells, pictures with captions, running heads and page numbers marked as such |
| `pdf` | a searchable PDF: each page's picture with its words laid invisibly over it, so you can search, select and copy, and bookmarks for the title and headings |
| `docx` | a Word file with Title and Heading styles (the navigation pane and tables of contents work), lists, tables with merged cells and a repeated header row, pictures with their captions |
| `xlsx` | an Excel workbook with a sheet for each table, where numbers and amounts like $3.50 or 12.5% are numbers and codes like 007 stay text, and a sheet with all the text |
| `json` | the page layout for programs: the title and language, then for each page its size and its parts in reading order (title, heading with its level, paragraph, list item, table with its cells, header rows and merged cells, picture with its caption and image, running head and foot, footnote), each with its box in pixels and its lines and words with their boxes and confidences |
| `md`, `txt` | Markdown, or plain text with a form feed between pages |

How the layout is found:

- A page finder (`roles.pt`, two networks) looks at the grey page and the word boxes and marks headings, text, lists, tables, pictures, captions, footnotes, and page headers and footers. Since 0.1.13 every spot also tells how far its own block reaches, so two pictures side by side stay two. A leaning page is straightened first.
- Since 0.1.13 the reading order comes from small networks (in `lines.pt`). For every two lines they tell which one is read first, and the page is cut along its white space, again and again, so that as little as possible goes against them. Tables and boxed text stay whole, and on a receipt or a bill each item is read with its price. Before, the white space alone decided.
- Line networks (`lines.pt`) look at each line with its neighbours and decide what is a heading, a list item, a caption or a page number, and where a paragraph ends.
- Table networks (`tables.pt`) decide which words share a cell, a row and a column and which cells span several. Drawn lines, pale lines and shaded cells help them, but a table does not need any. New in 0.1.8, another network looks at all the text of a table together and finds the rows that title a section, like "Current assets". In HTML each of them starts a row group, the header rows are the table's head, headings over several columns name their group of columns, and the labels in the first column head their rows, so a screen reader can tell where each cell belongs.
- Contents pages come out as lists, captions beside a picture stay with it, and footnotes come after the last column. A bullet the reader left out is looked for in the picture.
- A table, paragraph or list item that runs over the end of a page comes out in one piece, and so does a table that goes on in the next column. Only the searchable PDF and the plain text keep the pages as they are. New in 0.1.10, the end of one page and the start of the next are laid out together as one picture, so a table whose lower part looks different on its own page (fewer columns, a few rows taken for text) is still one table. On 32 annual-report tables that go on over a page break, from documents never used in training, 30 came out as one table and none was joined by mistake (TEDS 0.969).
- New in 0.1.13, a new page layout. On 1,600 pages that no training had used, blocks with the right lines and the right role went from 69% to 82%. More pictures are found (548 instead of 440 of 764), the labels at the edge of a chart go into its picture, more captions stay with their picture, footnotes and list items come out as what they are, each item on a receipt stands with its price, and a form or an invoice with mostly empty rows stays a table.
- New in 0.1.12, figures in tables are written as the page prints them ("$5,087", "30.5%"), thousands points misread for commas are mended in English-style tables (tables with decimal commas keep theirs), money tables keep their row labels in their own column, and a new table network reads two more annual-report tables in a hundred without mistakes. Also, the entries of a list that goes on over a page break (exhibit numbers in annual reports) are no longer taken out as a repeated heading row, a heading repeated with one letter misread still is, and tables on typewritten pages keep words with one blank between them in one cell.
- New in 0.1.11, numbers printed beside the lines of a draft, a bill or a court paper are left out of the text (they stay in the searchable PDF).
- New in 0.1.10, a page that lies on its side or upside down is turned before it is read (`--no-turning` or `OCR(turn_pages=False)` to stop it). On 844 pages that stand, none was turned by mistake.

How it compares, on 90 Word, web and e-book files (30, 40 and 20) printed to PDF and made to look scanned. None of them was used while building it, and each version below was tried on them once. The key is each file's own structure, scored with the measures of [OpenDataLoader Bench](https://github.com/opendataloader-project/opendataloader-bench): reading order, tables (TEDS, on the 40 files that have one) and headings (on the 74 that have them).

| | overall | reading order | tables | headings |
|---|---|---|---|---|
| SamOCR 0.1.12 | **0.787** | **0.943** | **0.591** | **0.690** |
| SamOCR 0.1.11 | 0.785 | **0.943** | 0.585 | **0.690** |
| SamOCR 0.1.10 | 0.784 | 0.942 | 0.575 | **0.690** |
| SamOCR 0.1.9 | 0.785 | 0.942 | 0.580 | **0.690** |
| SamOCR 0.1.8 | 0.785 | 0.942 | 0.582 | **0.690** |
| SamOCR 0.1.7 | 0.781 | 0.942 | 0.561 | 0.687 |
| Docling 2.150.1 | 0.761 | 0.925 | 0.512 | 0.684 |

New in 0.1.11, a table over a page break whose two halves had been glued into the wrong cells, and numbered headings that had been read as a table, are right again: tables are a point higher than in 0.1.10.

Tables alone, 460 of them on 400 more pages made to look scanned: annual reports and medical articles from [FinTabNet](https://developer.ibm.com/exchanges/data/all/fintabnet/) and [PubTables-1M](https://github.com/microsoft/table-transformer), whose cells are known. No page comes from a document that any training set holds. 1.0 means every cell, span and word is right (TEDS), and a table that was not found counts as 0. "No mistake" counts the tables whose rows, columns and spans are all right.

The answer keys of these two sets were made by matching each table with the document's own data, not by people, and some of them are wrong. New in 0.1.10, every table that a SamOCR version did not read exactly (112 of 491) was looked at beside its page, without the program's reading. 31 were left out: 8 pages that cannot be read, 14 keys whose cells, spans or headings do not match the page, and 9 whose text is wrong (minus signs, Greek letters and arrows come out as other characters, or the words are in the wrong case). All versions below are scored on the 460 that are left.

| | annual reports (254 tables) | no mistake | medical articles (206 tables) | no mistake |
|---|---|---|---|---|
| SamOCR 0.1.12 large | **0.966** | 89.0% | **0.936** | **81.6%** |
| SamOCR 0.1.12 | 0.965 | **89.4%** | 0.932 | **81.6%** |
| SamOCR 0.1.11 large | 0.951 | 87.4% | **0.936** | 80.1% |
| SamOCR 0.1.11 | 0.951 | 87.8% | 0.933 | 81.1% |
| SamOCR 0.1.10 large | 0.950 | 87.0% | **0.936** | 80.1% |
| SamOCR 0.1.10 | 0.950 | 87.4% | 0.933 | 81.1% |
| SamOCR 0.1.9 large | 0.950 | 87.0% | 0.928 | 78.6% |
| SamOCR 0.1.9 | 0.947 | 85.4% | 0.928 | 79.6% |
| SamOCR 0.1.8 | 0.939 | 84.6% | 0.918 | 77.7% |
| Docling 2.150.1 | 0.846 | 11.0% | 0.772 | 26.2% |

The table numbers of 0.1.8's README (0.919 and 0.887) came from pages that shared documents with the table networks' training and were about 1 to 2 points too high.


On the 200 OpenDataLoader Bench pages I built it on, also made to look scanned, it gets 0.942 overall against 0.888 for Docling (0.1.7: 0.934). Weak spots: tables inside tables, forms with boxes side by side, narrow columns of text side by side that are sometimes read across, words inside charts and screenshots that come out as text, equations with fractions that come out as small tables, old bills and cards with handwriting between drawn lines that are partly taken for a picture, and bold lines that look like headings but were not meant as one.

Finding the layout adds about two fifths to the reading time (0.6 s to 1.4 s a page), as in 0.1.12, measured on 12 scans of the 200 pages above with the two versions in turn on one core.

The `examples` folder has three scans and the web pages made from them, and the order form in every format (`order_form.pdf`, `.docx`, `.xlsx`, `.md`, `.json` and `.txt`).

## Engineering drawings

`--turned drawing` reads dimensions and notes at any angle and keeps signs like Ø, ±, ° and R. On the seven sample drawings of [eDOCr2](https://github.com/javvi51/edocr2), which were not used in training, a dimension counts when every number and sign in it is right:

| | dimensions right, of 80 |
|---|---|
| SamOCR 0.1.8, `--turned drawing` | **67** |
| SamOCR 0.1.8 large, `--turned drawing` | 65 |
| SamOCR 0.1.8 light, `--turned drawing` | 59 |
| SamOCR 0.1.8 | 42 |
| SamOCR 0.1.7, `--turned drawing` | 59 |
| SamOCR 0.1.7 | 38 |

It reads the page several times, so a sheet takes about five times as long. Tolerance frames and very small or crossed-out dimensions are still often missed.

## Models

| file | what it is | size |
|---|---|---|
| `detector.pt` | line detector, 0.6 M parameters | 1.3 MB |
| `detector_photo.pt` | line detector for photographs (receipts), same size, used only for pages that look photographed | 1.3 MB |
| `recognizer.pt` | line recognizer, standard size, 3.8 M parameters | 7.7 MB |
| `recognizer_tall.pt` | second look for standard, reads lines 64 pixels high, 9.2 M parameters | 18.5 MB |
| `recognizer_light.pt` | light recognizer, 0.84 M parameters, only downloaded when used | 1.7 MB |
| `recognizer_large.pt` | large recognizer, 9.1 M parameters, only downloaded when used | 18.2 MB |
| `recognizer_large_tall.pt` | second look for large, reads lines 64 pixels high, 27.4 M parameters, only downloaded when used | 54.9 MB |
| `edges.pt` | second recognizer for page numbers at the edges, 9.0 M parameters | 18.1 MB |
| `roles.pt` | page finder for `--html` and `--to`, two networks of 2.0 M and 3.2 M parameters, only downloaded when used | 10.3 MB |
| `tables.pt` | table networks for `--html` and `--to`, six of 0.5 to 1.4 M parameters and one of 10.0 M for the rows that title a section, only downloaded when used | 30.3 MB |
| `lines.pt` | line networks for `--html` and `--to`, three of 1.2 to 2.1 M parameters, and three of 0.6 to 1.2 M for the reading order, only downloaded when used | 14.8 MB |
| `char_counts.npz` | character n-gram counts | 21.4 MB |
| `words.npz` | word lists with frequencies, one for each of the 25 languages | 7.7 MB |

Without `char_counts.npz` or `words.npz` you get the plain network output.

## Training data

- Line detector: page images from DocLayNet (CDLA-Permissive-1.0). The photo line detector was also taught on the training receipts of CORD v2 (CC BY 4.0) and made-up receipts.
- Page finder and line networks: DocLayNet's labelled pages and tables of FinTabNet (CDLA-Permissive-1.0), tables of PubTables-1M articles (CDLA-Permissive-2.0), public-domain books, reports of US agencies, made-up pages, and other public documents.
- Line recognizer: text lines from DocLayNet and FinTabNet (CDLA-Permissive-1.0), the training receipts of CORD v2 (CC BY 4.0), one-line table cells of PubTables-1M articles (CDLA-Permissive-2.0), Wikipedia text (CC BY-SA 4.0) and public-domain books printed in open fonts, NIST Special Database 19, GNHK (GoodNotes, CC BY 4.0), and other public documents and handwriting collections.
- Character counts and word list: counted from Wikipedia (CC BY-SA 4.0). Only the counts are stored, no text.

## Tried and dropped

- Two table networks instead of six, to save 6 MB and time: medical tables 0.872 against 0.878, annual reports 0.900 against 0.905. The six stayed.
- A stricter rule for headings that end in a colon, because form labels like "Date:" were taken for headings: 19 fewer of those, but 6 real headings lost too. Not kept.
- Made-up Word and form pages as extra training for the line networks: no better. The page finder did get better with them, so they stayed there.
- An even bigger recognizer, 27 M weights instead of large's 9 M. Better on handwriting in made-up forms (94.4% of 891 entries read right against 88.9%), but no better on new people's handwriting (GNHK test lines: 14.9% of letters wrong against 13.7%) and about twice as slow. I kept the smaller one.
- The 27 M recognizer only as a second look at unsure lines, reading them 40 pixels high like the others: a little better on poor scans (word F1 89.9 against 89.5), a little worse on clean pages, no better on new handwriting, and 10 to 40% slower. Not kept in 0.1.7. Reading the unsure lines 64 pixels high is what made the second look worth it in 0.1.8.
- Reading each line in 8 pixel steps instead of 4, to make the recognizer faster: 40 to 55% more letters wrong. Stopped. The second-look recognizers do take 8 pixel steps, but on lines 64 pixels high.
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

`CONTRIBUTING.md` has how to report a problem or send a change, and `UPDATING.md` how changes and new model files are published.

## License

Apache License 2.0, see `LICENSE` and `NOTICE`.
