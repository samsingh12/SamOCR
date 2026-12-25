# Changelog

## 0.1.7

- Scan to HTML, Word, Excel, Markdown and PDF: a new page layout. On 84 Word, web and e-book files printed to PDF and made to look scanned, none of them used while building it, scored with the measures of OpenDataLoader Bench: 0.851 overall (reading order 0.959, tables 0.649, headings 0.793), against 0.798 (0.947, 0.488 and 0.735) for 0.1.6 and 0.782 (0.923, 0.470 and 0.738) for Docling 2.150.1.
- Tables: six small networks (`tables.pt`) decide which pieces of text share a cell, a row and a column, and which cells span several, for tables with and without ruled lines. The page finder says where a table is, tables standing side by side or right below each other are kept apart, pale lines and shaded cells count as cell borders when they fit the text, and lone dashes and dollar signs stay in their cells. On 566 tables from annual reports (335) and medical articles (231) made to look scanned, from documents not used in training: 0.914 and 0.888 of 1.0 (TEDS), against 0.533 and 0.554 for 0.1.6 and 0.833 and 0.788 for Docling.
- Page breaks: a table, paragraph or list item that runs over the end of a page comes out in one piece in HTML, Word, Excel and Markdown, a heading row repeated on the next page only once. A page head that is repeated page after page is marked as a running head, also when it takes several lines. The Word file has no page break in the middle of such a piece.
- Reading order: the page is split at its widest white spaces, so columns, boxes beside the text and tables come out one after the other. Lines the line finder reads across a narrow gap between two columns are cut there before they are read; this also helps plain reading.
- Headings: two networks (`lines.pt`) look at each line with its neighbours (size, boldness, spacing, the page finder's answer) and decide what it is and whether the next line goes on in the same paragraph. Formulas and the name under a quote ("—Robert Christgau") are no headings.
- Lists: a bullet that the reader left out is looked for in the picture (dots and rings, also between specks), and a line that starts with a bullet sign is always a new item.
- A leaning page is straightened before its layout is read, contents pages come out as lists, captions beside a picture stay with it and are no longer cut into its picture, and footnotes come after the last column.
- A larger page finder (`roles.pt`), trained also on printed e-books, made-up web and office pages and table pages.
- Text turned on its side or running at an angle: `--turned sideways`, or `--turned drawing` for engineering drawings (`OCR(turned=...)`). It reads the page several times and is off by default.
- New light and standard recognizers, fine-tuned on made-up dimension lines (Ø, ±, °, R, threads, fits). On seven sample drawings from the eDOCr2 project, `--turned drawing` reads 59 of 80 dimensions with every number and sign right, against 29 with 0.1.6. Units and formulas on made-up pages not used in training: standard 94.7% exact (91.6%), light 90.2% (91.6%). On 290 DocLayNet test pages, word F1 clean, on good scans and on poor scans: light 94.8, 94.9 and 88.4 (94.8, 94.9 and 88.5), standard 94.9, 95.0 and 89.1 (94.8, 94.9 and 89.1). On the 172 GNHK test photos, light reads 85.4% of handwritten entries right (85.1%) and standard 85.9% (86.1%).
- The large recognizer is unchanged (the one in 0.1.3).
- Finding the layout now adds about half of the reading time (0.8 s a page on one core of a Ryzen 7 5700X, 0.17 s in 0.1.6). Reading without `--html` or `--to` is about as fast as before.
- New model files (`models-v6`): the light and standard recognizers, the page finder, `tables.pt` and `lines.pt` (25 MB together, only downloaded when `--html` or `--to` is used). The other five files are the same as in `models-v5` and are copied from an earlier download when there is one.

## 0.1.6

- Scans to other files: `--to pdf,docx,xlsx,md,txt` (or `samocr.formats.convert`) writes, from the same layout as the web pages, a searchable PDF (each page's picture with its words laid invisibly over it, bookmarks for the title and headings), a Word file (Title and Heading styles, lists, tables with merged cells and a repeated header row, pictures with their captions), an Excel workbook (a sheet for each table, with numbers and amounts as numbers and codes like 007 as text, and a sheet with all the text), Markdown or plain text. The order form in `examples` is in every format.
- A page finder for `--html` and `--to` (`roles.pt`): two small networks of 1.0 M parameters, their answers averaged, trained on DocLayNet's labelled pages with scan damage added. They mark headings, text, lists, tables, pictures, captions, and page headers and footers. It is downloaded the first time `--html` or `--to` is used.
- Tables drawn with ruled lines are read from their grid, merged cells as rowspan and colspan. The lines are found against the local background, so shaded bands keep their borders. Rows under a tall header cell are header rows, and a cell over two lines stays one cell.
- Headings: a short line a little larger and bolder than the text, or a bold one-line label ending in a colon, can be a heading, and a row the finder reads as a heading becomes one heading. A cover title repeated small as a running head, or a larger heading at the top of a page, is no longer taken for the page header, and a line starting with a dash is no heading.
- On 84 Word, web and e-book files printed to PDF and made to look scanned, none of them used while building it, scored with the measures of OpenDataLoader Bench: 0.798 overall (reading order 0.947, tables 0.488, headings 0.735), against 0.782 for Docling 2.150.1's default converter (0.923, 0.470 and 0.738).
- Text reading is the same as in 0.1.5: the same line detector and recognizers.
- A model download that fails leaves no partial file behind.
- New model files (`models-v5`): the page finder. The other seven files are the same as in `models-v4` and are copied from an earlier download when there is one.

## 0.1.5

- Scan to HTML: `--html` writes a scan or PDF as a web page with its headings, paragraphs, lists, tables and pictures. Three examples in `examples`.
- New light and standard recognizers, fine-tuned on more made-up pages (tick boxes, units and formulas, numbers, single table cells) and handwriting. On 100 made-up filled forms, 97.6% (light) and 99.7% (standard) of the 372 tick boxes are read in the right state, against 85.5% and 92.7%, and none wrong. Units and formulas such as mL or CuSO4, on made-up pages not used in training, are read exactly 91.6% of the time by both, against 75.6% and 76.0%. On 3,636 made-up table cells with wide gaps, light reads 98.8% right (96.9%) and drops the first character of 3 cells, one a minus sign (27, 13 of them minus signs); standard reads 99.2% right (97.8%) and drops one minus sign (none). On 290 DocLayNet test pages, word F1 clean, on good scans and on poor scans: light 94.8, 94.9 and 88.5 (94.7, 94.8 and 87.9), standard 94.8, 94.9 and 89.1 (94.7, 94.9 and 88.3). On the 172 GNHK test photos, light reads 85.1% of handwritten entries right (85.1%) and standard 86.1% (84.6%). Seconds a page on one core: light 1.4, 1.4 and 1.9, standard 1.6, 1.6 and 2.1.
- The large recognizer is unchanged (the one in 0.1.3): word F1 95.1, 95.1 and 90.3 on the same pages (95.0, 95.1 and 90.2), 86.4% of handwritten entries read right (86.4%).
- Rows whose words stand far apart, as in tables: two overlapping line pieces no longer read the same words twice ("Qty Pr Price"). On 18 made-up table pages with wide gaps, every word comes out exactly once on 17 with large and standard and on 15 with light, against 10 of 18 with 0.1.4.
- Tick boxes the box finder misses take their state from the ink inside them, and a box sign is never dropped as a piece read twice unless the other piece is a box sign too. With 0.1.4's recognizers the 100 forms are read as before. On a line with a tick box, runs of spaces become one space and spaces at the ends are dropped ("☑  Check" had two).
- Docstrings only on `OCR` and its read methods.
- New model files (`models-v4`): the light and standard recognizers. The line detector, the large and edge recognizers, the letter counts and the word list are unchanged and are copied from an earlier download when there is one.

## 0.1.4

- Three recognizer sizes, chosen with `OCR(quality=...)` or `--quality`: `light` (2.9 M weights), `standard` (3.8 M, the new default) and `large` (9.0 M, the recognizer of 0.1.3). **To keep the results of 0.1.3, use `quality="large"`.** On 290 DocLayNet test pages, word F1 clean, on good scans and on poor scans: light 94.7, 94.8 and 87.9, standard 94.7, 94.9 and 88.3, large 95.0, 95.1 and 90.2. Seconds a page on one core: light 1.4, 1.4 and 1.9, standard 1.6, 1.6 and 2.2, large 2.8, 2.8 and 3.2. On 100 made-up filled forms, 85.5%, 92.7% and 95.7% of tick boxes are read in the right state. On the 172 GNHK test photos, 85.1%, 84.6% and 86.4% of handwritten entries are read right. The light and large files are downloaded the first time they are used.
- A new line detector, trained also on page numbers printed in circles, boxes, tabs and bands, and on early-reader lines with wide gaps between short words. Page numbers inside grey or dark boxes, the known issue of 0.1.3, are found again: on 252 made-up pages with page numbers in such shapes, 199 are read where they are printed, against 160 with 0.1.3. With the large recognizer, as in 0.1.3: on the 172 GNHK test photos, 86.4% of handwritten entries are read right (85.9%) and 79.5% of neighbours stay together (77.7%); on 290 DocLayNet test pages, word F1 95.0 clean, 95.1 good scans and 90.2 poor scans (95.0, 95.1 and 90.1).
- Single digits standing alone, as in table cells, are kept when the detector is sure of them: on 108 made-up table pages, 1,119 of 1,151 such digits are read, against 1,075. A small region counts only when nothing else stands near it, so pieces of text printed sideways in a margin are not read as digits.
- Page decoration: short numbers found in the top or bottom tenth of a page are read again by a second recognizer, trained also on made-up page decoration (rows of shapes, stripes, ribbons, stylised numbers) and lone page numbers, and left out where it reads no digit. On the headers and footers of 127 books with decorated pages, lines read from decoration fell from 335 to 213, while real lines went from 1,340 to 1,345. The second recognizer (`edges.pt`, 18 MB) is downloaded the first time it is needed; turn the check off with `OCR(edge_check=False)` or `--no-edge-check`.
- Tick boxes: the bowl of a large bold letter (b, d, o, p) is no longer taken for a box. On 12 made-up verb charts in bold type, false ☑ fell from 26 to 0; on 60 made-up pages of bold words in 140 fonts, false boxes over the words fell from 325 to 116, and 984 of 1,181 drawn boxes are read in the right state, against 999 (boxes whose border is a fifth of their side or more are found less often). With the large recognizer, 95.7% of options on 100 made-up filled forms are read in the right state, as before, and none wrong.
- With the large recognizer the speed is about that of 0.1.3; the edge check adds about 0.02 seconds a page.
- New model files (`models-v3`): the new line detector, the second recognizer for the page edges, and the standard and light recognizers. The large recognizer (0.1.3's `recognizer.pt`), the letter counts and the word list are unchanged and are copied from an earlier download when there is one.

## 0.1.3

- Tilted pages and photos: the tilt is measured from the line detector's output and the page is turned straight before its lines are read. On 60 DocLayNet test pages turned 3 to 12 degrees either way, word F1 rose from 60 to 82 to 94.6 to 95.0, the same as straight pages (95.1), and on made-up phone photos of them from 65 to 95. Boxes are still in the input picture's pixels, and each line now has a `polygon` with its four corners.
- Slanted lines on a straight page, such as a note written at an angle: each line is cut out along its own slope and read in the row it begins beside.
- A new line detector, trained also on handwriting, slanted notes, filled forms and photos. On 403 such check pages it finds 82.9% of lines whole, against 55.7%, with printed pages level.
- Forms: an answer written under its label is read right after that label.
- Tick boxes are found in the picture and written as ☑ or ☐. Turn off with `OCR(tick_boxes=False)` or `--no-boxes`.
- Word boxes: each line lists its words (`line.words`: text, box, polygon, confidence), placed from where the recognizer read each letter and the ink of the line. On 180 DocLayNet validation pages, 96% of the words read right have a box overlapping the PDF's word box by half or more (90% on poor scans).
- Many pages at once: `--cores N` or `OCR.read_files(paths, cores=N)` reads N pages at the same time, each in its own process. 48 scanned pages on an 8-core Ryzen 7 5700X: 151 seconds on one core, 44 on eight, and 72 one page at a time with PyTorch spreading each page over all threads, as before.
- Without a resolution, the scale is guessed from the page size and checked against the text height. Photos are turned upright by their EXIF orientation.
- Lines read with little confidence and no word read surely are left out (most are marks, ruled lines or picture texture read as letters); short numbers near the top or bottom edge stay, as page numbers. `--keep-unsure` or `OCR(keep_unsure=True)` keeps every line.
- Large text, such as big handwriting, is brought to 44 pixels for the line detector instead of 20. On a page rescaled for its text height, the normal-size lines of the first look are kept, so a page number beside large text is no longer lost.
- A page is turned straight only when its line-shaped parts add up to more than half the page width, so a line or two of photo texture no longer turns a straight photo.
- Handwriting: on the 172 GNHK test photos, 85.9% of handwritten entries are read right (RapidOCR 73.3%) and 77.7% of neighbours stay together (RapidOCR 66.8%). On 290 DocLayNet test pages, word F1 95.0 clean, 95.1 good scans and 90.1 poor scans (RapidOCR 92.8, 93.2 and 83.1).
- Fixed: with a resolution of 141 to 147 dpi, line boxes were placed wrongly.
- Faster, most of all on poor scans: 6.3 to 3.1 seconds a page on one core; clean pages and good scans 3.2 to 2.7, with the tilt check and word boxes included. Lines of similar width are read together, and each doubtful word is checked against the word list on its own part of the line.
- New model files (`models-v2`): the new line detector, 0.6 M weights instead of 1.4 M. The other three files are unchanged and are copied from an earlier download when there is one.
- README: tilted pages and photos, handwritten notes, times on one core and on several, and the diagram in one color.
- Known issue: page numbers printed inside grey or dark boxes, as in many school books, are found less often than in 0.1.2. A line detector that
  finds them is being tested for the next version.

## 0.1.2

- Reading order: lines are grouped into rows with a height tolerance and read left to right; columns of long lines are read one after another. Each line has a `row` number. On 300 DocLayNet test pages, the share of lines that step back against the PDF's own text order fell from 30.9% to 8.8%.
- Plain text output prints one row per line.
- Output is written as UTF-8 on Windows too.
- README: accuracy and speed against RapidOCR and Tesseract.

## 0.1.1

README: architecture diagram and a short description of how the parts work together.

## 0.1.0

First release: text line detector, CTC line recognizer with a character n-gram model and word list, command line tool for images and PDFs.
