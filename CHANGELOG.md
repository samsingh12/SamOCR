# Changelog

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
