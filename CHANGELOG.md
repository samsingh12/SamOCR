# Changelog

## 0.1.3

- Faster on poor scans: each doubtful word is checked against the word list on its own part of the line instead of the whole line, word-list searches are remembered, letter counts are looked up once, and the alignment works on whole arrays. On 50 poor scans, one core: 6.05 to 3.71 seconds a page; clean pages 3.30 to 3.13. Word F1 on 290 DocLayNet test pages is unchanged (poor scans 89.35 to 89.36).

## 0.1.2

- Reading order: lines are grouped into rows with a height tolerance and read left to right; columns of long lines are read one after another. Each line has a `row` number. On 300 DocLayNet test pages, the share of lines that step back against the PDF's own text order fell from 30.9% to 8.8%.
- Plain text output prints one row per line.
- Output is written as UTF-8 on Windows too.
- README: accuracy and speed against RapidOCR and Tesseract.

## 0.1.1

README: architecture diagram and a short description of how the parts work together.

## 0.1.0

First release: text line detector, CTC line recognizer with a character n-gram model and word list, command line tool for images and PDFs.
