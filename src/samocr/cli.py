from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from samocr.pipeline import OCR, QUALITIES


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    pages: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        elif part.strip():
            pages.append(int(part))
    return pages


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="samocr", description="Read text from scanned pages, photos of documents and PDFs.")
    parser.add_argument("files", nargs="+", help="image files or PDFs")
    parser.add_argument("--dpi", type=float, help="resolution of the input (images: taken from the file, else estimated from the text height; PDFs: rendered at 200)")
    parser.add_argument("--pages", help="pages to read, e.g. 1,3-5")
    parser.add_argument("--lines-json", action="store_true", help="print the lines with their words, boxes and confidences as JSON "
                        "(--json before 0.1.13)")
    parser.add_argument("--models", help="folder with detector.pt, recognizer.pt, char_counts.npz and words.npz")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--quality", choices=QUALITIES, default="standard",
                        help="recognizer size: light is the fastest, large the most accurate and the one 0.1.3 used "
                        "(light and large are downloaded the first time they are used)")
    parser.add_argument("--cores", type=int, help="cores to use: that many pages or images are read at the same time, each in its own process "
                        "(default: one page at a time with PyTorch's own number of threads)")
    parser.add_argument("--keep-unsure", action="store_true", help="keep lines read with little confidence and no sure word "
                        "(by default they are left out: most are marks or picture texture read as letters)")
    parser.add_argument("--turned", choices=["sideways", "drawing"], default="",
                        help="also read text turned on its side (sideways), or at any angle as on engineering drawings (drawing); "
                             "each turn reads the page again, so this is slower")
    parser.add_argument("--no-turning", action="store_true", help="read every page as it lies (by default a page that lies on its side or upside "
                        "down is found by its bad reading and read the right way up)")
    parser.add_argument("--no-boxes", action="store_true", help="do not look for tick boxes (by default each is written as \u2611 or \u2610)")
    parser.add_argument("--no-edge-check", action="store_true", help="keep short numbers at the top and bottom edges that a second reading "
                        "finds to be page decoration (by default they are left out)")
    parser.add_argument("--html", action="store_true", help="write each file as a web page with its headings, paragraphs, lists, tables, "
                        "pictures and tick boxes (NAME.html beside the file, or in --out)")
    for kind, what in (("pdf", "a searchable PDF"), ("docx", "a Word file"), ("xlsx", "an Excel workbook"), ("md", "Markdown"),
                       ("json", "JSON: each page's parts in reading order with their boxes, lines and words"), ("txt", "plain text")):
        parser.add_argument(f"--{kind}", action="store_true", help=f"write each file as {what} (NAME.{kind}; the same as --to {kind})")
    parser.add_argument("--to", help="write each file in these formats, comma separated: html, pdf (searchable: each page's picture with "
                        "the text under it), docx, xlsx (each table on its own sheet, then all the text), md, json (each page's headings, paragraphs, lists, "
                        "tables with their cells and pictures, in reading order, with boxes and confidences), txt")
    parser.add_argument("--out", help="folder for the files --html, --pdf, --docx, --xlsx, --md, --json, --txt and --to write (default: beside each input)")
    parser.add_argument("--lang", help="language of the text, written into the file (default: told from its words)")
    args = parser.parse_args(argv)
    formats = [f.strip().lower() for f in (args.to or "").split(",") if f.strip()]
    if args.html and "html" not in formats:
        formats.insert(0, "html")
    formats += [kind for kind in ("pdf", "docx", "xlsx", "md", "json", "txt") if getattr(args, kind) and kind not in formats]
    if formats:
        from samocr.formats import FORMATS
        unknown = [f for f in formats if f not in FORMATS]
        if unknown:
            parser.error(f"unknown format {', '.join(unknown)}: choose from {', '.join(FORMATS)}")

    ocr = OCR(args.models, args.device, tick_boxes=not args.no_boxes, keep_unsure=args.keep_unsure, edge_check=not args.no_edge_check,
              quality=args.quality, turned=args.turned, turn_pages=not args.no_turning)
    pages = parse_pages(args.pages)
    if formats:
        from samocr.formats import convert_files

        for name, out in zip(args.files, convert_files(ocr, args.files, formats, args.dpi, pages, args.cores, args.lang)):
            for kind, data in out.items():
                target = Path(args.out or Path(name).parent) / f"{Path(name).stem}.{kind}"
                if target.resolve() == Path(name).resolve():
                    target = target.with_name(f"{Path(name).stem}-ocr.{kind}")
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(data, str):
                    target.write_text(data, encoding="utf-8")
                else:
                    target.write_bytes(data)
                print(target)
        return 0
    output = []
    if args.cores:
        results = ocr.read_files(args.files, args.dpi, pages, cores=args.cores)
    else:
        results = (ocr.read_file(name, args.dpi, pages) for name in args.files)
    for name, result in zip(args.files, results):
        if args.lines_json:
            output.append({"file": name, "pages": [[line.to_dict() for line in page] for page in result]})
        else:
            for page in result:
                rows = itertools.groupby((line for line in page if line.text), key=lambda line: line.row)
                sys.stdout.write("\n".join(" ".join(line.text for line in row) for _, row in rows) + "\n\n")
    if args.lines_json:
        json.dump(output, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
