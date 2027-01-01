"""Scans as Word, Excel, searchable PDF, Markdown, JSON or plain text, from the same page layout as the web pages."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import struct
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from PIL import Image

from samocr.html import BULLET_SIGNS, Block, Page, arrange, asked_pages, grouped, header_rows, page_html, page_words, read_pages
from samocr.page_breaks import mended
from samocr.pipeline import OCR

FORMATS = ("html", "pdf", "docx", "xlsx", "md", "json", "txt")
JPEG_QUALITY = 80
EMU = 914400
TWIPS = 1440
MARGIN = 1.0
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
PLAIN_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")
CURRENCY = "$\u20ac\u00a3\u00a5"
PARTS = {"title": "title", "h": "heading", "p": "paragraph", "li": "list item", "row": "row", "head": "running head",
         "foot": "running foot", "figure": "picture", "table": "table"}
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def x(text: str) -> str:
    return escape(CONTROL.sub("", text))


def pieces_text(b: Block) -> str:
    return "\t".join(line.text for line in b.lines) if b.kind in ("row", "head", "foot") and len(b.lines) > 1 else b.text


def picture_text(b: Block) -> list[tuple[str, str]]:
    """A picture's caption and the words read inside it, in the order they stand on the page."""
    parts = [("caption", b.caption), ("picture", "\n".join(line.text for line in b.lines) or b.text)]
    return [(kind, t) for kind, t in (parts if b.above else parts[::-1]) if t]


def number(text: str) -> tuple[int | float, str] | None:
    """The value and Excel number format of a cell that holds an amount (1,234.5, (12), -$3.50, 12.5%); None for codes
    such as 007 and for anything else."""
    s = text.strip()
    negative = len(s) > 2 and s[0] == "(" and s[-1] == ")"
    if negative:
        s = s[1:-1].strip()
    symbol = ""
    for _ in range(2):
        if s[:1] in "-\u2212" and s[1:2] != "-":
            negative, s = not negative, s[1:].lstrip()
        elif s[:1] and s[0] in CURRENCY and not symbol:
            symbol, s = s[0], s[1:].lstrip()
    percent = s.endswith("%") and not symbol
    s = s[:-1].rstrip() if percent else s
    if not PLAIN_NUMBER.fullmatch(s) or len(re.sub(r"\D", "", s)) > 15 or re.match(r"0\d", s):
        return None
    decimals = len(s.split(".")[1]) if "." in s else 0
    value = float(s.replace(",", "")) * (-1 if negative else 1) / (100 if percent else 1)
    places = "." + "0" * decimals if decimals else ""
    if percent:
        return value, "0" + places + "%"
    shown = ("#,##0" if "," in s or symbol else "0") + places
    if symbol:
        return value, ("$" if symbol == "$" else f'"{symbol}"') + shown
    return (int(value) if not decimals else value), (shown if "," in s or decimals else "General")


def zipped(parts: list[tuple[str, str | bytes]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts:
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data.encode("utf-8") if isinstance(data, str) else data)
    return buffer.getvalue()


def core(title: str, lang: str) -> str:
    return (XML + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + x(title) + "</dc:title><dc:language>" + x(lang)
            + "</dc:language></cp:coreProperties>")


def markdown(pages: list[Page], title: str) -> str:
    out: list[str] = []
    for p in pages:
        for item in grouped(p.blocks):
            if isinstance(item, tuple):
                kind, items = item
                out.append("\n".join(list_line(kind, t).replace("\n", "  \n   ") for t in items))
            elif item.kind in ("title", "h"):
                out.append("#" * max(1, item.tag) + " " + item.text)
            elif item.kind == "table":
                out.append((f"*{item.caption}*\n\n" if item.caption else "") + md_table(item))
            elif item.kind == "figure":
                alt = item.text.replace("]", "").replace("\n", " ")
                image = f"![{alt}]({item.picture})" if item.picture else "<!-- image -->"
                caption = [f"*{item.caption}*"] if item.caption else []
                out.append("\n\n".join(caption + [image] if item.above else [image] + caption))
            else:
                out.append(md_text(pieces_text(item).replace("\t", " ")).replace("\n", "  \n"))
    return "\n\n".join(s for s in out if s) + "\n"


def list_line(kind: str, text: str) -> str:
    m = re.match(r"(\d{1,3})[.)]\s*", text)
    if kind == "ol" and m:
        return f"{m.group(1)}. {text[m.end():]}"
    if text[:1] in BULLET_SIGNS:
        text = text[1:].lstrip()
    return "- " + text


def md_text(text: str) -> str:
    if re.match(r"[#>+*-]", text):
        return "\\" + text
    m = re.match(r"\d+([.)])\s", text)
    return text[:m.start(1)] + "\\" + text[m.start(1):] if m else text


def md_table(b: Block) -> str:
    rows = [[c.replace("|", "\\|").replace("\n", " ").strip() for c in row] for row in b.cells if row]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join(["---"] * width) + "|"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def rounded(box) -> list[float]:
    return [round(float(v), 1) for v in box]


def block_dict(b: Block) -> dict:
    """One part of a page for the JSON output: its kind, box, text and lines, and what its kind adds (a heading's level, a
    table's cells, header rows and merged cells, a picture's caption and image)."""
    d: dict = {"type": PARTS.get(b.kind, b.kind), "box": rounded(b.box)}
    if b.kind in ("title", "h"):
        d["level"] = max(1, b.tag)
    if b.kind == "table":
        d["cells"] = b.cells
        d["header_rows"] = header_rows(b)
        d["merged"] = [{"row": r, "column": c, "rows": h, "columns": w} for (r, c), (h, w) in sorted(b.spans.items())]
    elif b.kind == "figure":
        d["text"] = "\n".join(line.text for line in b.lines) or b.text
    else:
        d["text"] = pieces_text(b).replace("\t", " ")
    if b.kind in ("table", "figure") and b.caption:
        d["caption"], d["caption_above"] = b.caption, bool(b.above)
    if b.kind == "figure" and b.picture:
        d["image"] = b.picture
    if b.note:
        d["footnote"] = True
    if b.math:
        d["equation"] = True
    d["lines"] = [line.to_dict() for line in b.lines]
    return d


def json_doc(pages: list[Page], title: str, lang: str) -> str:
    """The document as JSON: its title and language, then each page's size and parts in reading order. Boxes are
    (left, top, right, bottom) in pixels of the page as read, at the page's `dpi`; a table that goes on over a page break
    is whole on the page where it starts, and `continues` marks a page whose first paragraph goes on from the page before."""
    doc = {"title": title, "language": lang, "pages": [
        {"number": p.number, "width": p.width, "height": p.height, "dpi": round(float(p.dpi), 1), "continues": bool(p.runs_on),
         "blocks": [block_dict(b) for b in p.blocks]} for p in pages]}
    return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"


def text(pages: list[Page], title: str) -> str:
    out = []
    for p in pages:
        parts = []
        for item in grouped(p.blocks):
            if isinstance(item, tuple):
                parts.append("\n".join(item[1]))
            elif item.kind == "table":
                parts.append("\n".join(([item.caption] if item.caption else []) + ["\t".join(row) for row in item.cells]))
            elif item.kind == "figure":
                parts.append("\n".join(t for _, t in picture_text(item)))
            else:
                parts.append(pieces_text(item))
        out.append("\n\n".join(s for s in parts if s))
    return "\n\f".join(out) + "\n"


DOCX_STYLES = XML + """<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/>
<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="{lang}"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="160" w:line="259" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="240"/></w:pPr><w:rPr><w:sz w:val="52"/><w:szCs w:val="52"/></w:rPr></w:style>
{headings}
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:rPr><w:i/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="60"/><w:ind w:left="720" w:hanging="360"/></w:pPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="PageFurniture"><w:name w:val="Page Furniture"/><w:basedOn w:val="Normal"/>
<w:rPr><w:color w:val="767676"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/>
<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/>
</w:tblCellMar></w:tblPr></w:style>
<w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:basedOn w:val="TableNormal"/><w:tblPr><w:tblBorders>
<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>
<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>
<w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>
</w:tblBorders></w:tblPr></w:style>
</w:styles>"""
HEADING_SIZES = (32, 28, 26, 24, 22, 22)


def heading_styles() -> str:
    return "\n".join(f'<w:style w:type="paragraph" w:styleId="Heading{n}"><w:name w:val="heading {n}"/><w:basedOn w:val="Normal"/>'
                     f'<w:next w:val="Normal"/><w:uiPriority w:val="9"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" '
                     f'w:after="80"/><w:outlineLvl w:val="{n - 1}"/></w:pPr><w:rPr><w:b/>{"<w:i/>" if n == 6 else ""}'
                     f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>' for n, size in enumerate(HEADING_SIZES, 1))


def para(text: str, style: str | None = None) -> str:
    pr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    lines = ["<w:r><w:tab/></w:r>".join(f'<w:r><w:t xml:space="preserve">{x(part)}</w:t></w:r>' for part in line.split("\t")) for line in text.split("\n")]
    runs = "<w:r><w:br/></w:r>".join(lines)
    return f"<w:p>{pr}{runs}</w:p>"


def covered_by(spans: dict) -> dict[tuple[int, int], tuple[int, int, int, int]]:
    return {(r + i, c + j): (r, c, h, w) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w) if i or j}


def word_table(b: Block, width: int) -> str:
    if not any(b.cells):
        return ""
    n = max(len(r) for r in b.cells)
    col = width // n
    hidden = covered_by(b.spans)
    out = [f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{col * n}" w:type="dxa"/></w:tblPr><w:tblGrid>'
           + f'<w:gridCol w:w="{col}"/>' * n + "</w:tblGrid>"]
    for r, row in enumerate(b.cells):
        if not row:
            continue
        head = r < header_rows(b)
        cells = []
        for c in range(n):
            text, merge = (row[c] if c < len(row) else ""), ""
            h, w = b.spans.get((r, c), (1, 1))
            if (r, c) in hidden:
                r0, c0, h0, w = hidden[(r, c)]
                if c != c0:
                    continue
                text, merge = "", "<w:vMerge/>"
            elif h > 1:
                merge = '<w:vMerge w:val="restart"/>'
            span = f'<w:gridSpan w:val="{w}"/>' if w > 1 else ""
            bold = "<w:rPr><w:b/></w:rPr>" if head else ""
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{col * w}" w:type="dxa"/>{span}{merge}</w:tcPr><w:p><w:pPr><w:spacing w:after="0"/></w:pPr>'
                         f'<w:r>{bold}<w:t xml:space="preserve">{x(text)}</w:t></w:r></w:p></w:tc>')
        out.append("<w:tr>" + ("<w:trPr><w:tblHeader/></w:trPr>" if head else "") + "".join(cells) + "</w:tr>")
    return "".join(out) + "</w:tbl>"


def word_picture(b: Block, p: Page, media: list[bytes], width: float, height: float) -> str:
    if not b.picture.startswith("data:"):
        return para(b.text) if b.text else ""
    media.append(base64.b64decode(b.picture.split(",", 1)[1]))
    k = len(media)
    x0, y0, x1, y1 = b.box
    w, h = max(1.0, x1 - x0) / p.dpi, max(1.0, y1 - y0) / p.dpi
    scale = min(1.0, width / w, height / h)
    cx, cy = int(w * scale * EMU), int(h * scale * EMU)
    alt = quoteattr(CONTROL.sub("", b.text or b.caption or "Picture"))
    return (f'<w:p><w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{k}" name="Picture {k}" descr={alt}/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/>'
            f'</wp:cNvGraphicFramePr><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{k}" name="image{k}.jpeg" descr={alt}/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="rIdImage{k}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr>'
            f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'</pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def docx(pages: list[Page], title: str, lang: str = "en") -> bytes:
    """A Word document: the title, headings by level, paragraphs, lists, tables, pictures with their alt text and captions,
    and a page break where each scanned page ends unless its text goes on."""
    size = (8.5, 11.0)
    if pages and all(5 <= v <= 17 for v in (pages[0].width / pages[0].dpi, pages[0].height / pages[0].dpi)):
        size = (pages[0].width / pages[0].dpi, pages[0].height / pages[0].dpi)
    width, height = size[0] - 2 * MARGIN, size[1] - 2 * MARGIN
    under = 1 if any(b.kind == "title" for p in pages for b in p.blocks) else 0
    body: list[str] = []
    media: list[bytes] = []
    for k, p in enumerate(pages):
        if k and not p.runs_on:
            body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
        body += [para(pieces_text(b), "PageFurniture") for b in p.blocks if b.kind == "head"]
        for item in grouped(p.blocks):
            if isinstance(item, tuple):
                body += [para(t, "ListParagraph") for t in item[1]]
            elif item.kind == "title":
                body.append(para(item.text, "Title"))
            elif item.kind == "h":
                body.append(para(item.text, f"Heading{min(6, max(1, item.tag - under))}"))
            elif item.kind == "table":
                if item.caption:
                    body.append(para(item.caption, "Caption"))
                body.append(word_table(item, int(width * TWIPS)))
            elif item.kind == "figure":
                parts = [word_picture(item, p, media, width, height)] + ([para(item.caption, "Caption")] if item.caption else [])
                body += parts[::-1] if item.above else parts
            else:
                body.append(para(pieces_text(item)))
        body += [para(pieces_text(b), "PageFurniture") for b in p.blocks if b.kind == "foot"]
    body = [b for b in body if b]
    if not body or body[-1].endswith("</w:tbl>"):
        body.append("<w:p/>")
    m = int(MARGIN * TWIPS)
    section = (f'<w:sectPr><w:pgSz w:w="{int(size[0] * TWIPS)}" w:h="{int(size[1] * TWIPS)}"/><w:pgMar w:top="{m}" w:right="{m}" '
               f'w:bottom="{m}" w:left="{m}" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    document = (XML + '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><w:body>' + "".join(body) + section
                + "</w:body></w:document>")
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    rels = (XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rIdStyles" Type="{rel}styles" Target="styles.xml"/>'
            + "".join(f'<Relationship Id="rIdImage{k}" Type="{rel}image" Target="media/image{k}.jpeg"/>' for k in range(1, len(media) + 1))
            + "</Relationships>")
    types = (XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/><Default Extension="jpeg" ContentType="image/jpeg"/>'
             '<Override PartName="/word/document.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
             '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
             '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>')
    package = (XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               f'<Relationship Id="rId1" Type="{rel}officeDocument" Target="word/document.xml"/>'
               '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
               'Target="docProps/core.xml"/></Relationships>')
    styles = DOCX_STYLES.replace("{lang}", x(lang)).replace("{headings}", heading_styles())
    return zipped([("[Content_Types].xml", types), ("_rels/.rels", package), ("docProps/core.xml", core(title, lang)),
                   ("word/document.xml", document), ("word/styles.xml", styles), ("word/_rels/document.xml.rels", rels)]
                  + [(f"word/media/image{k}.jpeg", data) for k, data in enumerate(media, 1)])


XLSX_STYLES = XML + """<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">{formats}
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="{count}"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1" applyAlignment="1"><alignment vertical="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>{styles}</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


def column_name(i: int) -> str:
    name = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def sheet(rows: list[list[str]], heads: int, shown: dict[str, int], wrap: int | None = None, spans: dict | None = None) -> str:
    width = max((len(r) for r in rows), default=0)
    widths = [min(60, max(8, 2 + max((len(r[c]) for r in rows if c < len(r)), default=0))) for c in range(width)]
    out = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, value in enumerate(row):
            ref = f"{column_name(c)}{r}"
            style = ' s="1"' if r <= heads else (' s="2"' if c == wrap else "")
            v = None if r <= heads else number(value)
            if v is not None:
                if v[1] != "General":
                    style = f' s="{shown.setdefault(v[1], 3 + len(shown))}"'
                cells.append(f'<c r="{ref}"{style}><v>{v[0]}</v></c>')
            elif value:
                cells.append(f'<c r="{ref}" t="inlineStr"{style}><is><t xml:space="preserve">{x(value)}</t></is></c>')
        out.append(f'<row r="{r}">' + "".join(cells) + "</row>")
    pane = f'<pane ySplit="{heads}" topLeftCell="A{heads + 1}" activePane="bottomLeft" state="frozen"/>' if heads and len(rows) > heads else ""
    cols = "".join(f'<col min="{c + 1}" max="{c + 1}" width="{w}" customWidth="1"/>' for c, w in enumerate(widths))
    merged = [f'<mergeCell ref="{column_name(c)}{r + 1}:{column_name(c + w - 1)}{r + h}"/>' for (r, c), (h, w) in sorted((spans or {}).items())]
    merges = f'<mergeCells count="{len(merged)}">' + "".join(merged) + "</mergeCells>" if merged else ""
    return (XML + '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0">'
            + pane + "</sheetView></sheetViews>" + (f"<cols>{cols}</cols>" if cols else "") + "<sheetData>" + "".join(out)
            + "</sheetData>" + merges + "</worksheet>")


def xlsx(pages: list[Page], title: str, lang: str = "en") -> bytes:
    """An Excel workbook: a sheet for each table (plain numbers as numbers), then one with every part of the text."""
    sheets: list[tuple[str, str]] = []
    shown: dict[str, int] = {}
    notes = [["Page", "Part", "Text"]]
    for p in pages:
        k = 0
        for b in p.blocks:
            if b.kind == "table" and any(b.cells):
                k += 1
                name = f"Page {p.number} table {k}"
                sheets.append((name, sheet([list(r) for r in b.cells], header_rows(b), shown, spans=b.spans)))
                notes.append([str(p.number), "table", f"{b.caption} (sheet {name})".strip()])
            elif b.kind == "figure":
                notes += [[str(p.number), kind, t.replace("\n", " ")] for kind, t in picture_text(b)]
            elif b.text:
                notes.append([str(p.number), PARTS.get(b.kind, b.kind), pieces_text(b).replace("\t", "  ")])
    sheets.append(("Text", sheet(notes, 1, shown, wrap=2)))
    codes_ = sorted(shown, key=shown.get)
    styles = XLSX_STYLES.replace("{count}", str(3 + len(codes_))).replace(
        "{formats}", f'<numFmts count="{len(codes_)}">' + "".join(f'<numFmt numFmtId="{164 + i}" formatCode={quoteattr(c)}/>'
                                                                 for i, c in enumerate(codes_)) + "</numFmts>" if codes_ else "").replace(
        "{styles}", "".join(f'<xf numFmtId="{164 + i}" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
                            for i in range(len(codes_))))
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    names = [re.sub(r"[\[\]:*?/\\]", " ", n)[:31] for n, _ in sheets]
    workbook = (XML + '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                + "".join(f'<sheet name={quoteattr(n)} sheetId="{k}" r:id="rId{k}"/>' for k, n in enumerate(names, 1))
                + "</sheets></workbook>")
    rels = (XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{k}" Type="{rel}worksheet" Target="worksheets/sheet{k}.xml"/>' for k in range(1, len(sheets) + 1))
            + f'<Relationship Id="rIdStyles" Type="{rel}styles" Target="styles.xml"/></Relationships>')
    types = (XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
             '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
             + "".join(f'<Override PartName="/xl/worksheets/sheet{k}.xml" '
                       'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for k in range(1, len(sheets) + 1))
             + '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>')
    package = (XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               f'<Relationship Id="rId1" Type="{rel}officeDocument" Target="xl/workbook.xml"/>'
               '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
               'Target="docProps/core.xml"/></Relationships>')
    return zipped([("[Content_Types].xml", types), ("_rels/.rels", package), ("docProps/core.xml", core(title, lang)),
                   ("xl/workbook.xml", workbook), ("xl/_rels/workbook.xml.rels", rels), ("xl/styles.xml", styles)]
                  + [(f"xl/worksheets/sheet{k}.xml", data) for k, (_, data) in enumerate(sheets, 1)])


def pdf_picture(image: Image.Image) -> tuple[str, bytes, int, int]:
    """A page picture as it goes into the PDF: black and white pages packed and deflated, others as JPEG."""
    if image.mode == "1":
        return "flate", zlib.compress(image.tobytes(), 9), image.width, image.height
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    if image.mode == "RGB":
        small = np.asarray(image.reduce(8) if min(image.size) >= 64 else image, np.int16)
        if np.abs(small - small.mean(axis=2, keepdims=True)).max() < 8:
            image = image.convert("L")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=JPEG_QUALITY)
    return ("gray" if image.mode == "L" else "rgb"), buffer.getvalue(), image.width, image.height


def glyphless() -> bytes:
    """A TrueType font whose glyphs draw nothing, for text that is there to be found and copied but not seen."""
    tables = {
        b"cmap": struct.pack(">HHHHI", 0, 1, 3, 1, 12) + struct.pack(">12H", 4, 24, 0, 2, 2, 0, 0, 0xFFFF, 0, 0xFFFF, 1, 0),
        b"glyf": b"",
        b"head": struct.pack(">IIIIHHqqhhhhHHhhh", 0x10000, 0x10000, 0, 0x5F0F3CF5, 0x000B, 1000, 0, 0, 0, 0, 500, 1000, 0, 3, 2, 0, 0),
        b"hhea": struct.pack(">IhhhH11hH", 0x10000, 1000, 0, 0, 500, 0, 0, 500, 1, 0, 0, 0, 0, 0, 0, 0, 2),
        b"hmtx": struct.pack(">HhHh", 500, 0, 500, 0),
        b"loca": struct.pack(">3H", 0, 0, 0),
        b"maxp": struct.pack(">I14H", 0x10000, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0),
    }

    def checksum(data: bytes) -> int:
        data += b"\0" * (-len(data) % 4)
        return sum(struct.unpack(f">{len(data) // 4}I", data)) & 0xFFFFFFFF

    n = len(tables)
    power = 1 << (n.bit_length() - 1)
    out = bytearray(struct.pack(">IHHHH", 0x10000, n, power * 16, power.bit_length() - 1, n * 16 - power * 16))
    offset, body, head = 12 + 16 * n, b"", 0
    for tag in sorted(tables):
        data = tables[tag]
        if tag == b"head":
            head = offset + len(body)
        out += struct.pack(">4sIII", tag, checksum(data), offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    out += body
    out[head + 8:head + 12] = struct.pack(">I", (0xB1B0AFBA - checksum(bytes(out))) & 0xFFFFFFFF)
    return bytes(out)


def to_unicode() -> bytes:
    ranges = [f"<{h:02X}00> <{h:02X}FF> <{h:02X}00>" for h in range(256) if not 0xD8 <= h <= 0xDF]
    parts = [f"{len(ranges[i:i + 100])} beginbfrange\n" + "\n".join(ranges[i:i + 100]) + "\nendbfrange" for i in range(0, len(ranges), 100)]
    return ("/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) "
            "/Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <FFFF>\n"
            "endcodespacerange\n" + "\n".join(parts) + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n").encode("ascii")


def codes(text: str) -> str:
    return "".join(f"{o if o < 0x10000 and not 0xD800 <= o < 0xE000 else 0xFFFD:04X}" for o in map(ord, CONTROL.sub("", text)))


def pdf_string(text: str) -> bytes:
    return b"<FEFF" + CONTROL.sub("", text).encode("utf-16-be").hex().upper().encode("ascii") + b">"


def stream(data: bytes, extra: bytes = b"") -> bytes:
    packed = zlib.compress(data, 9)
    return b"<< /Length %d /Filter /FlateDecode %s>>\nstream\n" % (len(packed), extra) + packed + b"\nendstream"


def page_text(p: Page, k: float, height: float) -> bytes:
    ops = ["BT", "3 Tr"]
    for line in p.lines + (p.count.lines if p.count else []):
        words = [w for w in line.words if w.text.strip()] or ([line] if line.text.strip() else [])
        for i, w in enumerate(words):
            x0, y0, x1, y1 = w.box
            size = max(1.0, (y1 - y0) * k)
            scale = 100 * max(1.0, x1 - x0) * k / (0.5 * size * max(1, len(w.text)))
            word = w.text + (" " if i < len(words) - 1 else "")
            ops.append(f"/F0 {size:.2f} Tf {scale:.2f} Tz 1 0 0 1 {x0 * k:.2f} {height - y1 * k:.2f} Tm <{codes(word)}> Tj")
    ops.append("ET")
    return "\n".join(ops).encode("ascii")


def pdf(pages: list[Page], title: str, lang: str = "en") -> bytes:
    """A searchable PDF: each page's picture with the text read from it laid invisibly over the words, and bookmarks
    for the title and headings."""
    from samocr import __version__

    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog, tree = add(b""), add(b"")
    data = glyphless()
    descriptor = add(b"<< /Type /FontDescriptor /FontName /GlyphLessFont /Flags 5 /FontBBox [0 0 500 1000] /ItalicAngle 0 /Ascent 1000 "
                     b"/Descent 0 /CapHeight 1000 /StemV 80 /FontFile2 %d 0 R >>" % add(stream(data, b"/Length1 %d " % len(data))))
    cid = add(b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /GlyphLessFont /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
              b"/Supplement 0 >> /FontDescriptor %d 0 R /DW 500 /CIDToGIDMap %d 0 R >>" % (descriptor, add(stream(b"\x00\x01" * 65536))))
    font = add(b"<< /Type /Font /Subtype /Type0 /BaseFont /GlyphLessFont /Encoding /Identity-H /DescendantFonts [%d 0 R] "
               b"/ToUnicode %d 0 R >>" % (cid, add(stream(to_unicode()))))
    kids, marks = [], []
    for p in pages:
        k = 72 / p.dpi
        width, height = p.width * k, p.height * k
        draw, resources = b"", b""
        if p.picture is not None:
            kind, picture, w, h = p.picture
            space = b"/DeviceRGB" if kind == "rgb" else b"/DeviceGray"
            bits, filter_ = (1, b"/FlateDecode") if kind == "flate" else (8, b"/DCTDecode")
            image = add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace %s /BitsPerComponent %d /Filter %s "
                        b"/Length %d >>\nstream\n" % (w, h, space, bits, filter_, len(picture)) + picture + b"\nendstream")
            draw = b"q %.2f 0 0 %.2f 0 0 cm /Im0 Do Q\n" % (width, height)
            resources = b"/XObject << /Im0 %d 0 R >> " % image
        contents = add(stream(draw + page_text(p, k, height)))
        page = add(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.2f %.2f] /Resources << %s/Font << /F0 %d 0 R >> >> /Contents %d 0 R >>"
                   % (tree, width, height, resources, font, contents))
        kids.append(page)
        marks += [(b.tag or 1, b.text, page, height - b.box[1] * k) for b in p.blocks if b.kind in ("title", "h") and b.text]
    objects[tree - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % n for n in kids), len(kids))
    extra = b""
    if marks:
        extra = b" /Outlines %d 0 R /PageMode /UseOutlines" % outlines(marks, objects, add)
    info = add(b"<< /Title %s /Producer %s >>" % (pdf_string(title), pdf_string(f"SamOCR {__version__}")))
    objects[catalog - 1] = (b"<< /Type /Catalog /Pages %d 0 R /Lang %s /ViewerPreferences << /DisplayDocTitle true >>%s >>"
                            % (tree, pdf_string(lang), extra))
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    ident = hashlib.md5(bytes(out)).hexdigest().encode("ascii")
    out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R /ID [<%s> <%s>] >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, catalog, info, ident, ident, start)
    return bytes(out)


def outlines(marks: list[tuple[int, str, int, float]], objects: list[bytes], add) -> int:
    root: dict = {"children": []}
    stack = [(0, root)]
    for level, title, page, top in marks:
        while stack[-1][0] >= level:
            stack.pop()
        node = {"title": title, "page": page, "top": top, "children": []}
        stack[-1][1]["children"].append(node)
        stack.append((level, node))

    def write(node: dict, number: int) -> int:
        kids = node["children"]
        numbers = [add(b"") for _ in kids]
        total = len(kids)
        for i, (kid, n) in enumerate(zip(kids, numbers)):
            below = write(kid, n)
            total += below
            body = b"<< /Title %s /Parent %d 0 R" % (pdf_string(kid["title"]), number)
            if i:
                body += b" /Prev %d 0 R" % numbers[i - 1]
            if i < len(kids) - 1:
                body += b" /Next %d 0 R" % numbers[i + 1]
            if kid["children"]:
                body += b" /First %d 0 R /Last %d 0 R /Count %d" % (kid["first"], kid["last"], below)
            objects[n - 1] = body + b" /Dest [%d 0 R /XYZ 0 %.2f null] >>" % (kid["page"], kid["top"])
        if numbers:
            node["first"], node["last"] = numbers[0], numbers[-1]
        return total

    top = add(b"")
    count = write(root, top)
    objects[top - 1] = b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>" % (root["first"], root["last"], count)
    return top


WRITERS = {"pdf": pdf, "docx": docx, "xlsx": xlsx}


def convert(ocr: OCR, path: str | Path, to: tuple[str, ...] | list[str] = ("html",), dpi: float | None = None,
            pages: list[int] | None = None, cores: int | None = None, lang: str | None = None, roles=None) -> dict[str, str | bytes]:
    """Read an image file or PDF once and write it in each format of `to` (see FORMATS)."""
    return written(ocr, read_pages(ocr, path, dpi, pages, cores, roles, keep=kept(to)), to, Path(path).stem, lang)


def convert_files(ocr: OCR, paths: list[str | Path], to: tuple[str, ...] | list[str] = ("html",), dpi: float | None = None,
                  pages: list[int] | None = None, cores: int | None = None, lang: str | None = None) -> Iterator[dict[str, str | bytes]]:
    """What `convert` gives for each of several files, one after the other; with `cores`, that many pages of all the files are read and
    laid out at the same time."""
    from samocr.at_once import documents_at_once

    keep, numbers, failed = kept(to), [], None
    for path in paths if cores and cores > 1 else []:
        try:
            numbers.append(asked_pages(Path(path), pages))
        except Exception as error:  # the files before it are written first
            failed = error
            break
    if sum(map(len, numbers)) < 2:
        for path in paths:
            yield convert(ocr, path, to, dpi, pages, cores, lang)
        return
    for path, read in zip(paths, documents_at_once(ocr, paths[:len(numbers)], dpi, numbers, cores, True, keep)):
        yield written(ocr, read, to, Path(path).stem, lang)
    if failed:
        raise failed


def kept(to: tuple[str, ...] | list[str]) -> Callable[[Image.Image], object] | None:
    """What a page must keep of its picture for the formats of `to`."""
    unknown = [f for f in to if f not in FORMATS]
    if unknown:
        raise ValueError(f"unknown format: {', '.join(unknown)} (choose from {', '.join(FORMATS)})")
    return pdf_picture if "pdf" in to else None


def written(ocr: OCR, read: list[Page], to: tuple[str, ...] | list[str], name: str, lang: str | None = None) -> dict[str, str | bytes]:
    """The pages of a document in each format of `to`; a document without a title of its own is called `name`."""
    title = arrange([(p.number, p.blocks) for p in read], name)
    language, words = page_words(ocr, [line for p in read for line in p.lines])
    lang = lang or language
    whole, on = mended([p.blocks for p in read], words, [p.over for p in read])
    flowing = [replace(p, blocks=blocks, runs_on=k in on) for k, (p, blocks) in enumerate(zip(read, whole))]
    out: dict[str, str | bytes] = {}
    for kind in to:
        if kind == "html":
            out[kind] = page_html([(p.number, p.blocks) for p in flowing], title, lang)
        elif kind == "md":
            out[kind] = markdown(flowing, title)
        elif kind == "json":
            out[kind] = json_doc(flowing, title, lang)
        elif kind == "txt":
            out[kind] = text(read, title)
        else:
            out[kind] = WRITERS[kind](read if kind == "pdf" else flowing, title, lang)
    return out
