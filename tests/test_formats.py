import io
import xml.etree.ElementTree as ET
import zipfile

import pypdfium2 as pdfium
from PIL import Image, ImageFont

from samocr import formats as F
from samocr.html import Block, Page, data_uri
from samocr.pipeline import Line, Word

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def line(text, x0, y0, x1, y1):
    words, x = [], x0
    step = (x1 - x0) / max(1, len(text.split()))
    for w in text.split():
        words.append(Word(w, (x, y0, x + step - 10, y1), 0.99))
        x += step
    return Line(text, (x0, y0, x1, y1), 0.99, words=words)


def pages():
    title = line("Annual Report", 100, 80, 500, 130)
    head = line("1. Results", 100, 160, 300, 190)
    body = line("Sales rose in every region.", 100, 210, 700, 235)
    item = line("• First point", 120, 250, 400, 275)
    picture = Image.new("RGB", (120, 80), "red")
    blocks = [Block("title", [title], title.box, title.text, tag=1), Block("h", [head], head.box, head.text, tag=2),
              Block("p", [body], body.box, body.text), Block("li", [item], item.box, item.text),
              Block("table", [], (100, 300, 700, 400), cells=[["Region", "Sales"], ["North", "1,234"], ["Code", "007"], ["Tax", "$3.50"]], header=True),
              Block("figure", [], (100, 450, 220, 530), "A red square", picture=data_uri(picture, (0, 0, 120, 80)), caption="Figure 1")]
    page = Image.new("L", (850, 1100), 255)
    return [Page(1, blocks, [title, head, body, item], 850, 1100, 100.0, F.pdf_picture(page))]


def test_amounts_become_numbers_with_their_look():
    assert F.number("1,234") == (1234, "#,##0") and F.number("(12.5)") == (-12.5, "0.0") and F.number("42") == (42, "General")
    assert F.number("-$3.50") == (-3.5, "$#,##0.00") and F.number("12.5%") == (0.125, "0.0%") and F.number("\u20ac5") == (5, '"\u20ac"#,##0')
    assert F.number("007") is None and F.number("1,23") is None and F.number("12 kg") is None and F.number("$") is None


def test_markdown_keeps_the_structure():
    md = F.markdown(pages(), "Annual Report")
    assert "# Annual Report" in md and "## 1. Results" in md and "- First point" in md
    assert "| Region | Sales |" in md and "![A red square](data:image/jpeg;base64," in md


def test_word_document_has_styles_tables_and_pictures():
    z = zipfile.ZipFile(io.BytesIO(F.docx(pages(), "Annual Report")))
    for name in z.namelist():
        if name.endswith(".xml") or name.endswith(".rels"):
            ET.fromstring(z.read(name))
    doc = ET.fromstring(z.read("word/document.xml"))
    styles = [e.get(W + "val") for e in doc.iter(W + "pStyle")]
    assert styles[:2] == ["Title", "Heading1"] and "ListParagraph" in styles and "Caption" in styles
    assert len(list(doc.iter(W + "tr"))) == 4 and "word/media/image1.jpeg" in z.namelist()


def test_workbook_has_a_sheet_per_table_and_numbers():
    z = zipfile.ZipFile(io.BytesIO(F.xlsx(pages(), "Annual Report")))
    for name in z.namelist():
        ET.fromstring(z.read(name))
    names = [e.get("name") for e in ET.fromstring(z.read("xl/workbook.xml")).iter() if e.get("name")]
    assert names == ["Page 1 table 1", "Text"]
    first = z.read("xl/worksheets/sheet1.xml").decode()
    assert "<v>1234</v>" in first and ">007<" in first and 's="1"' in first and "<v>3.5</v>" in first
    assert 'formatCode="$#,##0.00"' in z.read("xl/styles.xml").decode()


def test_pdf_is_searchable_with_bookmarks():
    doc = pdfium.PdfDocument(F.pdf(pages(), "Annual Report"))
    assert len(doc) == 1 and [round(v) for v in doc[0].get_size()] == [612, 792]
    text = doc[0].get_textpage().get_text_range()
    assert "Annual" in text and "Sales rose in every region." in text.replace("\r\n", " ")
    assert [b.get_title() for b in doc.get_toc()] == ["Annual Report", "1. Results"]


def test_the_glyphless_font_loads():
    ImageFont.truetype(io.BytesIO(F.glyphless()), 12)


def merged_pages():
    table = Block("table", [], (100, 300, 700, 400), cells=[["Name", "Scores", ""], ["Ann", "12", "15"], ["Bo", "9", "11"]],
                  header=True, spans={(0, 1): (1, 2)})
    side = Block("table", [], (100, 450, 700, 550), cells=[["Term", "A"], ["", "B"]], spans={(0, 0): (2, 1)})
    return [Page(1, [table, side], [], 850, 1100, 100.0)]


def test_merged_cells_reach_word_and_excel():
    doc = ET.fromstring(zipfile.ZipFile(io.BytesIO(F.docx(merged_pages(), "t"))).read("word/document.xml"))
    first, second = list(doc.iter(W + "tbl"))
    assert [len(list(tr.iter(W + "tc"))) for tr in first.iter(W + "tr")] == [2, 3, 3]
    assert [e.get(W + "val") for e in first.iter(W + "gridSpan")] == ["2"]
    assert [e.get(W + "val") for e in second.iter(W + "vMerge")] == ["restart", None]
    z = zipfile.ZipFile(io.BytesIO(F.xlsx(merged_pages(), "t")))
    refs = [[e.get("ref") for e in ET.fromstring(z.read(f"xl/worksheets/sheet{k}.xml")).iter() if e.tag.endswith("mergeCell")] for k in (1, 2)]
    assert refs == [["B1:C1"], ["A1:A2"]]


def test_rows_under_a_tall_header_cell_are_header_rows():
    table = Block("table", [], (0, 0, 9, 9), cells=[["Subject", "Scores", ""], ["", "Fall", "Spring"], ["Math", "88", "94"]],
                  header=True, spans={(0, 0): (2, 1), (0, 1): (1, 2)})
    page = Page(1, [table], [], 850, 1100, 100.0)
    html = F.page_html([(1, [table])], "t", "en")
    assert html.count("<th scope=") == 4 and "<td>Math</td>" in html
    assert '<colgroup span="1"></colgroup><colgroup span="2"></colgroup><thead>' in html and '<th scope="colgroup" colspan="2">Scores</th>' in html
    sheet = zipfile.ZipFile(io.BytesIO(F.xlsx([page], "t"))).read("xl/worksheets/sheet1.xml").decode()
    assert 'ySplit="2"' in sheet and "<v>88</v>" in sheet


def test_a_caption_above_its_picture_stays_above():
    found = pages()
    for above in (False, True):
        found[0].blocks[-1].above = above
        text = F.markdown(found, "t")
        assert (text.index("*Figure 1*") < text.index("![")) == above
        xml = zipfile.ZipFile(io.BytesIO(F.docx(found, "t"))).read("word/document.xml").decode("utf-8")
        assert (xml.index("Figure 1") < xml.index("<w:drawing")) == above


def test_words_inside_a_picture_stay_in_plain_text_and_in_the_workbook():
    found = pages()
    assert "A red square\nFigure 1" in F.text(found, "t")
    found[0].blocks[-1].above, found[0].blocks[-1].lines = True, [line("Sales", 110, 460, 160, 480), line("2024", 110, 500, 160, 520)]
    assert "Figure 1\nSales\n2024" in F.text(found, "t")
    book = zipfile.ZipFile(io.BytesIO(F.xlsx(found, "t")))
    words = "".join(book.read(name).decode("utf-8") for name in book.namelist() if "sheet" in name or "shared" in name.lower())
    assert "Sales 2024" in words and "Figure 1" in words


def test_json_keeps_parts_in_order_with_boxes_cells_and_pictures():
    import json

    doc = json.loads(F.json_doc(pages(), "Annual Report", "en"))
    assert doc["title"] == "Annual Report" and doc["language"] == "en"
    page = doc["pages"][0]
    assert (page["number"], page["width"], page["height"], page["dpi"]) == (1, 850, 1100, 100.0)
    kinds = [b["type"] for b in page["blocks"]]
    assert kinds == ["title", "heading", "paragraph", "list item", "table", "picture"]
    title, head, body, item, table, figure = page["blocks"]
    assert title["level"] == 1 and head["level"] == 2 and head["text"] == "1. Results"
    assert body["box"] == [100, 210, 700, 235] and body["lines"][0]["words"][0]["text"] == "Sales"
    assert table["cells"][1] == ["North", "1,234"] and table["header_rows"] == 1 and table["merged"] == []
    assert figure["caption"] == "Figure 1" and figure["image"].startswith("data:image/") and figure["text"] == "A red square"


def test_json_is_one_of_the_formats():
    assert "json" in F.FORMATS and F.kept(["json"]) is None
