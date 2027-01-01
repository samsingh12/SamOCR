"""Web pages from scans: headings, paragraphs, lists, tables, pictures and tick boxes, laid out from the lines SamOCR reads."""
from __future__ import annotations

from collections import Counter

import base64
import copy
import html
import io
import re
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageOps

from samocr.detector import Box, components
from samocr.flow import frames, page_order
from samocr.grid import Grid, cells as grid_cells, filled as grid_filled, grids, inside as grid_inside, odd_shaped, rules, with_bands, with_heading
from samocr.line_net import REACH, alike, load as load_lines, tell
from samocr.order_net import amount_rows, ends, tell as tell_order, told_order
from samocr.line_numbers import Count, counted, of_document, without_ink
from samocr.models import cache_dir, fetch, manifest, model_dir
from samocr.order import reading_order
from samocr.page_breaks import as_row, joined, letterheads, mended, without_ends
from samocr.pipeline import ONE_PAGE_FINDER, OCR, PAGE_LENGTH, PDF_DPI, Line, corners, image_dpi, page_numbers, threads, turn, turn_back
from samocr.roles import NAMES, Roles, own_blocks, own_boxes, own_tables, share, shares
from samocr.seams import Over, Side, look_over
from samocr.table_marks import only_dots, regions, with_dashes
from samocr.table_text import decimal_points, ink_dashes
from samocr.number_columns import split_figures, stray_columns, tight_figures
from samocr.table_heads import body_unspan, heading_gaps, label_rows, tidy_body, head_count, join_heads, lone_titles, reach_down, stub_down, thin_label_column, units_rows
from samocr.table_net import grid_look, load as load_tables, second_look, section_chances, structure, table_lines, tables_among, visual_lines
from samocr.typewriter import BLANK, typed
from samocr.way_up import laid_line, lies

BULLETED = re.compile(r"[•▪◦●○■►▸‣⁃∙]\s*\w")
BULLET = re.compile(r"^(?:[•·▪◦●○■►▸‣⁃∙*–—-]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?(?:i{1,3}|iv|vi{0,3}|ix|x)[.)])\s+\S")
ORDERED = re.compile(r"^\(?(?:\d{1,3}|[a-zA-Z]|i{1,3}|iv|vi{0,3}|ix|x)[.)]\s")
NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,4}\.?|[A-Z]\.(?:\d{1,2}\.?)*|[IVX]{1,5}\.|"
                      r"(?i:chapter|section|part|appendix|annex|article|unit|lesson)\s+[\dA-Z]{1,4}[.:]?)\s+\S")
LABEL = (r"(?i:figure|fig\.|fig(?=\s*\d)|table|chart|exhibit|diagram|map|photo|plate|graph)\s*"
         r"\(?(?:[A-Z]?\d{1,3}[A-Za-z]?|[A-Z])(?:[.\-–]\d{1,3}[A-Za-z]?)*\)?")
CAPTION = re.compile(rf"^{LABEL}\s*[.:\-–—]?(?:\s|$)")
TAGGED = re.compile(r"\[\s*(?i:figure|fig\.?|table|chemical formula|formula)\s*\d{1,3}[A-Za-z]?\s*\]")  # the label of a picture in a patent, on a line of its own
TITLE_ROW = re.compile(r"^(?i:table)\s*(?:[A-Z]?\d{1,3}|[IVXL]{1,6}|[A-Z])(?:[.\-–]\d{1,3})*(?:\s*[-–—(]?\s*(?i:continued|cont\.?)\)?)?\s*[.:\-–—]?(?:\s|$)")
SPEAKS = re.compile(rf"^{LABEL}\s+[a-z]")  # "Figure 3 shows": a sentence about a picture, no caption
MARKED = re.compile(r"^([-–—*+.·])(?=[^\W\d_]{2})")  # a list's mark right before the first word, as on a typewriter's page
BULLET_SIGNS = {"•", "·", ".", "-", "*", "o", "▪", "◦", "●", "■", "–", "►", "▸", "○"}
SECTION = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,4}|[A-Z](?:\.\d{1,2})+|[IVX]{1,5}\.)\s+[A-Z]")
LEADER = re.compile(r"[.…·․‥_]{4,}|[.…·․‥_](?:\s?[.…·․‥_]){3,}")
NOTE = re.compile(r"(?:sources?|notes?|data sources?)\s*[:.]|[*†‡§¶]+\s*\w", re.I)
TERMS = re.compile(r"(?i:abbreviations?)\s*[:.]|https?:|(?i:doi)[:.]|[A-Z][\w/%-]{0,7}\s?=\s?[A-Za-z]|[A-Z][A-Za-z/-]{0,6}, [a-z][\w ,()-]+;")
DASHES = {"-", "–", "—", "―", "--"}
SIGNS = {"$", "€", "£", "¥", "%"}
NIL = re.compile(r"^[($]*\s*[-–—―#]+\s*%?\)?$")  # a table's "nothing here": "—", "—%", "$ —", "#%"
DASH_ROW = 1  # pieces a row needs before its "nothing here" pieces are kept
NO_DOLLAR = re.compile(r"(?:([58])|[Ss§])[.,]? (?=\(?\d[\d,]*(?:\.\d+)?\)?%?$|[-–—]$)")
SURELY_DOLLAR = re.compile(r"(?<![\w.,])5[.,]? (?=\d{1,3}(?:,\d{3})+(?:\.\d+)?$|\d+\.\d+$)")
SPACED = re.compile(r"(?<![\d,.])(\d{1,3})(?: \d{3})+(?:[.,]\d+)?(?![\d,])")  # amounts with a space for the thousands mark
SIGN_CELLS, SIGN_GAP = 1, 0.8  # (2026-12-27) a currency word or DR/CR cut off from its amount into a cell of its own, and the first group of
# an amount with spaces for thousands, go back into the amount's cell when they stand a word space from it (this share of a text height)
CURRENCY_WORD = re.compile(r"[-(]?(?:Rs\.?|INR|USD|EUR|GBP|AUD|CAD|CHF|SGD|HKD|R\$|S\$)", re.I)
DEBIT_MARK = re.compile(r"(?:DR|CR|Dr|Cr)\.?")
TWO_AMOUNTS = 1  # (2026-12-30) a body cell holding two amounts with cents ("4,057.66 20,593.12"), the line finder having joined two
# columns, is split into its empty right neighbour (or a new last column); a DR or CR read at the start of the next amount goes back
AMOUNT_CENTS = r"[-(]?(?:(?:Rs\.?|INR|USD|EUR|GBP|R\$|[$€£¥])\s?)?-?\d{1,3}(?:[ ,.]\d{3})*[.,]\d{2}\)?(?:\s?(?:CR|DR|Cr|Dr)\.?)?"
TWO_IN_CELL = re.compile(rf"({AMOUNT_CENTS})\s+({AMOUNT_CENTS})")
MONEY_LOOK = re.compile(r"\d[ ,.]\d{3}[.,]\d{2}|(?:CR|DR|Cr|Dr)\.?$|^[-(]?(?:Rs|INR|USD|EUR|GBP|R\$|[$€£¥])")  # a thousands mark, a mark or a currency
MARK_FIRST = re.compile(rf"(DR|CR|Dr|Cr)\.?\s+({AMOUNT_CENTS})")
FIRST_GROUP = re.compile(r"[-(]?(?:(?:Rs\.?|[$€£¥])\s?)?\d{1,3}")
NEXT_GROUPS = re.compile(r"\d{3}(?: \d{3})*(?:[.,]\d+)?\)?(?:\s?(?:DR|CR|Dr|Cr))?")
HEAD_SPANS = 1  # (2026-12-27) a lone title over the value columns spreads over them; the top-left cell runs down all header rows
NUMBERED_ROWS = 1
BARE_NUMBER = re.compile(r"\d{1,2}")
LINE_NUMBERS = 1  # (2026-12-28) the numbers that count the lines of a draft, a bill or a court paper are left out of the text
SPACED_TABLES = 1  # (2026-12-27) a table whose amounts have spaces for thousands keeps its 5s and 8s: "5 934.82" is five thousand
MOVE_DOLLARS = True
UNITS_ROWS = True
BODY_UNSPAN = 3
NUMBER_COLUMNS = False
STRAY_COLUMNS = True
HEADING_GAPS = 1
LABEL_ROWS = 1
TIDY_BODY = 1
TIGHT_FIGURES = 1
THIN_LABELS = True
DECIMAL_POINTS = True
INK_DASHES = True
TRAILING_DOLLAR = re.compile(r"(.*\d.*?)\s+\$")
AMOUNT_START = re.compile(r"[\d(.\-–—]")
CLAUSE_NUMBER = re.compile(r"\d{1,2}(\.\d{1,2})+\.?|(\d{1,2}|[a-z]|[ivx]{1,4})[.)]|\((\d{1,2}|[a-z]|[ivx]{1,4})\)|[•▪●○◦–-]")
NUMBER_ONLY = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,4}\.?|[A-Z]\.|[IVX]{1,5}\.)")
MARKER = re.compile(r"^\(?(\d{1,2}|[a-zA-Z]|[ivx]{2,4}|[IVX]{2,4})([.)])\s+\S")
ROMANS = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii")
SEQUENCE_REACH = 15
NAMES_FROM = 3
GOES_ON = re.compile(r"(?:-|\b(?:an?|the|of|and|or|in|on|to|for|with|by|at|from|as|is|was|de|la|le|les|des|du|et|und|der|die|das|von|zu|mit|y|el|los|las|del|en))\s*$")
HEAD_NUMBER = re.compile(r"(?:\d{1,2}(?:\.\d{1,2}){0,4}|[A-Z]|[IVX]{1,5})[.:)]?")
SIDE_NUMBER = re.compile(r"[\[(]?\s*(?:\d{1,3}(?:\.\d{1,2}){0,4}|[A-Za-z]|[IVXivx]{1,5})\s*[\])]?[.:]?")
SIDE_FAR = 7.5  # a heading's number stands at most so many line heights to the left of its title
FOLIO = re.compile(r"^(?i:page\s*)?(?:[A-Z]{1,2}[-–—])?(?:\d{1,4}|[ivxlc]{1,7}|[IVXLC]{1,7})(?:\s*(?i:of|/)\s*\d{1,4})?$"
                   r"|^[-–—]+\s*(?:\d{1,4}|[ivxlc]{1,7})\s*[-–—]+$")

JOIN = 0.7
SAME_SIZE = 1.3
STRETCH = (2.6, 1.0)
GROUND = (30, 0.004)
HEADING = 1.2
BOLD = 1.3
LOOK = 1.35
BIG_REPEAT = 1.3
WEIGHT_CHANGE = 1.35
MEASURE_HEIGHT = 60
TITLE = 1.6
EDGE = 0.07
FOLIO_EDGE = 0.12
GRID = 320
PICTURE_AREA = 0.012
PICTURE_SIDE = 0.03
PICTURE_INK = 0.15
PICTURE_TEXT = 0.3
TOLD = (0.25, 0.5, 0.6, 0.003)  # a picture whose points tell their own box: their chance, the mean of it, how much of the box they fill, its share of the page
SMALL = (0.7, 0.001, 0.3)  # an icon or a logo, smaller than that: the mean of its points' chance, its share of the page, the most of it that words may cover
ICON_REACH = 4.0  # text heights between an icon and the text it stands beside
EQUATION = 0.1, 0.3, 0.4  # pieces of an equation stand on one height where they share more than this of the lower one's; they may overlap by so many text heights sideways, and one over the other
BAND_LEAN, BAND_SHADE, BAND_RULE = 0.02, 8, 0.03  # tinted rows of a table: how far they may lean, how much their shades differ, upright rules between them
PICTURE_CORE, PICTURE_CORE_CELLS, PICTURE_SEEN, PICTURE_LEAST = 0.95, 6, 0.8, 0.004  # the page finder's picture: how sure at its heart and to its edge, share of the page
PAPER_DARKER = (45, 20)  # on grey paper ink is darker than the empty page by this much: a mark, a tinted ground
STREAK_TEXT, STREAK_LINES, STREAK_RANGE, STREAK_SHARE = 1, 3, 12, 0.03  # (2026-12-27) text lines (this many) on paper with grey
# streaks down it are no picture: streaks that differ by this much over the box, ground even but for this share once they are taken off
STREAK_INK = 90  # a column this much darker than the box's others is a drawn line (with a soft edge beside it), not a streak
PAGE_COLUMNS: list = [None, None]
CHART_AREA = 0.03
SIDE_TABLE, SIDE_ROWS = 0.7, (3, 0.4)  # a drawn table without its outer line: its share in the page finder's table; rows of text beside it, and as a share of its own
LABEL_REACH = 2.5
TABLE_NET_MEMBER = 0.5
SECTION_ROW = 0.95
TABLE_NET_EMPTY = 0.1
TABLES_FILE = "tables.pt"
GRID_UNSURE = 0.3
GRID_UNSURE_ROWS = 2
GRID_PICTURE = 0.95  # on 2,155 pages the page finder gave 36 charts with grid lines 0.96 or more, blank forms 0.63 to 0.95
GRID_FILLED = 0.5
FORM_TABLES = 1  # a drawn grid with a filled heading row is a table, also where most rows are still empty and the page finder sees a picture
SURE_PICTURE = 0.8  # where the page finder is this sure of a picture, words in it do not make a text box of it
PICTURE_WORDS = 200  # but this many words on level ground are a page of text, however sure it is
RECEIPT_ROWS = 3  # so many rows that end in an amount make a receipt of a picture with most words of the page
TABLE_ROWS = 3
AREA_TABLE = 0.5
LEVEL_FROM = 0.0015
LEAN_STEP = 0.0025
LEAN_STEPS = 8
LEAN_GAIN = 1.03
APART_NEAR = 6.0
APART_REACH = 3.0
APART_SIDE = 1.0
APART_TRUST = 0.5
APART_OTHER = 0.7
APART_LEAST = 0.3
GRID_PART = 0.7
CROWN_GAP = 0.8
LABELLED = 0.8
LABEL_LENGTH = 60
FAINT_OUTSIDE = 0.05
FAINT_APART = 0.1
FAINT_PIECES = 0.2  # where the firm lines alone draw only parts of the grid
FIRM_WHOLE = 0.8
WORD_SPACE = 0.5
NUMBERED_SURE = 0.85
LEFT_PICTURE = 0.3
COLUMN_COVER = 0.25
COLUMN_COVER_ROWS = 5
LEADER_SURE = 0.9
ROW_UNDER, ROW_LEVEL = 2.0, 0.3  # text heights: how close under a table its last row stands, how well its pieces line up with the columns
NOTE_SIGN = re.compile(r"\W*\w{0,3}\W*")
LEADER_GAP = 2.0  # text heights: dots that stand this far from the word before them lead to a number
EDGE_SHARE = 0.15
TABLE_NO_PICTURE = 0.5
CELL_WORDS = 6
ONE_COLUMN_WORDS = 12
CAPTION_GAP = 3.0
PICTURE_WIDTH = 1200
CUT_LOOK = 0.01, 0.02, 60, 10  # a picture is cut out with the ink that goes on so far outside its box (share of the page's longer side): where so much of an edge is this much darker than the paper, or all of it this much darker than the lightest place beside it, as a pale frame
CUT_MARGIN = 4  # points of paper round it, where no text stands
LABEL_SURE = 0.5, 0.8  # a line beside a picture is a label of it, such as a number on a chart's axis, from this chance of being part of a picture
LABEL_SEEN = 0.3  # and where the page finder sees a picture too, at least so surely
LABEL_BOX = 0.3, 0.7  # and where the box that its own points tell is so much like the picture with the label, or, for the surer ones, lies so far inside
LABELS = 4, 0.87  # only a picture that holds so many lines takes in more, as charts and drawings do (photographs, signatures and stains hold fewer), and only
# where the page finder is so sure of it (of parts of old forms and handwritten notes, that are no pictures, it is less sure)
LABEL_NEAR, LABEL_GROWTH = 5.0, 1.6  # text heights between a label and its picture; labels make a picture at most so many times as large
ROLE_HEADING = 0.5
ROLE_NOT_HEADING = 0.05
ROLE_TABLE = 0.4
ROLE_KEEP_TABLE = 0.2
SPLIT_GAP = 0.6
SPLIT_REPEATS = 2
TOTAL_GAP = 0.2  # after a row of totals, a repeated header row cuts at a gap this much (text heights) above the usual one
CLOSING_ROW = re.compile(r"(?i)\W*totals?\b")
NOTE_SURE = 0.5
CAPTION_SIDE = 3.0
CAPTION_FAR = 6.0  # text heights between a caption and the picture over or under it, with nothing between them
LED_NUMBER = re.compile(r"[.…·․‥_]{3,}(\w{1,5})")
CONTENTS_TITLE = re.compile(r"(?i)\W*(?:table of )?contents\W*")
ROMAN = re.compile(r"c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
ENTRY_NUMBER = re.compile(r"(?i)\(?(?:\d{1,3}(?:\.\d{1,3}){0,4}|[a-z]|[ivx]{1,6}|(?:chapter|part|section|unit|appendix)\s+\w{1,5})[.):]?")
CONTENTS_ROWS = (8, 4)
CONTENTS_PAGED = 0.6
CONTENTS_ODD = 0.1
CONTENTS_HEADED = 1
PAGE_HEAD = re.compile(r"(?i)\W*pages?(?:\s+(?:no\.?|number))?\W*")
HEADS_APART = 2.0
ROLES_FILE = "roles.pt"
LINES_FILE = "lines.pt"
LINE_HEADING = 0.6
ODD_HEADING = 0.8  # the least chance for a lone letter or number and for more than 30 words; on 1,600 pages 42 of 49 such blocks were headings
PICTURED = 0.4
DOT_INK = 0.65
DOT_SPECK = 0.3
DOT_SMALL = 0.18
DOT_LISTED = 0.3
RING_SMALL = 0.25
PICTURE_EDGE = 0.1
SOURCE = re.compile(r"\s*[—–]\s*[A-Z]")
FORMULA = re.compile(r"[=→⇌×]\s*$|\s[=→⇌]\s")
HEADING_LOOK = (0.92, 0.60, 1.94, 2.63, 0.35)  # fitted on 13,191 blocks of 1,637 pages that no line network saw; the limit also by 168 documents of other kinds
LINE_JOIN = 0.5
PAGE_ENDS = 1  # page headers are read first and page footers last
LINE_RUNNING = 0.5
LINE_NOT_RUNNING = 0.2
LONG_RULE = 10  # text heights: a drawn line so long parts what is read, and is not crossed
FOLIO_GAP = 2.0  # line heights between a running title and the page number on its line
LONE_NUMBERS = 1  # a lone number that is the page's first or last line is the page's number, whatever the network says
LINE_CAPTION = 0.45  # (2026-12-28) was 0.6: 6 more captions of 373 at their picture or table on 1,458 pages, no paragraph lost
FAR_ROWS = 3.0  # line heights of white space between a name and its address, in rows below each other that are not one running text
LISTS_ALIKE = 1  # texts that look like the list items around them are list items too
LINE_LIST = 0.5  # a block with this chance of being a list item is one, also without a bullet or a number that is known, as in a list of references
TABLE_TITLE = 2  # a line like "TABLE 2" alone on top of a table with more rows than this is its caption
MATH = 0.5  # the line network's chance that a row's pieces are a formula
ROW_JOIN = 0.5  # pieces side by side in running text with this chance of standing in one block are one line

STYLE = """body{font-family:system-ui,sans-serif;line-height:1.5;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#111}
section.page{border-bottom:1px solid #ccc;margin-bottom:2rem;padding-bottom:1rem}
.running{color:#666;font-size:.85em}
table{border-collapse:collapse;margin:1rem 0}
th,td{border:1px solid #bbb;padding:.2rem .5rem;text-align:left;vertical-align:top}
tbody th{font-weight:inherit}
figure{margin:1rem 0}
figure img{max-width:100%;height:auto}
ul.marks,ol.marks{list-style:none;padding-left:1.5rem}
p.row span+span{margin-left:2rem}"""


@dataclass
class Block:
    kind: str
    lines: list[Line] = field(default_factory=list)
    box: Box = (0.0, 0.0, 0.0, 0.0)
    text: str = ""
    cells: list[list[str]] = field(default_factory=list)
    header: int = 0
    picture: str = ""
    caption: str = ""
    above: bool = False
    size: float = 1.0
    weight: float = 1.0
    level: int = 0
    tag: int = 0
    band: str = ""
    spans: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    note: bool = False
    marks: list = field(default_factory=list)
    math: bool = False
    name: bool = False  # what stands under one of several pictures side by side


class Facts:
    """What the lines of a page look like, measured once for each: the role chances under a line, the width of its strokes and its
    height, and the box of the block it stands in with how sure that is (None from page finders that do not tell it)."""

    def __init__(self, gray: np.ndarray, chances: np.ndarray, own: np.ndarray | None = None):
        self.gray, self.chances, self.own, self.held = gray, chances, own, {}

    def of(self, lines: list[Line]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        height, width = self.gray.shape
        for box in dict.fromkeys(line.box for line in lines):
            if box not in self.held:
                told = own_boxes(self.own, np.array([box]), height, width)[0] if self.own is not None else None
                self.held[box] = shares(self.chances, box, height, width), measures(self.gray, box), told
        seen, looks, told = zip(*(self.held[line.box] for line in lines)) if lines else ((), (), ())
        return (np.array(seen, np.float32).reshape(-1, len(NAMES)), np.array(looks, np.float32).reshape(-1, 2),
                np.array(told).reshape(-1, 5) if self.own is not None else None)


class Known:
    """What the line network says of a page's lines as they were read: the chance of each role, and which stand in one block."""

    def __init__(self, nets: list, gray: np.ndarray, lines: list[Line], chances: np.ndarray, own: np.ndarray | None = None,
                 facts: Facts | None = None):
        seen, looks, told = (facts or Facts(gray, chances, own)).of(lines)
        self.lines, self.seen = lines, seen
        self.roles, self.follows = tell(nets, lines, seen, looks, *gray.shape, told)
        self.own = {id(line): [k] for k, line in enumerate(lines)}

    def read(self, line: Line) -> list[int]:
        """The lines as read that a line was made of."""
        if id(line) not in self.own:
            self.own[id(line)] = [k for k, other in enumerate(self.lines) if inside(other, line.box)]
        return self.own[id(line)]

    def chance(self, lines: list[Line], *names: str, told: np.ndarray | None = None) -> float:
        held = [k for line in lines for k in self.read(line)]
        long = [max(1, len(self.lines[k].text)) for k in held]
        told = self.roles if told is None else told
        return float(sum(np.average(told[held, NAMES.index(n)], weights=long) for n in names)) if held else 0.0

    def heading(self, block: Block) -> float:
        """The chance that a block is a heading, from the line network, the page finder and how large and bold the block is."""
        logit = [np.log((p + 0.01) / (1.01 - p)) for p in (self.chance(block.lines, "heading", "title", told=told) for told in (self.roles, self.seen))]
        look = [np.log(min(4.0, max(0.3, x))) for x in (block.size, block.weight)]
        return float(1 / (1 + np.exp(-np.dot(HEADING_LOOK, [*logit, *look, 1.0]))))

    def listed(self, lines: list[Line]) -> float:
        """The chance that lines are a list item's, also when its bullet was not read."""
        return (self.chance(lines, "list") + self.chance(lines, "list", told=self.seen)) / 2

    def one_text(self, row: list[Line]) -> bool:
        """Whether pieces side by side are one line of running text, read in pieces because of a wide gap or a formula in it."""
        if self.chance(row, "text", "list", "caption", "footnote") < ROW_JOIN:
            return False
        near = [self.together(a, b) for a, b in zip(row, row[1:])]
        return all(chance is not None and chance >= ROW_JOIN for chance in near)

    def linked(self, above: list[Line], row: list[Line]) -> bool:
        """Whether a row of a formula's pieces belongs to the formula above it."""
        near = [chance for a in above[-REACH:] for b in row if (chance := self.together(a, b)) is not None]
        return bool(near) and max(near) >= LINE_JOIN

    def together(self, a: Line, b: Line) -> float | None:
        """The chance that a line and the next one belong to one paragraph or heading; None when they were not read close together."""
        above, below = self.read(a), self.read(b)
        step = below[0] - above[-1] if above and below else 0
        return float(self.follows[above[-1], step - 1]) if 0 < step <= REACH else None


def header_rows(b: Block) -> int:
    """Rows of a table's header, with those its taller merged cells reach down to."""
    return max([int(b.header)] + [r + h for (r, _), (h, _) in b.spans.items() if r < b.header])


def letters(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def single_rows(b: Block) -> list[tuple[int, str]]:
    """The rows below a table's header that hold a single cell of text with words in it, each with that text's letters."""
    out = []
    for r in range(header_rows(b), len(b.cells)):
        filled = [text for text in b.cells[r] if text.strip()]
        if len(b.cells[r]) > 1 and len(filled) == 1 and re.search(r"[^\W\d_]", filled[0]):
            out.append((r, letters(filled[0])))
    return out


def section_marks(net, b: Block, drawn: tuple[list, list], body: float) -> list[tuple[str, float]]:
    """For each row of a table that may title a section, top to bottom: its letters and the section network's chance."""
    rows = single_rows(b)
    if not rows:
        return []
    found = [(key, chance) for key, chance in ((letters(text), chance) for text, chance in section_chances(net, b.lines, *drawn, body)) if key]
    out, at = [], 0
    for _, key in rows:
        for i in range(at, len(found)):
            got, j = "", i
            while j < len(found) and len(got) < len(key) and key.startswith(got + found[j][0]):
                got, j = got + found[j][0], j + 1
            if got == key:
                out.append((key, float(np.mean([chance for _, chance in found[i:j]]))))
                at = j
                break
    return out


def section_rows(b: Block, least: float = SECTION_ROW) -> dict[int, float]:
    """The rows of a table's cells (from 0) that title a section, each with the section network's chance; `least` of 0 gives every
    row below the header that holds a single cell of text."""
    marks, out = list(b.marks), {}
    for r, key in single_rows(b):
        k = next((i for i, (text, _) in enumerate(marks) if text == key), None)
        if k is None:
            continue
        if marks[k][1] >= least:
            out[r] = marks[k][1]
        del marks[:k + 1]
    return out


def overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def span(lines: list[Line]) -> Box:
    box = lines[0].box
    for line in lines[1:]:
        box = union(box, line.box)
    return box


def tall(line: Line) -> float:
    return max(1.0, line.box[3] - line.box[1])


def across(a: Box, b: Box) -> float:
    return min(a[2], b[2]) - max(a[0], b[0])


def body_height(lines: list[Line]) -> float:
    long = [tall(line) for line in lines if len(line.text) >= 25]
    heights = long if len(long) >= 3 else [tall(line) for line in lines]
    return float(np.median(heights)) if heights else 20.0


def measures(gray: np.ndarray, box: Box) -> tuple[float, float]:
    """Stroke width and the height of the dense band of ink (about the x-height) in a box, in pixels; zeros without ink."""
    x0, y0, x1, y1 = (max(0, int(round(v))) for v in box)
    crop = gray[y0:y1, x0:x1]
    if crop.shape[0] < 4 or crop.shape[1] < 4 or int(crop.max()) - int(crop.min()) < 40:
        return 0.0, 0.0
    scale = min(3.0, max(1.0, MEASURE_HEIGHT / crop.shape[0]))
    if scale > 1:
        crop = np.asarray(Image.fromarray(crop).resize((round(crop.shape[1] * scale), round(crop.shape[0] * scale)), Image.BILINEAR))
    p = np.bincount(crop.ravel(), minlength=256) / crop.size
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    ink = crop <= int(np.argmax((mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-9)))
    if ink.mean() > 0.5:
        ink = ~ink
    core = ink[1:-1, 1:-1]
    if core.sum() < 10:
        return 0.0, 0.0
    inner = core & ink[:-2, 1:-1] & ink[2:, 1:-1] & ink[1:-1, :-2] & ink[1:-1, 2:]
    width = 2.0 * core.sum() / max(1, int(core.sum() - inner.sum()))
    profile = ink.mean(axis=1)
    return float(width / scale), float((profile >= 0.35 * profile.max()).sum() / scale)


def in_order(lines: list[Line], width: float) -> list[Line]:
    if len(lines) < 2 or len({line.row for line in lines}) > 1:
        return lines
    groups = reading_order([line.box for line in lines], width, None, [line.text for line in lines])
    out = []
    for r, group in enumerate(groups):
        for i in group:
            lines[i].row = r
            out.append(lines[i])
    return out


def rows_of(lines: list[Line]) -> list[list[Line]]:
    return [sorted(group, key=lambda line: line.box[0]) for _, group in groupby(lines, key=lambda line: line.row)]


def unbroken(lines: list[Line]) -> list[Line]:
    """The lines, with a justified line whose wide gaps had it read in pieces as one line again."""
    rows = rows_of(lines)
    for _ in range(3):
        whole = [[one_line(row)] if len(row) > 1 and stretched(row, [r[0] for r in rows[max(0, k - 1):k + 2] if len(r) == 1]) else row
                 for k, row in enumerate(rows)]
        if all(len(a) == len(b) for a, b in zip(whole, rows)):
            break
        rows = whole
    return [line for row in rows for line in row]


def one_line(row: list[Line]) -> Line:
    return Line(" ".join(line.text for line in row), span(row), min(line.confidence for line in row), row[0].row,
                words=[w for line in row for w in (line.words or [line])])


def stretched(row: list[Line], near: list[Line]) -> bool:
    """Whether pieces side by side are one justified line: their gaps are alike and they reach from edge to edge of the line above or below."""
    high = float(np.median([tall(line) for line in row]))
    parts = sorted((w for line in row for w in (line.words or [line])), key=lambda w: w.box[0])
    gaps = [b.box[0] - a.box[2] for a, b in zip(parts, parts[1:])]
    if max(gaps) > STRETCH[0] * high or max(gaps) - min(gaps) > STRETCH[1] * high:
        return False
    box = span(row)
    return any(len(line.text.split()) >= 4 and max(abs(box[0] - line.box[0]), abs(box[2] - line.box[2])) <= 0.5 * high
               and max(box[1] - line.box[3], line.box[1] - box[3]) <= 0.8 * high for line in near)


def top(row: list[Line]) -> float:
    return min(line.box[1] for line in row)


def bottom(row: list[Line]) -> float:
    return max(line.box[3] for line in row)


def main_columns(rows: list[list[Line]]) -> list[list[float]]:
    """The stretches across that more than COLUMN_COVER of the rows have text in, plus those of lines outside all of them."""
    edges = sorted([(line.box[0], 1) for row in rows for line in row] + [(line.box[2], -1) for row in rows for line in row])
    least, count = COLUMN_COVER * len(rows), 0
    cols: list[list[float]] = []
    for x, step in edges:
        before, count = count, count + step
        if before <= least < count:
            cols.append([x, x])
        elif count <= least < before:
            cols[-1][1] = x
    main, extra = list(cols), []
    for a, b in sorted((line.box[0], line.box[2]) for row in rows for line in row):
        if any(min(b, d) > max(a, c) for c, d in main):
            continue
        if extra and a < extra[-1][1]:
            extra[-1] = [extra[-1][0], max(b, extra[-1][1]), extra[-1][2] + 1]
        else:
            extra.append([a, b, 1])
    alone = lambda a, b, n: n == 1 and any(d <= a for _, d in main) and any(c >= b for c, _ in main)
    return sorted(main + [[a, b] for a, b, n in extra if not alone(a, b, n)])


def columns(rows: list[list[Line]]) -> list[list[float]]:
    multi = [row for row in rows if len(row) > 1]
    if COLUMN_COVER > 0 and len(multi) >= COLUMN_COVER_ROWS:
        return main_columns(multi)
    cols: list[list[float]] = []
    for a, b in sorted((line.box[0], line.box[2]) for row in rows if len(row) > 1 for line in row):
        if cols and a < cols[-1][1]:
            cols[-1][1] = max(cols[-1][1], b)
        else:
            cols.append([a, b])
    return cols


def column(line: Line, cols: list[list[float]]) -> int:
    return max(range(len(cols)), key=lambda k: min(line.box[2], cols[k][1]) - max(line.box[0], cols[k][0]))


def table_columns(run: list[list[Line]]) -> list[list[float]] | None:
    multi = [row for row in run if len(row) > 1]
    if len(multi) < TABLE_ROWS:
        return None
    cols = columns(multi)
    if len(cols) < 2:
        return None
    if np.median([len(line.text.split()) for row in multi for line in row]) > CELL_WORDS:
        return None
    if sum(any(line.text.rstrip().endswith(":") for line in row) for row in multi) >= 0.5 * len(multi):
        return None
    if sum(len({column(line, cols) for line in row}) == len(row) for row in multi) < 0.8 * len(multi):
        return None
    return cols


def tables(rows: list[list[Line]], body: float) -> dict[int, tuple[int, list[list[float]]]]:
    found, i = {}, 0
    while i < len(rows):
        if len(rows[i]) < 2:
            i += 1
            continue
        j = i + 1
        while j < len(rows):
            gap = top(rows[j]) - bottom(rows[j - 1])
            if len(rows[j]) > 1 and -0.5 * body < gap < 2.5 * body:
                j += 1
            elif len(rows[j]) == 1 and -0.5 * body < gap < 0.6 * body and j + 1 < len(rows) and len(rows[j + 1]) > 1:
                j += 1
            else:
                break
        cols = table_columns(rows[i:j])
        if cols:
            found[i] = (j, cols)
        i = j
    return found


def without_leaders(line: Line, gray: np.ndarray | None = None) -> Line | None:
    """The line without the dots that lead from a label to its number, also where they were read as words; None when it holds
    nothing else."""
    dots = lambda w: set(w.text) <= set(".…·․‥_")
    far = {id(b) for a, b in zip(line.words or [], (line.words or [])[1:]) if b.box[0] - a.box[2] > LEADER_GAP * tall(line)}
    words = [w for w in line.words or [] if not LEADER.fullmatch(w.text)
             and not (dots(w) and (w.box[2] - w.box[0] > 3 * tall(line) or id(w) in far))
             and not (gray is not None and w.confidence < LEADER_SURE and w.text.strip() not in DASHES and only_dots(gray, w.box))]
    if words and (m := LED_NUMBER.fullmatch(words[-1].text)):
        words = [*words[:-1], replace(words[-1], text=m.group(1))]
    if len(words) == len(line.words or []) and (not words or words[-1] is line.words[-1]):
        return line
    if not words:
        return None
    box = (words[0].box[0], min(w.box[1] for w in words), words[-1].box[2], max(w.box[3] for w in words))
    return Line(" ".join(w.text for w in words), box, line.confidence, line.row, words=words)


def edge_cells(lines: list[Line], inner: list[Line], rows: list[list[Line]], level: dict[int, float]) -> list[Line]:
    """Lines read in one row with an area's lines but outside it that belong to its table: those in line with one of its
    columns, and short ones that make a column of their own beside at least half of its rows, where the page finder is
    in doubt (`level`: each line's table share)."""
    ids, cols = {id(line) for line in inner}, columns(rows)
    left = [line for row in rows_of(lines) if any(id(line) in ids for line in row) for line in row if id(line) not in ids]
    wide = lambda a, b: min(a.box[2], b[1]) - max(a.box[0], b[0]) > 0.6 * (a.box[2] - a.box[0])
    out = [line for line in left if any(wide(line, col) for col in cols)]
    groups: list[list[Line]] = []
    for line in sorted(left, key=lambda x: x.box[0]):
        if any(line is x for x in out) or len(line.text.split()) > 3:
            continue
        if groups and line.box[0] < max(x.box[2] for x in groups[-1]):
            groups[-1].append(line)
        else:
            groups.append([line])
    return out + [line for group in groups if len(group) >= 0.5 * len(rows) and sum(level[id(line)] for line in group) >= EDGE_SHARE * len(group) for line in group]


def last_words(rows: list[list[Line]]) -> bool:
    """Whether the last row is no part of the table: a note, a list of terms or a page number."""
    text = rows[-1][0].text.strip()
    if len(rows[-1]) > 1:
        return False
    far = top(rows[-1]) - bottom(rows[-2]) > 1.5 * tall(rows[-1][0])
    return bool(NOTE.match(text) or TERMS.match(text) or far and FOLIO.match(text))


def split_repeats(rows: list[list[Line]]) -> list[list[list[Line]]]:
    """An area cut where a header row of its first table comes again after a wider gap: tables of one form, one under the other.
    With SPLIT_REPEATS 2 only after a row of totals, which closes a table; otherwise the parts are sections of one table."""
    if not SPLIT_REPEATS:
        return [rows]
    key = lambda row: [re.sub(r"\W", "", re.sub(r"\d", "0", line.text.lower())) for line in row]
    keys = [key(row) for row in rows]
    gaps = [top(b) - bottom(a) for a, b in zip(rows, rows[1:])]
    usual = float(np.median(gaps)) if gaps else 0.0
    size = float(np.median([tall(line) for row in rows for line in row]))
    cuts = [0]
    for k in range(3, len(rows) - 1):
        for h in range(3):
            start = k - h
            total = bool(CLOSING_ROW.match(rows[start - 1][0].text))
            closed = SPLIT_REPEATS < 2 or total
            wide = max(2 * usual, usual + 0.6 * size) if not total else usual + TOTAL_GAP * size
            if start - cuts[-1] >= 3 and keys[k] == keys[h] and (len(keys[k]) > 1 or len(keys[k][0]) > 7) and gaps[start - 1] > wide \
                    and closed:
                cuts.append(start)
                break
    return [rows[a:b] for a, b in zip(cuts, cuts[1:] + [len(rows)])]


def table_boxes(chances: np.ndarray, edges: np.ndarray | None, height: int, width: int) -> list[Box]:
    """Where the page finder sees tables."""
    table = chances[NAMES.index("table")]
    gh, gw = table.shape
    if edges is None:
        return [(x0 * width / gw, y0 * height / gh, x1 * width / gw, y1 * height / gh) for x0, y0, x1, y1 in regions(table >= AREA_TABLE)]
    return [(x0 * width, y0 * height, x1 * width, y1 * height) for x0, y0, x1, y1 in own_tables(table, edges, AREA_TABLE)]


def area_of(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def inside_share(a: Box, b: Box) -> float:
    """The share of box a that lies in box b."""
    return area_of((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))) / max(1.0, area_of(a))


def beside_tables(box: Box, tables: list[Box], chances: np.ndarray, height: int, width: int) -> Box | None:
    """A picture's box without the tables the page finder sees in it; None when no picture is left."""
    cut = False
    for t in tables:
        both = (max(box[0], t[0]), max(box[1], t[1]), min(box[2], t[2]), min(box[3], t[3]))
        if inside_share(t, box) < 0.1 or share(chances, both, height, width, "table") < TABLE_NO_PICTURE:
            continue
        above, below = (box[0], box[1], box[2], min(box[3], t[1])), (box[0], max(box[1], t[3]), box[2], box[3])
        box, cut = max(above, below, key=lambda b: share(chances, b, height, width, "picture") * area_of(b) if b[3] > b[1] else 0.0), True
    small = box[2] - box[0] < PICTURE_SIDE * width or box[3] - box[1] < PICTURE_SIDE * height
    return None if cut and (small or share(chances, box, height, width, "picture") < LEFT_PICTURE) else box


def stacked(boxes: list[Box], near: float) -> list[Box]:
    """Boxes that stand over each other with little between them as one."""
    left, out = list(boxes), []
    while left:
        box, k = left.pop(0), 0
        while k < len(left):
            other = left[k]
            if across(box, other) > 0.3 * min(box[2] - box[0], other[2] - other[0]) and max(other[1] - box[3], box[1] - other[3]) < near:
                box = union(box, left.pop(k))
                k = 0
            else:
                k += 1
        out.append(box)
    return out


def told_apart(lines: list[Line], marks: list[Box], level: dict[int, float], nets: list, drawn: tuple[list, list], body: float) -> list[list[list[Line]]] | None:
    """The rows of each table in and near the page finder's areas, as the table network tells them apart."""
    out, given = [], set()
    around = {id(line): [k for k, mark in enumerate(marks) if inside(line, mark)] for line in lines}
    areas = {line: own[0] for line, own in around.items() if len(own) == 1}
    for x0, y0, x1, y1 in stacked(marks, APART_NEAR * body):
        box = (x0 - APART_SIDE * body, y0 - APART_REACH * body, x1 + APART_SIDE * body, y1 + APART_REACH * body)
        within = [line for line in lines if id(line) not in given and inside(line, box)]
        rules = [r for r in drawn[0] if box[1] <= r[0] <= box[3] and r[2] >= box[0] and r[1] <= box[2]], [r for r in drawn[1] if box[0] <= r[0] <= box[2] and r[2] >= box[1] and r[1] <= box[3]]
        found = tables_among(nets, within, *rules, body, level, APART_TRUST, areas, APART_OTHER, APART_LEAST)
        if found is None:
            return None
        for rows in found:
            given |= {id(line) for row in rows for line in row}
        out += found
    return out


def table_areas(lines: list[Line], chances: np.ndarray, height: int, width: int, edges: np.ndarray | None = None, nets: list | None = None,
                drawn: tuple[list, list] = ([], []), body: float = 0.0) -> list[list[list[Line]]]:
    """The rows of each area the page finder marks as a table, side by side at one height, whatever order they were read in."""
    level = {id(line): share(chances, line.box, height, width, "table") for line in lines}
    told = told_apart(lines, table_boxes(chances, edges, height, width), level, nets, drawn, body) if nets else None
    if told is not None:
        return [part for rows in told for own in split_repeats(rows) for part in [without_notes(own)] if real_table(part, level)]
    held, given = [], set()
    for x0, y0, x1, y1 in table_boxes(chances, edges, height, width):
        held.append([line for line in lines if id(line) not in given and level[id(line)] >= ROLE_TABLE and inside(line, (x0, y0, x1, y1))])
        given |= {id(line) for line in held[-1]}
    owned = {id(line) for inner in held for line in inner}
    areas = []
    for inner in held:
        rows = table_lines(inner)
        if rows:
            rows = table_lines(inner + edge_cells([line for line in lines if id(line) not in owned or any(line is x for x in inner)], inner, rows, level))
        for part in split_repeats(rows):
            part = without_notes(part)
            if real_table(part, level):
                areas.append(part)
    return areas


def without_notes(rows: list[list[Line]]) -> list[list[Line]]:
    """The rows of a table without the notes that stand under it."""
    while len(rows) > TABLE_ROWS and last_words(rows):
        rows = rows[:-1]
    return rows


def real_table(rows: list[list[Line]], level: dict[int, float]) -> bool:
    """Whether rows have the makings of a table: enough of them with more than one piece, columns, and no list with its numbers."""
    if len(rows) < TABLE_ROWS or sum(len(row) > 1 for row in rows) < 2:
        return False
    cols = columns(rows)
    return len(cols) >= 2 and (not numbered(rows, cols) or float(np.mean([level[id(line)] for row in rows for line in row])) >= NUMBERED_SURE)


def with_areas(rows: list[list[Line]], areas: list[list[list[Line]]]) -> list[list[Line]]:
    """The page's rows with each area's rows together where its first line was read."""
    for area in areas:
        ids = {id(line) for row in area for line in row}
        first = next(i for i, row in enumerate(rows) if any(id(line) in ids for line in row))
        rest = [[line for line in row if id(line) not in ids] for row in rows]
        rows = [row for row in rest[:first] if row] + area + [row for row in rest[first:] if row]
    return rows


def dashed(gray: np.ndarray, lines: list[Line], areas: list[list[list[Line]]]) -> tuple[list[Line], list[list[list[Line]]]]:
    """The areas with the dashes standing alone in their rows, read or not, and the page's lines without those seen better now."""
    out = []
    for area in areas:
        inner = [line for row in area for line in row]
        seen = with_dashes(gray, inner)
        gone = {id(line) for line in inner} - {id(line) for line in seen}
        lines = [line for line in lines if id(line) not in gone]
        out.append(table_lines(seen) if len(seen) != len(inner) or gone else area)
    return lines, out


def area_tables(rows: list[list[Line]], area: dict[int, int],
                found: dict[int, tuple[int, list[list[float]]]]) -> dict[int, tuple[int, list[list[float]]]]:
    i = 0
    while i < len(rows):
        j, k = i + 1, area.get(id(rows[i][0]))
        while k is not None and j < len(rows) and area.get(id(rows[j][0])) == k:
            j += 1
        cols = columns(rows[i:j]) if k is not None else []
        if len(cols) >= 2 and j - i >= TABLE_ROWS:
            found = {a: v for a, v in found.items() if v[0] <= i or a >= j}
            found[i] = (j, cols)
        i = j
    return found


def numbered(rows: list[list[Line]], cols: list[list[float]]) -> bool:
    """Two columns, the first of clause numbers or bullets: numbered paragraphs, not a table."""
    if NUMBERED_ROWS:
        first = [line.text.strip() for row in rows if len(row) > 1 for line in row if column(line, cols) == 0]
        return len(cols) == 2 and len(first) >= 2 and sum(bool(CLAUSE_NUMBER.fullmatch(t) or BARE_NUMBER.fullmatch(t)) for t in first) >= 0.6 * len(first)
    first = [line.text.strip() for row in rows for line in row if column(line, cols) == 0]
    return len(cols) == 2 and sum(bool(CLAUSE_NUMBER.fullmatch(t)) for t in first) >= 0.6 * len(first)


def seen_tables(rows: list[list[Line]], found: dict[int, tuple[int, list[list[float]]]], chances: np.ndarray,
                height: int, width: int) -> dict[int, tuple[int, list[list[float]]]]:
    """The tables found by their rows or their rules that the page finder also sees as tables."""
    table = lambda run: share(chances, span([line for row in run for line in row]), height, width, "table")
    return {i: (j, cols) for i, (j, cols) in found.items() if table(rows[i:j]) >= ROLE_KEEP_TABLE}


def role_tables(rows: list[list[Line]], found: dict[int, tuple[int, list[list[float]]]], chances: np.ndarray,
                height: int, width: int) -> dict[int, tuple[int, list[list[float]]]]:
    table = lambda run: share(chances, span([line for row in run for line in row]), height, width, "table")
    kept = seen_tables(rows, found, chances, height, width)
    taken = {k for i, (j, _) in kept.items() for k in range(i, j)}
    i = 0
    while i < len(rows):
        if i in taken or table(rows[i:i + 1]) < ROLE_TABLE:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and j not in taken and table(rows[j:j + 1]) >= ROLE_TABLE:
            j += 1
        multi = [row for row in rows[i:j] if len(row) > 1]
        cols = columns(multi) if len(multi) >= 2 else []
        if len(cols) >= 2 and j - i >= TABLE_ROWS:
            kept[i] = (j, cols)
        i = j
    return kept


def side_by_side(lines: list[Line]) -> bool:
    """Whether any two lines sit beside each other on one row."""
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            shared = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
            if shared > 0.5 * min(a.box[3] - a.box[1], b.box[3] - b.box[1]) and (a.box[2] <= b.box[0] or b.box[2] <= a.box[0]):
                return True
    return False


def listing(texts: list[str], most: float) -> bool:
    """Whether a column of cells reads as a list of short entries rather than text in a frame or labels to fill in."""
    words = [len(t.split()) for t in texts]
    if len(words) < TABLE_ROWS or not all(words) or float(np.median(words)) > most or max(words) > 3 * most:
        return False
    return sum(t.rstrip().endswith(":") for t in texts) < 0.5 * len(texts)


def rule_bands(rows: list[list[Line]], across: list[tuple[float, float, float]], body: float,
               found: dict[int, tuple[int, list[list[float]]]]) -> dict[int, tuple[int, list[list[float]]]]:
    """Tables drawn with rules across only (above, under the header, below): three or more rules of one width with rows
    between each two, nothing wider than the rules, and no caption between them."""
    tol = max(3.0, 0.6 * body)
    long = sorted((s for s in across if s[2] - s[1] > 4 * body), key=lambda s: s[0])
    taken = {k for i, (j, _) in found.items() for k in range(i, j)}
    middle = lambda row: (top(row) + bottom(row)) / 2
    out: dict[int, tuple[int, list[list[float]]]] = {}
    used: set[int] = set()
    for a, (_, x0, x1) in enumerate(long):
        if a in used:
            continue
        band = [a]
        for b in range(a + 1, len(long)):
            if abs(long[b][1] - x0) >= tol or abs(long[b][2] - x1) >= tol:
                continue
            between = [row for row in rows if long[band[-1]][0] < middle(row) < long[b][0]]
            if not between or any(CAPTION.match(row[0].text) for row in between):
                break
            band.append(b)
        used.update(band)
        if len(band) < 2:
            continue
        y0, y1 = long[band[0]][0], long[band[-1]][0]
        inner = [r for r, row in enumerate(rows) if y0 < middle(row) < y1]
        if inner != list(range(inner[0], inner[-1] + 1)) or taken & set(inner):
            continue
        if len(band) == 2 and not (len(inner) >= TABLE_ROWS and named_table(rows, inner[0], inner[-1], y0, y1, x1 - x0, body)):
            continue
        run = rows[inner[0]:inner[-1] + 1]
        if any(line.box[0] < x0 - tol or line.box[2] > x1 + tol for row in run for line in row):
            continue
        parted = [[piece for line in row for piece in pieces(line, SPLIT_GAP)] for row in run] if len(band) == 2 else run
        cols = columns([row for row in parted if len(row) > 1])
        if len(cols) >= 2:
            out[inner[0]] = (inner[-1] + 1, cols)
    return out


def named_table(rows: list[list[Line]], first: int, last: int, y0: float, y1: float, wide: float, body: float) -> bool:
    """Whether two rules with a caption that says "Table" right above or below them hold short rows rather than text."""
    near = [row for row, gap in ((rows[first - 1] if first else None, lambda r: y0 - bottom(r)),
                                 (rows[last + 1] if last + 1 < len(rows) else None, lambda r: top(r) - y1)) if row and gap(row) < CAPTION_GAP * body]
    if not any(CAPTION.match(row[0].text) and row[0].text[:5].lower() == "table" for row in near):
        return False
    return float(np.median([max(line.box[2] - line.box[0] for line in row) for row in rows[first:last + 1]])) < 0.5 * wide


def pieces(line: Line, gap: float) -> list[Line]:
    words = line.words
    if gap <= 0 or len(words) < 2:
        return [line]
    parts, start = [], 0
    for i in range(1, len(words)):
        if words[i].box[0] - words[i - 1].box[2] > max(gap * tall(line), BLANK.get()):
            parts.append(words[start:i])
            start = i
    parts.append(words[start:])
    if len(parts) == 1:
        return [line]
    return [Line(" ".join(w.text for w in ws), (ws[0].box[0], min(w.box[1] for w in ws), ws[-1].box[2], max(w.box[3] for w in ws)),
                 line.confidence, line.row, words=ws) for ws in parts]


def cut_at(line: Line, xs: list[float]) -> list[Line]:
    """A line's words by the columns of a drawn grid they stand in, each column's as a line of its own."""
    words = line.words
    places = [bisect_right(xs, (w.box[0] + w.box[2]) / 2) for w in words]
    if len(set(places)) < 2:
        return [line]
    return [Line(" ".join(w.text for w in ws), (ws[0].box[0], min(w.box[1] for w in ws), ws[-1].box[2], max(w.box[3] for w in ws)),
                 line.confidence, line.row, words=ws) for ws in ([w for w, p in zip(words, places) if p == c] for c in sorted(set(places)))]


def continues(cell: str, text: str) -> bool:
    return bool(cell) and cell[-1] not in ".!?:" and text[:1].islower()


def carries_on(grid_row: list[str], row: list[Line], cols: list[list[float]]) -> bool:
    above = [grid_row[column(line, cols)] for line in row]
    return (any(continues(cell, line.text) for cell, line in zip(above, row))
            and all(not cell or continues(cell, line.text) for cell, line in zip(above, row)))


def centred(run: list[list[Line]], cols: list[list[float]], body: float) -> list[list[Line]]:
    """Rows with the lines of a taller cell beside them put together: rows that overlap in height and stand in different
    columns, then further lines of that cell in pairs, as far above the middle row as below."""
    place = lambda row: {column(line, cols) for line in row}
    middle = lambda row: (top(row) + bottom(row)) / 2
    out: list[list[list[Line]]] = []
    i = 0
    while i < len(run):
        j = i + 1
        while j < len(run) and top(run[j]) - bottom(run[j - 1]) < -0.15 * body and not place(run[j]) & place(run[j - 1]):
            j += 1
        if j - i != 3 or place(run[i]) != place(run[i + 2]):
            out.append([run[i]])
            i += 1
            continue
        group = run[i:j]
        if len(group[0]) == len(group[2]) == 1:
            at, around = middle(group[1]), place(group[0])
            while out and j < len(run) and len(out[-1]) == 1 and len(out[-1][0]) == len(run[j]) == 1:
                above, below = out[-1][0], run[j]
                if not place(above) == place(below) == around or abs(at - middle(above) - (middle(below) - at)) > 0.3 * body or top(group[0]) - bottom(above) > 0.9 * body:
                    break
                group = [above, *group, below]
                out.pop()
                j += 1
        out.append(group)
        i = j
    return [[line for row in group for line in row] for group in out]


def page_number(text: str) -> tuple[int, int] | None:
    """A page number in the order pages come in: Roman ones first."""
    text = text.strip(" .…·").lower()
    if text.isdigit() and len(text) <= 4:
        return 1, int(text)
    if not text or not ROMAN.fullmatch(text):
        return None
    values = [{"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}[c] for c in text]
    return 0, sum(-a if a < b else a for a, b in zip(values, [*values[1:], 0]))


def headed(run: list[list[Line]]) -> bool:
    """A run whose first row is a lone column heading such as "Page" standing over the page numbers of the rows below."""
    if len(run) < 2 or len(run[0]) != 1 or not PAGE_HEAD.fullmatch(run[0][0].text):
        return False
    x0, _, x1, _ = run[0][0].box
    ends = [row[-1].box for row in run[1:] if len(row) > 1 and page_number(row[-1].text)]
    return bool(ends) and 2 * sum(b[0] < x1 and b[2] > x0 for b in ends) >= len(ends)


def contents(run: list[list[Line]], named: bool) -> list[list[Line]] | None:
    """The entries of a list of contents, whose rows end in page numbers that never go down; None for any other table, and for contents
    laid out as a table with a heading such as "Page" over the page numbers."""
    if CONTENTS_HEADED and headed(run):
        return None
    pages = [page_number(row[-1].text) if len(row) > 1 else None for row in run]
    known = [p for p in pages if p]
    if len(known) < CONTENTS_ROWS[named] or len(known) < CONTENTS_PAGED * len(run) or len(set(known)) < 3:
        return None
    entries = [[line for line in row[:-1] if not ENTRY_NUMBER.fullmatch(line.text.strip())] for row, p in zip(run, pages) if p]
    odd = sum(len(e) != 1 or not any(c.isalpha() for c in e[0].text) for e in entries)
    if odd > CONTENTS_ODD * len(known) or sum(b < a for a, b in zip(known, known[1:])) > CONTENTS_ODD * len(known):
        return None
    out: list[list[Line]] = []
    for row, p in zip(run, pages):
        if out and open_ and (row[0].text[:1].islower() or out[-1][-1].text.rstrip().endswith((",", " and", " of", " the", "-"))):
            out[-1] = out[-1] + row
        else:
            out.append(list(row))
        open_ = p is None
    return out


def with_signs(row: list[Line]) -> list[Line]:
    """A row of lines with each lone currency sign joined to the number after it and each lone % to the one before."""
    out: list[Line] = []
    for line in row:
        last = out[-1].text.strip() if out else ""
        if last in SIGNS - {"%"} or line.text.strip() == "%" and any(c.isdigit() for c in last):
            a = out.pop()
            line = Line(f"{a.text} {line.text}", union(a.box, line.box), min(a.confidence, line.confidence), line.row, words=(a.words or []) + (line.words or []))
        out.append(line)
    return out


def cells(run: list[list[Line]], cols: list[list[float]], body: float, spans: dict | None = None,
          boxes: dict | None = None) -> list[list[str]]:
    """The table's grid. With `spans`, a line above the first full row that reaches over the middles of several columns, alone
    there, is one cell across them: its place and size go into `spans`."""
    grid: list[list[str]] = []
    middles = [(a + b) / 2 for a, b in cols]
    last, head = 0.0, spans is not None
    run = centred(run, cols, body)
    for row in run:
        close = bool(grid) and top(row) - last < 0.5 * body
        if close and (len(row) == 1 or carries_on(grid[-1], row, cols)):
            for line in row:
                k = column(line, cols)
                grid[-1][k] = f"{grid[-1][k]} {line.text}".strip()
                if boxes is not None:
                    boxes[(len(grid) - 1, k)] = union(boxes.get((len(grid) - 1, k), line.box), line.box)
        else:
            new = [""] * len(cols)
            for line in row:
                k = column(line, cols)
                over = [i for i, m in enumerate(middles) if line.box[0] <= m <= line.box[2]] if head else []
                if len(over) > 1 and all(other is line or column(other, cols) not in over for other in row):
                    k = over[0]
                    spans[(len(grid), k)] = (1, len(over))
                new[k] = f"{new[k]} {line.text}".strip()
                if boxes is not None:
                    boxes[(len(grid), k)] = union(boxes.get((len(grid), k), line.box), line.box)
            grid.append(new)
            head = head and sum(bool(text) for text in new) < 0.6 * len(cols)
        last = bottom(row)
    return grid


def last_row(row: Block, table: Block, body: float) -> bool:
    """Whether pieces side by side right under a table are its last row: each lines up with a column, and the first is no footnote mark."""
    sides = [side for side in table.columns if side is not None]
    if not sides or not table.cells or len(table.columns) != len(table.cells[0]) or not -body < row.box[1] - table.box[3] <= ROW_UNDER * body:
        return False
    level = [min(min(abs(line.box[0] - a), abs(line.box[2] - b)) for a, b in sides) <= ROW_LEVEL * body for line in row.lines]
    return all(level) and not NOTE_SIGN.fullmatch(row.lines[0].text.strip())


def column_sides(boxes: dict, spans: dict, n: int) -> list[tuple[float, float] | None]:
    """From where to where the text of each column's own cells reaches; None for a column without any."""
    sides: list[tuple[float, float] | None] = [None] * n
    for (r, c), box in boxes.items():
        if c < n and spans.get((r, c), (1, 1))[1] == 1:
            sides[c] = (box[0], box[2]) if sides[c] is None else (min(sides[c][0], box[0]), max(sides[c][1], box[2]))
    return sides


def over_grid(lines: list[Line], inner: list[Line], grid: Grid, chances: np.ndarray, body: float, height: int, width: int) -> list[Line]:
    """The lines right above a drawn grid that the page finder sees in the table: headings that stand on the grid, not in it."""
    own, found, top = {id(line) for line in inner}, [], grid.ys[0]
    near = [line for line in lines if id(line) not in own and grid.xs[0] - body < (line.box[0] + line.box[2]) / 2 < grid.xs[-1] + body
            and (line.box[1] + line.box[3]) / 2 < grid.ys[0]]
    for line in sorted(near, key=lambda line: -line.box[3]):
        if top - line.box[3] > CROWN_GAP * body or share(chances, line.box, height, width, "table") < 0.5:
            break
        found.append(line)
        top = min(top, line.box[1])
    return found


def heading_rows(nets: list, inner: list[Line], crown: list[Line], drawn: tuple[list, list], body: float, top: float,
                 columns: int) -> tuple[list[list[str]], dict, list[Line]] | None:
    """The rows the networks make of the headings above a drawn grid, when they see as many columns in the whole table as the grid has."""
    if len(crown) < 2:
        return None
    made = structure(nets, crown + inner, *drawn, body, floor=TABLE_NET_MEMBER)
    if made is None or len(made[0][0]) != columns:
        return None
    cells, spans, _, pieces, boxes = made
    start = {r: [box for (at, _), box in boxes.items() if at == r] for r in range(len(cells))}
    last = next((r for r in range(len(cells)) if any((b + d) / 2 > top for _, b, _, d in start[r])), len(cells))
    first = next((r for r in range(last) if sum(bool(t) for t in cells[r]) > 1), last)
    if first == last or last == len(cells):
        return None
    kept = {(r - first, c): (min(h, last - r), w) for (r, c), (h, w) in spans.items() if first <= r < last}
    known, high = {id(w) for p in pieces for w in p}, min(b for r in range(first, last) for _, b, _, _ in start[r])
    held = [line for line in crown if (line.box[1] + line.box[3]) / 2 > high and any(id(w) in known for w in line.words)]
    return cells[first:last], {at: size for at, size in kept.items() if size != (1, 1)}, held


def shape(cells: list[list[str]]) -> tuple[int, int]:
    return len(cells), len(cells[0])


def own_title(cells: list[list[str]], spans: dict) -> tuple[str, list[list[str]], dict]:
    """The title ("Table 2. ...") that takes the first row of a drawn table, and the table without that row."""
    text = cells[0][0].strip()
    if len(cells) < 3 or any(cells[0][1:]) or spans.get((0, 0), (1, 1))[0] > 1 or not (CAPTION.match(text) and text[:5].lower() == "table"):
        return "", cells, spans
    return text, cells[1:], {(r - 1, c): size for (r, c), size in spans.items() if r}


def has_header(grid: list[list[str]]) -> bool:
    if len(grid) < 3:
        return False
    digit = lambda s: any(c.isdigit() for c in s)
    return not any(digit(c) for c in grid[0]) and sum(any(digit(c) for c in row) for row in grid[1:]) >= 0.5 * (len(grid) - 1)


def merged(boxes: list[Box]) -> list[Box]:
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    boxes[i] = union(a, b)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def grow(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(steps):
        step = out.copy()
        step[1:] |= out[:-1]
        step[:-1] |= out[1:]
        step[:, 1:] |= out[:, :-1]
        step[:, :-1] |= out[:, 1:]
        out = step
    return out


def chart_labels(lines: list[Line], box: Box) -> list[Line] | None:
    within = [line for line in lines if inside(line, box)]
    short = [line for line in within if len(line.text.split()) <= 3 and any(c.isdigit() for c in line.text)]
    rows = rows_of(within)
    if len(short) < 4 or len(short) < 0.6 * len(within) or sum(len(r) > 1 for r in rows) > 0.35 * len(rows):
        return None
    return within


def ground_of(gray: np.ndarray, box: Box, lines: list[Line]) -> np.ndarray:
    """The inside of a box, not a number where text stands."""
    edge = max(4, int(0.04 * min(box[2] - box[0], box[3] - box[1])))
    x0, y0, x1, y1 = (max(0, int(v)) for v in (box[0] + edge, box[1] + edge, box[2] - edge, box[3] - edge))
    part = gray[y0:y1, x0:x1].astype(np.float32)
    for line in lines:
        pad = 0.25 * tall(line)
        part[max(0, int(line.box[1] - pad) - y0):max(0, int(line.box[3] + pad) - y0), max(0, int(line.box[0] - pad) - x0):max(0, int(line.box[2] + pad) - x0)] = np.nan
    return part


def even(part: np.ndarray) -> bool:
    ground = part[~np.isnan(part)]
    return ground.size > 0 and float((np.abs(ground - np.median(ground)) > GROUND[0]).mean()) < GROUND[1]


def page_columns(gray: np.ndarray) -> np.ndarray:
    """Each column's shade over the whole page (every fourth row), kept for the page last asked about."""
    if PAGE_COLUMNS[0] is not gray:
        PAGE_COLUMNS[:] = [gray, np.median(gray[::4], axis=0).astype(np.float32)]
    return PAGE_COLUMNS[1]


def streaky_even(gray: np.ndarray, box: Box, part: np.ndarray) -> bool:
    """Whether the ground of a box on paper with grey streaks down it is even once the page's own streaks are taken off (and then the shade
    of each row, for tinted rows): streaks run the whole height of the page, the bars of a chart do not. Off on pages without streaks: a
    line as dark as ink, as the side of a chart over a table, is none."""
    seen = ~np.isnan(part)
    if seen.sum() < 64:
        return False
    edge = max(4, int(0.04 * min(box[2] - box[0], box[3] - box[1])))
    x0 = max(0, int(box[0] + edge))
    cols = page_columns(gray)[x0:x0 + part.shape[1]]
    if len(cols) != part.shape[1]:
        return False
    paper = cols[np.convolve(cols < np.median(cols) - STREAK_INK, np.ones(7), "same") < 1]
    if not paper.size or np.ptp(paper) < STREAK_RANGE:
        return False
    flat = part - cols[None] + float(np.median(cols))

    def level(p: np.ndarray) -> bool:
        g = p[~np.isnan(p)]
        return float((np.abs(g - np.median(g)) > GROUND[0]).mean()) < STREAK_SHARE

    if level(flat):
        return True
    whole = float(np.median(flat[seen]))
    rows = np.array([np.median(r[~np.isnan(r)]) if (~np.isnan(r)).any() else whole for r in flat], np.float32)
    return level(flat - rows[:, None] + whole)


def only_text(gray: np.ndarray, box: Box, lines: list[Line]) -> bool:
    """Whether a box holds nothing but text on an even ground, as a coloured text box does, or on level bands, as the tinted rows of a table do."""
    part = ground_of(gray, box, lines)
    if min(part.shape) < 8 or np.isnan(part).all():
        return False
    if sum(len(line.text.split()) > 1 for line in lines) >= 2 and even(part):
        return True
    if STREAK_TEXT and len(lines) >= STREAK_LINES and not even(part) and streaky_even(gray, box, part):
        return True
    seen = np.flatnonzero((~np.isnan(part)).any(1))
    rows = np.interp(np.arange(len(part)), seen, np.nanmedian(part[seen], axis=1))
    if np.ptp(rows) < BAND_SHADE or not lines and np.count_nonzero(np.diff(rows > (rows.min() + rows.max()) / 2)) < 3:
        return False
    shade = np.median(part, axis=0) if not lines else np.zeros(part.shape[1])
    rule = np.abs(shade - np.median(shade)) > GROUND[0]
    off, lean = ~np.isnan(part) & ~(rule & (rule.mean() < BAND_RULE)), max(1, round(BAND_LEAN * part.shape[1]))
    for step in (-lean, 0, lean):
        near = rows[np.clip(np.arange(len(rows)) + step, 0, len(rows) - 1)]
        off &= np.abs(part - near[:, None]) > GROUND[0]
    return float(off.sum()) < GROUND[1] * np.count_nonzero(~np.isnan(part))


def seen_pictures(gray: np.ndarray, chances: np.ndarray, lines: list[Line], inked: list[Box]) -> list[Box]:
    """The pictures the page finder sees; and of those that only their ink tells of (`inked`), where it sees neither picture nor table, the
    ones with more in them than an even ground."""
    (height, width), at = gray.shape, chances[NAMES.index("picture")]
    (rows, cols), found = at.shape, []
    cores = [c for c in regions(at > PICTURE_CORE) if (c[2] - c[0]) * (c[3] - c[1]) >= PICTURE_CORE_CELLS]
    for x0, y0, x1, y1 in regions(at > PICTURE_SEEN):
        box = (x0 * width / cols, y0 * height / rows, x1 * width / cols, y1 * height / rows)
        written = sum(inside_share(box, line.box) for line in lines)
        if ((x1 - x0) * (y1 - y0) >= PICTURE_LEAST * rows * cols and written <= PICTURE_TEXT
                and any(x0 <= c[0] and y0 <= c[1] and c[2] <= x1 and c[3] <= y1 for c in cores)):
            found.append(box)
    found = [f for f in found if not any(area_of(other) > area_of(f) and inside_share(f, other) > 0.8 for other in found)]
    for box in inked:
        if (not any(inside_share(box, f) > 0.2 or inside_share(f, box) > 0.5 for f in found) and share(chances, box, height, width, "table") < TABLE_NO_PICTURE
                and not even(ground_of(gray, box, [line for line in lines if inside(line, box)]))):
            found.append(box)
    return found


def told_pictures(chances: np.ndarray, own: np.ndarray, height: int, width: int, lines: list[Line] = ()) -> list[Box]:
    """The pictures of a page: the boxes that the points of a picture tell the page finder for their own block; small ones, such as icons and
    logos, where it is sure of them and no text lies in them."""
    out = []
    for (x0, y0, x1, y1), sure, full in own_blocks(chances[NAMES.index("picture")], own, TOLD[0]):
        box = (max(0.0, x0) * width, max(0.0, y0) * height, min(1.0, x1) * width, min(1.0, y1) * height)
        if sure >= TOLD[1] and full >= TOLD[2] and (area_of(box) >= TOLD[3] * height * width or sure >= SMALL[0]
                and area_of(box) >= SMALL[1] * height * width and sum(inside_share(box, line.box) for line in lines) < SMALL[2]):
            out.append(box)
    return out


def no_receipts(drawings: list[Box], lines: list[Line]) -> list[Box]:
    """The told pictures without those that are parts of a receipt or a bill: what cuts through its rows of texts and amounts, or holds such rows and
    most words of the page."""
    rows = [set(row) for row in amount_rows([line.box for line in lines], [line.text for line in lines], list(range(len(lines))),
                                                 [line.row for line in lines])] if drawings else []
    words = lambda held: sum(len(lines[i].text.split()) for i in held)

    def receipt(box: Box) -> bool:
        held = {i for i, line in enumerate(lines) if inside(line, box)}
        cut = {i for row in rows if row & held and not row <= held for i in row & held}
        return words(cut) > 0.5 * words(held) or sum(row <= held for row in rows) >= RECEIPT_ROWS and words(held) > 0.5 * words(range(len(lines)))

    return [box for box in drawings if not receipt(box)] if rows else drawings


def without_specks(ink: np.ndarray) -> np.ndarray:
    """The cells with ink that have ink beside them too: dirt on a scan stands alone, a drawing goes on."""
    wide = np.pad(ink, 1).astype(np.uint8)
    rows = wide[:-2] + wide[1:-1] + wide[2:]
    return ink & (rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:] > 1)


def pictures(gray: np.ndarray, lines: list[Line], body: float) -> list[Box]:
    """Parts of the page with ink that no text line covers (photos, drawings, unread handwriting), and charts with their labels."""
    height, width = gray.shape
    cell = max(2, -(-max(height, width) // GRID))
    h, w = height // cell, width // cell
    if h < 4 or w < 4:
        return []
    grid = gray[:h * cell, :w * cell].reshape(h, cell, w, cell)
    paper = float(np.percentile(grid.mean(axis=(1, 3)), 90))
    mark, tint = min(160.0, paper - PAPER_DARKER[0]), min(215.0, paper - PAPER_DARKER[1])
    ink = without_specks((grid < mark).mean(axis=(1, 3)) >= 0.04) | ((grid < tint).mean(axis=(1, 3)) >= 0.5)
    text = np.zeros_like(ink)
    for line in lines:
        pad = 0.25 * tall(line)
        x0, y0 = int((line.box[0] - pad) // cell), int((line.box[1] - pad) // cell)
        x1, y1 = int((line.box[2] + pad) // cell) + 1, int((line.box[3] + pad) // cell) + 1
        text[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    ink &= ~text
    found = []
    for x0, y0, x1, y1 in regions(grow(ink)):
        bw, bh = x1 - x0, y1 - y0
        if bw * bh < PICTURE_AREA * h * w or bw < PICTURE_SIDE * w or bh < PICTURE_SIDE * h:
            continue
        if ink[y0:y1, x0:x1].mean() < PICTURE_INK or text[y0:y1, x0:x1].mean() > PICTURE_TEXT:
            continue
        if (x0 == 0 or y0 == 0 or x1 == w or y1 == h) and max(bw / bh, bh / bw) > 6:
            continue
        found.append((float(x0 * cell), float(y0 * cell), float(x1 * cell), float(y1 * cell)))
    for x0, y0, x1, y1 in regions(grow(ink, 2)):
        if not CHART_AREA * h * w <= (x1 - x0) * (y1 - y0) <= 0.6 * h * w:
            continue
        pad = 1.5 * body
        box = trimmed((x0 * cell - pad, y0 * cell - pad, x1 * cell + pad, y1 * cell + pad), lines)
        labels = chart_labels(lines, box) if box else None
        if labels:
            found.append(span(labels + [Line("", (float(x0 * cell), float(y0 * cell), float(x1 * cell), float(y1 * cell)), 1.0)]))
    kept = []
    for box in merged(found):
        box = trimmed(box, lines)
        if not box or (box[2] - box[0]) * (box[3] - box[1]) < PICTURE_AREA * height * width:
            continue
        if box[2] - box[0] >= 5 * (box[3] - box[1]) and any(
                box[1] <= (line.box[1] + line.box[3]) / 2 <= box[3] and line.box[2] >= box[0] - 2 * tall(line)
                and line.box[0] <= box[2] + 2 * tall(line) for line in lines):
            continue
        at_edge = min(box[0], box[1]) <= 2 * cell or box[2] >= width - 2 * cell or box[3] >= height - 2 * cell
        kept.append(box if at_edge else with_labels(box, lines, body))
    return merged(kept)


def label(line: Line) -> bool:
    return len(line.text.split()) <= 4 and any(c.isdigit() for c in line.text)


def with_labels(box: Box, lines: list[Line], body: float) -> Box:
    """A chart's box grown over the number labels around it (axis values, data labels)."""
    for _ in range(3):
        pad = LABEL_REACH * body
        reach = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
        near = [line for line in lines if inside(line, reach) and not inside(line, box) and label(line)]
        if len(near) < 3 and sum(label(line) for line in lines if inside(line, box)) < 3 or not near:
            break
        box = span(near + [Line("", box, 1.0)])
    return box


def inside(line: Line, box: Box) -> bool:
    return box[0] <= (line.box[0] + line.box[2]) / 2 <= box[2] and box[1] <= (line.box[1] + line.box[3]) / 2 <= box[3]


def trimmed(box: Box, lines: list[Line]) -> Box | None:
    """The box cut back so that no line of running text (five words or more) stays inside it."""
    x0, y0, x1, y1 = box
    for line in sorted(lines, key=lambda line: line.box[1]):
        if len(line.text.split()) < 5 or not inside(line, (x0, y0, x1, y1)):
            continue
        if (line.box[1] + line.box[3]) / 2 > (y0 + y1) / 2:
            y1 = min(y1, line.box[1])
        else:
            y0 = max(y0, line.box[3])
    return (x0, y0, x1, y1) if y1 > y0 else None


def clearance(a: Box, b: Box) -> float:
    """How far two boxes stand from each other, across or down, whichever is more."""
    return max(0.0, a[0] - b[2], b[0] - a[2], a[1] - b[3], b[1] - a[3])


def over_labels(figures: list[Block], lines: list[Line], known: Known, facts: Facts, others: list[Box], body: float) -> None:
    """Charts and drawings grown over the labels just outside them, as far as no other text, picture or table (`others`) comes into them. A label that
    tells another box belongs to a picture that was not found, and stays outside."""
    charts = [f for f in figures if len(f.lines) >= LABELS[0] and share(facts.chances, f.box, *facts.gray.shape, "picture") >= LABELS[1]]
    held = {id(line) for f in figures for line in f.lines}
    out = [line for line in lines if id(line) not in held and not any(inside(line, f.box) for f in figures)]
    seen, _, told = facts.of(out)
    if told is None or not charts:
        return
    sure = [known.chance([line], "picture") if there[NAMES.index("picture")] >= LABEL_SEEN else 0.0 for line, there in zip(out, seen)]
    kept, pairs = others + [line.box for line, chance in zip(out, sure) if chance < LABEL_SURE[0]], []
    for line, chance, (*own, _) in zip(out, sure, told):
        for f in charts if chance >= LABEL_SURE[0] else []:
            whole = union(f.box, line.box)
            shared = overlap(own, whole)
            if (shared >= LABEL_BOX[0] * (area_of(own) + area_of(whole) - shared)
                    or chance >= LABEL_SURE[1] and shared >= LABEL_BOX[1] * area_of(own)):
                pairs.append([clearance(line.box, f.box), len(pairs), line, f])
    most = {id(f): LABEL_GROWTH * area_of(f.box) for f in charts}
    while pairs:
        far, _, line, f = min(pairs)
        if far > LABEL_NEAR * body:
            break
        pairs, whole = [pair for pair in pairs if pair[2] is not line], union(f.box, line.box)
        near = kept + [g.box for g in figures if g is not f]
        if area_of(whole) <= most[id(f)] and all(overlap(whole, box) <= overlap(f.box, box) + 0.1 * area_of(box) for box in near):
            f.box, f.lines = whole, [one for one in lines if inside(one, whole) or any(one is own for own in f.lines)]
            for pair in pairs:
                if pair[3] is f:
                    pair[0] = clearance(pair[2].box, whole)


def with_frame(gray: np.ndarray, box: Box, others: list[Box]) -> Box:
    """The box of a picture with the ink just outside its edges, such as a frame drawn round it, and a little paper, up to the nearest other box."""
    look, share, dark, pale = CUT_LOOK
    x0, y0, x1, y1 = (int(v) for v in (max(0, box[0]), max(0, box[1]), min(gray.shape[1], box[2]), min(gray.shape[0], box[3])))
    free = [int(look * max(gray.shape))] * 4
    for a0, b0, a1, b1 in others:
        if min(b1, y1) > max(b0, y0):
            free[0] = min(free[0], x0 - a1) if a0 < x0 else free[0]
            free[2] = min(free[2], a0 - x1) if a1 > x1 else free[2]
        if min(a1, x1) > max(a0, x0):
            free[1] = min(free[1], y0 - b1) if b0 < y0 else free[1]
            free[3] = min(free[3], b0 - y1) if b1 > y1 else free[3]
    left, up, right, down = (max(0, int(v)) for v in free)
    paper = np.percentile(gray[::4, ::4], 80)

    def reach(band: np.ndarray) -> int:  # rows of points, the nearest to the box first
        if not band.size:
            return 0
        grey = band.mean(axis=1)
        rows = np.flatnonzero(((band < paper - dark).mean(axis=1) >= share) | (grey < grey.max() - pale))
        return min(len(band), (int(rows[-1]) + 1 if len(rows) else 0) + CUT_MARGIN)

    return (x0 - reach(gray[y0:y1, max(0, x0 - left):x0].T[::-1]), y0 - reach(gray[max(0, y0 - up):y0, x0:x1][::-1]),
            x1 + reach(gray[y0:y1, x1:x1 + right].T), y1 + reach(gray[y1:y1 + down, x0:x1]))


def data_uri(image: Image.Image, box: Box) -> str:
    x0, y0, x1, y1 = (int(v) for v in box)
    crop = image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)))
    if crop.width > PICTURE_WIDTH:
        crop = crop.resize((PICTURE_WIDTH, max(1, round(crop.height * PICTURE_WIDTH / crop.width))), Image.LANCZOS)
    buffer = io.BytesIO()
    crop.convert("RGB").save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def joins(block: Block, line: Line, body: float, size: dict[int, float], weight: dict[int, float]) -> bool:
    prev = block.lines[-1]
    small = min(tall(prev), tall(line))
    a, b = size.get(id(prev), 1.0), size.get(id(line), 1.0)
    if max(a, b) > SAME_SIZE * min(a, b) and max(tall(prev), tall(line)) > SAME_SIZE * small:
        return False
    u, v = weight.get(id(prev), 1.0), weight.get(id(line), 1.0)
    if min(u, v) > 0 and max(u, v) / min(u, v) > WEIGHT_CHANGE:
        return False
    if BULLET.match(line.text) or CAPTION.match(line.text):
        return False
    ends = prev.text.rstrip()[-1:] in ".!?:;"
    if len(block.lines) == 1 and section(prev.text) and not ends and line.text[:1].isupper():
        return False
    gap = line.box[1] - prev.box[3]
    if gap < -0.6 * small:
        return (len(block.lines) > 1 and not ends and line.text[:1].islower() and line.box[0] >= prev.box[2] - body
                and max(a, b) <= 1.15 * min(a, b))
    if gap > JOIN * small or across(block.box, line.box) <= 0:
        return False
    if len(block.lines) > 1:
        gaps = [d.box[1] - c.box[3] for c, d in zip(block.lines, block.lines[1:]) if d.box[1] > c.box[1]]
        if gaps and gap > max(1.6 * max(gaps) + 0.15 * small, 0.45 * small):
            return False
    return not (ends and (prev.box[2] < block.box[2] - 2.5 * body or line.box[0] > block.box[0] + 1.2 * body))


def section(text: str) -> bool:
    return SECTION.match(text) is not None and not ORDERED.match(text) and len(text.split()) <= 9


def furniture(block: Block, height: float) -> str | None:
    words = block.text.split()
    top_band, foot_band = block.box[3] <= EDGE * height, block.box[1] >= (1 - EDGE) * height
    folio = FOLIO.match(block.text) and (block.box[3] <= FOLIO_EDGE * height or block.box[1] >= (1 - FOLIO_EDGE) * height)
    if top_band and not folio and len(words) <= 10 and (block.size >= HEADING or block.size * block.weight >= LOOK):
        return None
    if (top_band or foot_band) and len(words) <= 12 or folio:
        return "head" if block.box[1] < height / 2 else "foot"
    return None


def running(block: Block, known: Known, height: float) -> str | None:
    """Whether a block is a running head or foot, as the line network sees it; where it is in doubt the place on the page decides."""
    head, foot = known.chance(block.lines, "header"), known.chance(block.lines, "footer")
    if head + foot >= LINE_RUNNING:
        if block.size >= HEADING and known.chance(block.lines, "heading", "title", told=known.seen) \
                > known.chance(block.lines, "header", "footer", told=known.seen):
            return None
        return "head" if head >= foot else "foot"
    if LONE_NUMBERS and (len(block.lines) == 1 or block.kind == "row"):
        _, y0, _, y1 = block.box
        row = [line for line in known.lines if min(y1, line.box[3]) - max(y0, line.box[1]) >= 0.5 * min(y1 - y0, tall(line))]
        rest = [line for line in known.lines if not any(line is own for own in row)]
        if outermost(span(row or block.lines), rest) and numbered_end(row, rest):
            return "head" if block.box[1] < height / 2 else "foot"
    lone = LONE_NUMBERS and FOLIO.match(block.text) and outermost(block.box, [line for line in known.lines if not inside(line, block.box)])
    return furniture(block, height) if head + foot >= LINE_NOT_RUNNING or lone else None


def numbered_end(row: list[Line], rest: list[Line]) -> bool:
    """Whether a row begins or ends with a lone number far from its other words, as a page number stands beside a running title; where more
    lone numbers stand above each other there, it is a row of a table or of a contents page."""
    words = sorted((word for line in row for word in line.words or [line]), key=lambda word: word.box[0])
    if len(words) < 2 or sum(c.isalpha() for line in row for c in line.text) < 3:
        return False
    high = min(tall(line) for line in row)
    for own, side, gap in ((words[-1], 2, words[-1].box[0] - words[-2].box[2]), (words[0], 0, words[1].box[0] - words[0].box[2])):
        if gap >= FOLIO_GAP * high and own.text.strip().isdigit() and len(own.text.strip()) <= 4:
            ends = [(line.words or [line])[-1 if side else 0] for line in rest]
            if not any(abs(end.box[side] - own.box[side]) <= high and end.text.strip().isdigit() for end in ends):
                return True
    return False


def long_rules(drawn: tuple[list, list], units: list[Box], body: float) -> list[Box]:
    """The long lines drawn on a page outside its tables and frames, such as the one between two columns."""
    boxes = [(x0, y - 1, x1, y + 1) for y, x0, x1 in drawn[0]] + [(x - 1, y0, x + 1, y1) for x, y0, y1 in drawn[1]]
    middle = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) >= LONG_RULE * body
            and not any(u[0] <= middle(b)[0] <= u[2] and u[1] <= middle(b)[1] <= u[3] for u in units)] if LONG_RULE else []


def in_pairs(rows: list[list[Line]]) -> set[int]:
    """The rows of two texts far apart that stand one below the other between the same edges, as names and their addresses do: each is read by itself."""
    def alike(a: list[Line], b: list[Line]) -> bool:
        high = min(tall(line) for line in a + b)
        return len(a) == len(b) == 2 and max(gap(a) / high, gap(b) / high) >= FAR_ROWS and min(gap(a), gap(b)) >= high \
            and abs(a[1].box[2] - b[1].box[2]) <= 0.6 * high and abs(a[0].box[0] - b[0].box[0]) <= high and -0.5 * high <= b[0].box[1] - a[0].box[3] <= high
    gap = lambda row: row[1].box[0] - row[0].box[2]
    return {k + d for k, (a, b) in enumerate(zip(rows, rows[1:])) if alike(a, b) for d in (0, 1)}


def with_amounts(rows: list[list[Line]]) -> set[int]:
    """The rows that end in an amount, as on a receipt."""
    lines = [line for row in rows for line in row]
    at = [k for k, row in enumerate(rows) for _ in row]
    found = amount_rows([line.box for line in lines], [line.text for line in lines], list(range(len(lines))), at)
    return {at[row[0]] for row in found if len({at[i] for i in row}) == 1}


def outermost(box: Box, others: list[Line]) -> bool:
    """Whether a box stands above or below all the other lines of its page."""
    _, y0, _, y1 = box
    half = (y1 - y0) / 2
    return all(line.box[3] <= y0 + half for line in others) or all(line.box[1] >= y1 - half for line in others)


def known_heading(block: Block, known: Known) -> bool:
    """Whether a block is a heading, as the line network sees it; a letter of an index or a long sentence only where the network is surer."""
    if BULLETED.match(block.text) or SOURCE.match(block.text) or FORMULA.search(block.text) or known.chance(block.lines, "picture", told=known.seen) >= PICTURED:
        return False
    odd = len(block.text.split()) > 30 or sum(c.isalpha() for c in block.text) < 2
    return known.heading(block) >= (ODD_HEADING if odd else LINE_HEADING)


def heading(block: Block) -> bool:
    words = block.text.split()
    if not words or len(words) > 20 or len(block.lines) > 3 or sum(c.isalpha() for c in block.text) < 3:
        return False
    if block.text[-1] in ".,;":
        return False
    if block.text[-1] == ":" and (len(block.lines) > 1 or len(words) > 6 or block.weight < BOLD and block.size * block.weight < LOOK):
        return False
    if block.size >= HEADING or (block.size * block.weight >= LOOK and len(words) <= 10):
        return True
    caps = block.text.upper() == block.text and len(words) <= 10
    numbered = NUMBERED.match(block.text) is not None and len(words) <= 14
    if len(block.lines) == 1 and section(block.text):
        return True
    return (block.weight >= BOLD and len(words) <= 14) or (caps and numbered) or ((caps or numbered) and block.weight >= 1.2)


def role_heading(block: Block, chances: np.ndarray | None, height: int, width: int) -> bool:
    if block.text[:1] in "—–-":
        return False
    if chances is None:
        return heading(block)
    head = share(chances, block.box, height, width, "heading", "title")
    words = block.text.split()
    if head >= ROLE_HEADING and words and len(words) <= 20 and len(block.lines) <= 3 and sum(c.isalpha() for c in block.text) >= 3:
        return True
    return head >= ROLE_NOT_HEADING and heading(block)


def head_rows(row: list[Line], chances: np.ndarray, height: int, width: int, known: Known | None = None) -> list[list[Line]]:
    if len(row) < 2:
        return [row]
    chance = [known.chance([line], "heading", "title") if known else share(chances, line.box, height, width, "heading", "title") for line in row]
    heads = [c >= ROLE_HEADING for c in chance]
    if all(heads) and any(b.box[0] - a.box[2] > HEADS_APART * max(tall(a), tall(b)) and not HEAD_NUMBER.fullmatch(a.text.strip())
                          for a, b in zip(row, row[1:])):
        return [[line] for line in row]
    if all(heads):
        return [[Line(" ".join(line.text for line in row), span(row), min(line.confidence for line in row), row[0].row,
                      words=[w for line in row for w in line.words])]]
    if not any(heads):
        return [row]
    named = all(len(line.text.split()) >= 2 and sum(c.isalpha() for c in line.text) >= 6 for line, h in zip(row, heads) if h)
    rest = [line for line, h in zip(row, heads) if not h]
    plain = all(c < 0.2 for c, h in zip(chance, heads) if not h) and not all(FOLIO.match(line.text.strip()) for line in rest)
    return [[line] for line in row] if named and plain else [row]


def role_break(block: Block, line: Line, chances: np.ndarray | None, height: int, width: int) -> bool:
    if chances is None:
        return False
    a = share(chances, block.lines[-1].box, height, width, "heading", "title")
    b = share(chances, line.box, height, width, "heading", "title")
    return max(a, b) >= ROLE_HEADING and min(a, b) < ROLE_NOT_HEADING


def bullet_row(row: list[Line]) -> list[Line]:
    """A row that starts with a bullet or a section number read as its own piece, as one line (or, for a bullet before table cells, the cells)."""
    sign = row[0]
    if len(row) == 2 and NUMBER_ONLY.fullmatch(sign.text.strip()) and row[1].text.strip()[:1].isupper():
        return [Line(f"{sign.text.strip()} {row[1].text.strip()}", span(row), min(line.confidence for line in row), sign.row)]
    if sign.text.strip() not in BULLET_SIGNS or sign.box[2] - sign.box[0] > 2 * tall(sign):
        return row
    if len(row) > 2:
        return row[1:]
    return [Line(f"• {row[1].text.strip()}", span(row), min(line.confidence for line in row), sign.row)]


def dotted(gray: np.ndarray, line: Line, covered: list[Box], listed: float = 0.0) -> str:
    """A dot or ring just left of the line that no text line covers: a bullet the reader did not keep. Specks beside it do not count."""
    h = tall(line)
    x0, x1 = int(max(0, line.box[0] - 2.5 * h)), int(max(0, line.box[0] - 0.15 * h))
    y0, y1 = int(max(0, line.box[1])), int(line.box[3])
    if x1 - x0 < 3 or y1 - y0 < 3 or any(across(box, (x0, y0, x1, y1)) > 0 and box[1] < y1 and y0 < box[3] for box in covered):
        return ""
    window = gray[y0:y1, x0:x1]
    dark = window < DOT_INK * float(np.median(window))
    marks = [m[:5] for m in components(dark)]
    marks = [m for m in marks if m[4] >= DOT_SPECK * max(4, max(n[4] for n in marks))]
    if len(marks) != 1:
        return ""
    left, top, right, bottom, ink = marks[0]
    bw, bh, small = right - left + 1, bottom - top + 1, 0.12 if listed >= DOT_LISTED else DOT_SMALL
    if not (small * h <= min(bw, bh) and max(bw, bh) <= 0.6 * h and 0.6 <= bw / bh <= 1.6 and 0.25 * (y1 - y0) <= (top + bottom + 1) / 2 <= 0.8 * (y1 - y0)):
        return ""
    if ink >= 0.55 * bw * bh:
        return "•"
    hollow = dark[top + bh // 3:bottom + 1 - bh // 3, left + bw // 3:right + 1 - bw // 3]
    return "◦" if min(bw, bh) >= RING_SMALL * h and 0.8 <= bw / bh <= 1.25 and ink >= 0.25 * bw * bh and hollow.size and hollow.mean() < 0.1 else ""


def page_lean(gray: np.ndarray, lines: list[Line]) -> float:
    """How much the lines of a page sink from left to right (0.01: one pixel in a hundred): the usual slope of the lines read, then
    the slope near it at which the rows of ink stand out most."""
    wide = []
    for line in lines:
        (ax, ay), (bx, by) = line.polygon[:2]
        if bx - ax > 4 * tall(line):
            wide.append(((by - ay) / (bx - ax), bx - ax))
    wide.sort()
    half = np.cumsum([w for _, w in wide])
    start = wide[int(np.searchsorted(half, half[-1] / 2))][0] if wide else 0.0
    small = np.asarray(Image.fromarray(gray).reduce(2), np.float32)
    ink = small < np.percentile(small, 80) - 40
    ys, xs = np.nonzero(ink[1:] & ~ink[:-1])
    if len(ys) < 500:
        return start
    xs = xs - small.shape[1] / 2

    def sharp(slope: float) -> float:
        at = np.round(ys - slope * xs).astype(np.int64)
        return float((np.diff(np.bincount(at - at.min())) ** 2).sum())

    steps = [start + k * LEAN_STEP for k in range(-LEAN_STEPS, LEAN_STEPS + 1)]
    best = int(np.argmax([sharp(slope) for slope in steps]))
    if best in (0, len(steps) - 1):
        return start
    slope = max((steps[best] + k * LEAN_STEP / 5 for k in range(-4, 5)), key=sharp)
    return slope if sharp(slope) > LEAN_GAIN * sharp(start) else start


def turned_line(line: Line, to) -> Line:
    """A line of text on the page turned by `to`: along its own slope when it has one, else moved as it is."""
    (ax, ay), (bx, by) = line.polygon[:2]
    if abs(by - ay) > 0.5 or abs(bx - ax) < 1:
        words = [replace(w, polygon=points, box=around(points)) for w in line.words for points in [to(w.polygon or corners(w.box))]]
        points = to(line.polygon)
        return replace(line, polygon=points, box=around(points), words=words)
    x, y = (line.box[0] + line.box[2]) / 2, (line.box[1] + line.box[3]) / 2
    (u, v), = to([(x, y)])
    moved = lambda one: {"box": (one.box[0] + u - x, one.box[1] + v - y, one.box[2] + u - x, one.box[3] + v - y),
                         "polygon": [(a + u - x, b + v - y) for a, b in one.polygon]}
    return replace(line, **moved(line), words=[replace(w, **moved(w)) for w in line.words])


def around(points: list[tuple[float, float]]) -> Box:
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def upright(image: Image.Image | np.ndarray) -> Image.Image:
    return Image.fromarray(image) if isinstance(image, np.ndarray) else ImageOps.exif_transpose(image)


def layout(image: Image.Image | np.ndarray, lines: list[Line], words: dict | None = None, roles: Roles | None = None,
           nets: list | None = None, line_nets: list | None = None) -> list[Block]:
    """The blocks of one page in reading order, from its picture and the lines read on it."""
    picture = upright(image)
    gray = np.asarray(picture.convert("L"))
    slope = page_lean(gray, lines) if lines else 0.0
    if abs(slope) < LEVEL_FROM:
        return level_layout(lambda box: data_uri(picture, box), gray, lines, words, roles, nets, line_nets)
    angle = float(np.degrees(np.arctan(slope)))
    level = turn(gray, angle)
    there = lambda points: turn_back(points, -angle, gray.shape, level.shape)
    back = lambda points: turn_back(points, angle, level.shape, gray.shape)

    def cut_out(box: Box) -> str:
        page = picture if picture.mode == "RGB" else picture.convert("RGB")
        fill = tuple(int(v) for v in np.median(np.asarray(page.reduce(8)).reshape(-1, 3), 0))
        x0, y0, x1, y1 = max(0, int(box[0]) - 4), max(0, int(box[1]) - 4), min(level.shape[1], int(box[2]) + 4), min(level.shape[0], int(box[3]) + 4)
        (x, y), (ax, ay), (bx, by) = back([(x0, y0), (x0 + 1, y0), (x0, y0 + 1)])
        part = page.transform((x1 - x0, y1 - y0), Image.AFFINE, (ax - x, bx - x, x, ay - y, by - y, y), Image.BICUBIC, fillcolor=fill)
        return data_uri(part, (0, 0, x1 - x0, y1 - y0))

    moved = [turned_line(line, there) for line in lines]
    first = {id(b): a for a, b in zip(lines, moved)}
    blocks = level_layout(cut_out, level, moved, words, roles, nets, line_nets)
    for b in blocks:
        b.box = around(back(corners(b.box)))
        b.lines = [first.get(id(line)) or turned_line(line, back) for line in b.lines]
    return blocks


def with_open_side(grid: Grid, lines: list[Line], marks: list[Box], body: float) -> Grid:
    """The grid with one more column at a side whose drawn line was not found: text stands there beside a good part of the grid's own lines
    of text, within the table as the page finder sees it (`marks`)."""
    top, bottom, across = grid.ys[0], grid.ys[-1], lambda line: (line.box[0] + line.box[2]) / 2
    for mark in marks:
        if overlap(grid.box, mark) < SIDE_TABLE * area_of(grid.box):
            continue
        level = [line for line in lines if top < (line.box[1] + line.box[3]) / 2 < bottom and mark[0] - body < across(line) < mark[2] + body]
        rows = visual_lines([line for line in level if grid.xs[0] <= across(line) <= grid.xs[-1]])
        for own in ([line for line in level if across(line) < grid.xs[0]], [line for line in level if across(line) > grid.xs[-1]]):
            if len(visual_lines(own)) >= max(SIDE_ROWS[0], SIDE_ROWS[1] * len(rows)):
                left, _, right, _ = span(own)
                xs = [left - 0.3 * body, *grid.xs] if left < grid.xs[0] else [*grid.xs, right + 0.3 * body]
                grid = replace(grid, xs=xs, box=(min(xs[0], grid.box[0]), grid.box[1], max(xs[-1], grid.box[2]), grid.box[3]))
    return grid


def through_edges(lines: list[Line], xs: list[float], ys: list[float], body: float) -> set[tuple[int, int]]:
    """The cells (row, column) out of which a line of text runs on into the next column with no more than a word's space."""
    found = set()
    for line in lines:
        row = bisect_right(ys, (line.box[1] + line.box[3]) / 2) - 1
        words = sorted(line.words or [], key=lambda w: w.box[0])
        for a, b in zip(words, words[1:]):
            c, d = (bisect_right(xs, (w.box[0] + w.box[2]) / 2) - 1 for w in (a, b))
            if d == c + 1 and b.box[0] - a.box[2] < WORD_SPACE * body:
                found.add((row, c))
    return found


def bears_out(grid: Grid, inner: list[Line], lines: list[Line], marks: list[Box], nets: list | None, drawn: tuple[list, list], body: float,
              most: float = FAINT_APART) -> bool:
    """Whether a grid made of faint lines and shaded cells holds all of the table the page finder marked there, and the table
    networks agree with its cells. Row edges they find missing are added to it."""
    if not nets:
        return False
    for box in marks:
        if overlap(grid.box, box) > 0.5 * min(area_of(grid.box), area_of(box)):
            marked = [line for line in lines if grid_inside(line, box)]
            if sum(not grid_inside(line, grid.box) for line in marked) > FAINT_OUTSIDE * len(marked):
                return False
    whole, inner = inner, [part for line in inner for part in cut_at(line, grid.xs)]
    apart, edges, beside, below = second_look(nets, inner, *drawn, body, grid.xs, grid.ys)
    if edges:
        grid.across += [(y, grid.xs[0], grid.xs[-1]) for y in edges]
        grid.ys = sorted(grid.ys + edges)
        apart, _, beside, below = second_look(nets, inner, *drawn, body, grid.xs, grid.ys)
    xs, ys = grid.xs, grid.ys
    through = through_edges(whole, xs, ys, body)
    grid.down += [(xs[c + 1], ys[r], ys[r + 1]) for r, c in beside if 0 <= r < len(ys) - 1 and 0 <= c < len(xs) - 2 and (r, c) not in through]
    grid.across += [(ys[r + 1], xs[c], xs[c + 1]) for r, c in below if 0 <= r < len(ys) - 2 and 0 <= c < len(xs) - 1]
    return apart <= most


def in_rows_of(lines: list[Line], order: list[list[int]]) -> list[Line]:
    return [replace(lines[i], row=r) for r, group in enumerate(order) for i in group]


def as_one_table(areas: list[list[list[Line]]], lines: list[Line], boxes: list[Box]) -> list[list[list[Line]]]:
    """The tables' rows with the lines in the boxes as one table."""
    mine = [line for line in lines if any(inside(line, box) for box in boxes)]
    ids = {id(line) for line in mine}
    areas = [[row for row in ([line for line in row if id(line) not in ids] for row in area) if row] for area in areas]
    return [area for area in areas if area] + ([table_lines(mine)] if mine else [])


def level_layout(cut_out: Callable[[Box], str], gray: np.ndarray, lines: list[Line], *more) -> list[Block]:
    """The blocks of a level page (`page_blocks`); on a typewritten one, words with one blank between them stay together."""
    with typed(lines):
        return page_blocks(cut_out, gray, lines, *more)


def page_blocks(cut_out: Callable[[Box], str], gray: np.ndarray, lines: list[Line], words: dict | None = None, roles: Roles | None = None,
                nets: list | None = None, line_nets: list | None = None, one_table: list[Box] | None = None) -> list[Block]:
    """The blocks of a level page; `one_table`: the boxes of lines known to make one table."""
    height, width = gray.shape
    lines = in_order([line for line in lines if line.text.strip()], width)
    chances, edges = roles.look(gray, [w.box for line in lines for w in (line.words or [line])]) if roles is not None else (None, None)
    table_edges, own_edges = (None, None) if edges is None else (edges[:4], edges[4:8] if len(edges) >= 8 else None)
    plain = [without_leaders(line, gray) for line in lines]
    listed = sum(a is not b for a, b in zip(plain, lines)) >= CONTENTS_ROWS[1] or any(CONTENTS_TITLE.fullmatch(line.text.strip()) for line in lines)
    led = {new.box for new, old in zip(plain, lines) if new is not None and new is not old and page_number(new.words[-1].text)}
    led = led if len(led) >= CONTENTS_ROWS[1] else set()
    lines = [line for line in plain if line is not None]
    body = body_height(lines)
    drawn = rules(gray, body)
    marks = table_boxes(chances, table_edges, height, width) if chances is not None else []
    facts = Facts(gray, chances, own_edges) if chances is not None else None
    drawings = no_receipts(told_pictures(chances, own_edges, height, width, lines), lines) if own_edges is not None else None
    if facts is not None:
        units, as_read = marks + frames(*drawn, body, width * height), {line.box: line.row for line in lines}
        lines = in_rows_of(lines, page_order([line.box for line in lines], [line.text for line in lines], units, width))
        if getattr(line_nets, "order", None) and own_edges is not None:
            seen, looks, told = facts.of(lines)
            ahead = tell_order(line_nets.order, lines, seen, looks, height, width, told)
            if ahead is not None:
                boxes, texts = [line.box for line in lines], [line.text for line in lines]
                place = ends(seen[:, NAMES.index("header")], seen[:, NAMES.index("footer")]) if PAGE_ENDS else None
                lines = in_rows_of(lines, told_order(ahead, boxes, texts, units, body, alike(told), place, drawings, long_rules(drawn, units, body),
                                                            [as_read[box] for box in boxes]))
    lines = unbroken(lines)
    known = Known(line_nets, gray, lines, chances, own_edges, facts) if line_nets and chances is not None and lines else None
    ruled: list[Block] = []
    tabled = [box for box in marks if share(chances, box, height, width, "table") >= share(chances, box, height, width, "picture")]
    candidates = grids(gray, body, [w.box for line in lines for w in (line.words or [line])], drawn)
    for grid in candidates:
        if any(overlap(grid.box, t.box) > 0.5 * area_of(grid.box) for t in ruled):
            continue
        if any(inside_share(grid.box, box) > 0.8 and area_of(grid.box) < GRID_PART * area_of(box) for box in tabled):
            continue
        grid = with_open_side(grid if grid.faint else with_bands(grid, lines, body), lines, marks, body)
        whole = any(not g.faint and overlap(g.box, grid.box) > FIRM_WHOLE * area_of(grid.box) for g in candidates)
        most = FAINT_APART if whole else FAINT_PIECES
        inner = [line for line in lines if grid_inside(line, (grid.xs[0], grid.ys[0], grid.xs[-1], grid.ys[-1]))]
        if grid.faint and (chances is None or share(chances, grid.box, height, width, "picture") > share(chances, grid.box, height, width, "table")
                           or len(inner) < sum(grid_inside(line, grid.box) for line in lines) or not bears_out(grid, inner, lines, marks, nets, drawn, body, most)):
            continue
        made, sides = grid_cells(grid, inner, body), list(zip(grid.xs, grid.xs[1:]))
        if made is not None and len(grid.xs) == 2 and (side_by_side(inner) or len(inner) > len(grid.ys) - 1
                                                       or not listing([row[0] for row in made[0]], ONE_COLUMN_WORDS)):
            made = None
        heads = None
        if made is not None and nets:
            lacking, heads = grid_look(nets, inner, *drawn, body, grid.xs, grid.ys)
            learned = net_cells(nets, inner, drawn, body) if len(grid.xs) > 2 and (lacking or odd_shaped(grid, inner, body)) else None
            if learned is not None and (lacking or shape(learned[0]) == shape(made[0])):
                made, heads, sides = learned[:2], learned[2], column_sides(learned[3], learned[1], len(learned[0][0]))
        if (FORM_TABLES and made is None and nets and chances is not None and not grid.faint and with_heading(grid, inner)
                and share(chances, grid.box, height, width, "picture") <= GRID_PICTURE
                and not any(overlap(grid.box, box) > 0.5 * area_of(grid.box) for box in marks)):
            learned = net_cells(nets, inner, drawn, body)
            if learned is not None:
                made, heads, sides = learned[:2], learned[2], column_sides(learned[3], learned[1], len(learned[0][0]))
        if made is not None and chances is not None and len(grid.ys) - 1 <= GRID_UNSURE_ROWS \
                and share(chances, grid.box, height, width, "table") < GRID_UNSURE:
            made = None
        pictured = share(chances, grid.box, height, width, "picture")
        if made is None or (pictured > GRID_PICTURE and share(chances, grid.box, height, width, "table") < ROLE_KEEP_TABLE
                            and grid_filled(*made) < GRID_FILLED):
            continue
        table = Block("table", inner, grid.box)
        table.caption, table.cells, table.spans = own_title(*made)
        table.above = bool(table.caption)
        table.header = has_header(table.cells) if heads is None else max(0, heads - bool(table.caption))
        if MOVE_DOLLARS:
            table.cells = moved_dollars(table.cells)
        if nets and chances is not None and not table.caption:
            crown = heading_rows(nets, inner, over_grid(lines, inner, grid, chances, body, height, width), drawn, body, grid.ys[0], len(table.cells[0]))
            if crown is not None:
                rows, spans, held = crown
                table.spans = spans | {(r + len(rows), c): size for (r, c), size in table.spans.items()}
                table.cells, table.header, table.lines = rows + table.cells, len(rows) + table.header, inner + held
                for line in held:
                    table.box = union(table.box, line.box)
        table.columns = sides if len(sides) == len(table.cells[0]) else []
        ruled.append(table)
    taken = {id(line) for t in ruled for line in t.lines}
    lines = [line for line in lines if id(line) not in taken]
    if drawings is None:
        drawings = pictures(gray, lines, body)
        if chances is not None:
            drawings = seen_pictures(gray, chances, lines, drawings)
    figures = [Block("figure", box=box) for box in drawings
               if not any(overlap(box, t.box) > 0.5 * max(1.0, (box[2] - box[0]) * (box[3] - box[1])) for t in ruled)]
    if chances is not None:
        figures = [Block("figure", box=box) for box in (beside_tables(f.box, marks, chances, height, width) for f in figures) if box]
    for f in figures:
        f.lines = [line for line in lines if inside(line, f.box)]
        f.box = without_edges(f.box, [line.box for line in lines if not inside(line, f.box)])
    if chances is not None:
        figures = [f for f in figures if len(f.lines) < 3 or share(chances, f.box, height, width, "table") < TABLE_NO_PICTURE]
    figures = [f for f in figures if share(chances, f.box, height, width, "picture") >= SURE_PICTURE
               and sum(len(line.text.split()) for line in f.lines) < PICTURE_WORDS or not only_text(gray, f.box, f.lines)]
    if known and figures:
        over_labels(figures, lines, known, facts, [t.box for t in ruled] + marks, body)
    for f in figures:
        f.text = " ".join(line.text for line in f.lines)
        f.picture = cut_out(with_frame(gray, f.box, [line.box for line in lines if not inside(line, f.box)] + [g.box for g in figures if g is not f]))
    taken = {id(line) for f in figures for line in f.lines}
    lines = [line for line in lines if id(line) not in taken]

    boxes = [line.box for line in lines]

    def tidy(rows: list[list[Line]], area: dict[int, int]) -> list[list[Line]]:
        out, paired = [], with_amounts(rows) | (in_pairs(rows) if FAR_ROWS else set())
        for k, row in enumerate(rows):
            if id(row[0]) not in area:
                row = bullet_row(row) if len(row) > 1 else row
                sign = dotted(gray, row[0], boxes, known.listed([row[0]]) if known else 0.0) if len(row) == 1 and not BULLET.match(row[0].text) else ""
                if sign:
                    row = [Line(f"{sign} {row[0].text}", row[0].box, row[0].confidence, row[0].row, row[0].polygon, row[0].words)]
            kept = [line for line in row if any(c.isalnum() or c in "☐☑" for c in line.text) or len(row) > 2 and line.text.strip() in DASHES
                    or len(row) > 1 and (line.text.strip() in SIGNS or known and MATH and known.chance([line], "formula") >= MATH)
                    or len(row) > DASH_ROW and NIL.match(line.text.strip())]
            if any(line.text.strip() not in DASHES | SIGNS for line in kept):
                out += [kept] if chances is None or id(row[0]) in area or k in paired else head_rows(kept, chances, height, width, known)
        return out

    def look(rows: list[list[Line]], area: dict[int, int]) -> dict[int, tuple[int, list[list[float]]]]:
        found = tables(rows, body)
        if chances is not None:
            found = area_tables(rows, area, role_tables(rows, found, chances, height, width))
        ruled = rule_bands(rows, drawn[0], body, found)
        return found | (ruled if chances is None else seen_tables(rows, ruled, chances, height, width))

    rows = tidy(rows_of(lines), {})
    found = look(rows, {})
    if chances is not None:
        areas = table_areas(lines, chances, height, width, table_edges, nets, drawn, body)
        if one_table:
            areas = as_one_table(areas, lines, one_table)
        if areas:
            lines, areas = dashed(gray, lines, areas)
            area = {id(line): k for k, group in enumerate(areas) for row in group for line in row}
            rows = tidy(with_areas(rows_of(lines), areas), area)
            found = look(rows, area)
    lines = [line for row in rows for line in row]
    seen = {id(line): facts.held[line.box][1] if facts is not None and line.box in facts.held else measures(gray, line.box) for line in lines}
    long = [line for line in lines if len(line.text) >= 25 and seen[id(line)][1] > 0] or [line for line in lines if seen[id(line)][1] > 0]
    x_body = float(np.median([seen[id(line)][1] for line in long])) if long else 0.0
    size = {id(line): (seen[id(line)][1] / x_body if x_body and seen[id(line)][1] else tall(line) / body) for line in lines}
    ref = float(np.median([seen[id(line)][0] / size[id(line)] for line in long])) if long else 0.0
    weight = {id(line): (seen[id(line)][0] / size[id(line)] / ref if ref and seen[id(line)][0] else 1.0) for line in lines}

    counted = in_sequence([row[0] for row in rows if len(row) == 1], body)
    amounts, ended = with_amounts(rows), {}
    paired = amounts | (in_pairs(rows) if FAR_ROWS else set())

    def goes_on(block: Block, line: Line) -> bool:
        if BULLETED.match(line.text) or id(line) in counted:
            return False
        last = block.lines[-1]
        near = known.together(last, line) if known and line.box[1] - last.box[3] > -0.6 * min(tall(last), tall(line)) else None
        if near is not None:
            return near >= LINE_JOIN
        return joins(block, line, body, size, weight) and not role_break(block, line, chances, height, width)

    blocks: list[Block] = []
    k = 0
    while k < len(rows):
        if k in found:
            end, cols = found[k]
            run = rows[k:end]
            if chances is not None:
                split = []
                for row in run:
                    split.append([])
                    for line in row:
                        for piece in pieces(line, SPLIT_GAP):
                            size[id(piece)], weight[id(piece)] = size[id(line)], weight[id(line)]
                            split[-1].append(piece)
                run = split
                cols = columns([row for row in run if len(row) > 1]) or cols
            entries = contents(run, listed)
            if entries is not None:
                blocks += [Block("li", row, span(row), " ".join(line.text for line in row)) for row in entries]
                k = end
                continue
            title = run[0][0] if TABLE_TITLE and len(run) > TABLE_TITLE and len(run[0]) == 1 and TITLE_ROW.match(run[0][0].text) \
                and not SPEAKS.match(run[0][0].text) else None
            run = run if title is None else run[1:]
            table = Block("table", [line for row in run for line in row])
            table.box = span(table.lines)
            if title is not None:
                table.caption, table.above = title.text, True
            run = [with_signs(row) for row in run]
            cols = columns([row for row in run if len(row) > 1]) or cols
            boxes: dict = {}
            table.cells = cells(run, cols, body, table.spans, boxes)
            table.header = has_header(table.cells)
            made = net_cells(nets, table.lines, drawn, body) if nets else None
            if made is not None and empty_share(made[0], made[1]) > empty_share(table.cells) + TABLE_NET_EMPTY:
                made = None
            if made is not None:
                table.cells, table.spans, heads, boxes = made
                table.header = heads
            if SIGN_CELLS and table.cells:
                table.cells, table.spans, boxes = joined_signs(table.cells, table.spans, boxes, int(table.header))
            if NUMBER_COLUMNS and table.cells:
                table.cells, table.spans, boxes = split_figures(table.cells, table.spans, boxes, heads if made is not None else head_count(table.cells))
            if STRAY_COLUMNS and table.cells:
                table.cells, table.spans, boxes = stray_columns(table.cells, table.spans, boxes)
            table.columns = column_sides(boxes, table.spans, len(table.cells[0]) if table.cells else 0)
            table.cells = moved_dollars(with_dollars(table.cells)) if MOVE_DOLLARS else with_dollars(table.cells)
            if INK_DASHES:
                table.cells = ink_dashes(gray, table.cells, table.spans, boxes, table.columns, heads if made is not None else head_count(table.cells))
            if made is None:
                table.cells, table.spans = join_heads(table.cells, table.spans, boxes, drawn[0])
                table.spans = reach_down(table.cells, table.spans, head_count(table.cells))
            if UNITS_ROWS:
                table.cells, table.spans = units_rows(table.cells, table.spans, heads if made is not None else head_count(table.cells))
            if DECIMAL_POINTS:
                table.cells = decimal_points(table.cells, heads if made is not None else head_count(table.cells))
            if THIN_LABELS:
                table.cells, table.spans = thin_label_column(table.cells, table.spans, heads if made is not None else head_count(table.cells))
                if table.cells and len(table.columns) == len(table.cells[0]) + 1:
                    one, two = table.columns[0], table.columns[1]
                    both_sides = (min(one[0], two[0]), max(one[1], two[1])) if one and two else one or two
                    table.columns = [both_sides] + table.columns[2:]
            if BODY_UNSPAN and table.cells:
                table.spans = body_unspan(table.cells, table.spans, heads if made is not None else head_count(table.cells), BODY_UNSPAN == 2, BODY_UNSPAN == 3)
            if HEADING_GAPS and table.cells:
                table.cells, table.spans = heading_gaps(table.cells, table.spans, heads if made is not None else head_count(table.cells))
            if TIDY_BODY and table.cells:
                table.cells, table.spans = tidy_body(table.cells, table.spans, heads if made is not None else head_count(table.cells))
            if LABEL_ROWS and table.cells:
                table.spans = label_rows(table.cells, table.spans, heads if made is not None else head_count(table.cells))
            if TIGHT_FIGURES and table.cells:
                table.cells = tight_figures(table.cells)
            blocks.append(table)
            k = end
            continue
        row = rows[k]
        k += 1
        if known and ROW_JOIN and len(row) > 1 and k - 1 not in paired and known.one_text(row):
            line = one_line(row)
            size[id(line)], weight[id(line)] = (float(np.median([of[id(part)] for part in row])) for of in (size, weight))
            row = [line]
        if known and MATH and known.chance(row, "formula") >= MATH:
            if blocks and blocks[-1].math and known.linked(blocks[-1].lines, row):
                blocks[-1].lines += row
                blocks[-1].box = union(blocks[-1].box, span(row))
            else:
                blocks.append(Block("p", list(row), span(row), math=True))
            continue
        if len(row) > 1:
            block = Block("row", row, span(row), " ".join(line.text for line in row))
            if k - 1 in amounts:
                ended[id(block)] = block
            if blocks and blocks[-1].kind == "table" and last_row(block, blocks[-1], body):
                table = blocks[-1]
                table.cells.append(as_row(block, table))
                table.lines, table.box = table.lines + row, union(table.box, block.box)
            else:
                blocks.append(block)
        elif blocks and blocks[-1].kind == "p" and not blocks[-1].math and blocks[-1].lines[-1].box not in led and goes_on(blocks[-1], row[0]):
            blocks[-1].lines.append(row[0])
            blocks[-1].box = union(blocks[-1].box, row[0].box)
        else:
            blocks.append(Block("p", [row[0]], row[0].box))

    blocks = side_captions(blocks, figures, known, body)
    for b in blocks:
        if b.kind == "p":
            b.lines = equation_order(b.lines) if b.math else b.lines
            b.text = " ".join(line.text for line in b.lines) if b.math else joined(b.lines, words)
        if b.lines:
            b.size = float(np.median([size[id(line)] for line in b.lines]))
            b.weight = float(np.median([weight[id(line)] for line in b.lines]))
        if b.box[3] <= FOLIO_EDGE * height or b.box[1] >= (1 - FOLIO_EDGE) * height:
            b.band = "head" if b.box[1] < height / 2 else "foot"
        if b.kind in ("p", "row"):
            b.kind = (None if id(b) in ended else running(b, known, height) if known else furniture(b, height)) or b.kind
        if b.kind == "p" and b.lines[-1].box in led:
            b.kind = "li"
        if b.kind == "p":
            if CAPTION.match(b.text) and not SPEAKS.match(b.text) or TAGGED.fullmatch(b.text.strip()) or known and known.chance(b.lines, "caption") >= LINE_CAPTION:
                b.kind = "caption"
            elif known_heading(b, known) if known else role_heading(b, chances, height, width):
                b.kind = "h"
            elif BULLET.match(b.text) or known and LINE_LIST and known.chance(b.lines, "list") >= LINE_LIST:
                b.kind = "li"

    blocks = numbered_heads(blocks, words)
    if LISTS_ALIKE:
        listed_alike(blocks)
    for b in blocks:
        if b.kind in ("p", "li") and len(b.lines) > 1 and not b.math:
            b.text = kept_breaks(b, blocks, words)
    if known:
        blocks = notes_last(blocks, known)
    for f in sorted(ruled, key=lambda t: t.box[1]) + pictures_in_order(figures):
        at = next((i for i, b in enumerate(blocks) if b.kind not in ("head", "foot") and b.box[1] >= f.box[1]
                   and across(b.box, f.box) > 0), len(blocks))
        if f.kind == "figure" and area_of(f.box) < TOLD[3] * height * width:  # an icon is read before the text it stands beside
            at = next((i for i, b in enumerate(blocks) if b.kind not in ("head", "foot", "figure") and 0 <= b.box[0] - f.box[2] < ICON_REACH * body
                       and min(b.box[3], f.box[3]) - max(b.box[1], f.box[1]) > 0.3 * (f.box[3] - f.box[1])), at)
        blocks.insert(at, f)
    flow = [b for b in blocks if b.kind not in ("head", "foot")]  # the last table of a page stands behind the page's foot in the list
    for i, b in sorted(((i, b) for i, b in enumerate(flow) if b.kind == "caption"), key=lambda at: not CAPTION.match(at[1].text)):  # numbered ones first
        kind = "table" if b.text.lstrip("[ ")[:5].lower() == "table" else "figure"
        between = []
        while i - len(between) - 1 >= 0 and len(between) < 2 and flow[i - len(between) - 1].kind == "p" and len(flow[i - len(between) - 1].text.split()) <= 5:
            if flow[i - len(between) - 1].name:  # no label inside a picture
                break
            between.append(i - len(between) - 1)
        options = [(i - len(between) - 1, between), (i + 1, [])] if between else [(i - 1, []), (i + 1, [])]
        for at, inner in options:
            if not (0 <= at < len(flow)) or flow[at].kind != kind or flow[at].caption or across(flow[at].box, b.box) <= 0:
                continue
            if max(flow[at].box[1] - b.box[3], b.box[1] - flow[at].box[3]) > CAPTION_GAP * body + sum(flow[k].box[3] - flow[k].box[1] for k in inner):
                continue
            flow[at].caption, flow[at].above, b.kind = b.text, b.box[1] < flow[at].box[1], "gone"
            for k in inner:
                flow[at].text = f"{flow[at].text} {flow[k].text}".strip()
                flow[k].kind = "gone"
            break
        else:
            shown = beside(b, blocks, CAPTION_SIDE * body) if kind == "figure" else None
            over = next_picture(b, blocks, CAPTION_FAR * body) if kind == "figure" and shown is None else None
            if over is None and shown is None:  # its table stands elsewhere in the list, or it names what we took for the other kind
                over = next_picture(b, blocks, CAPTION_GAP * body, "table") or next_picture(b, blocks, CAPTION_GAP * body)
            if over is not None:
                over.caption, over.above, b.kind = b.text, b.box[1] < over.box[1], "gone"
            elif shown is not None:
                shown.caption, b.kind = f"{shown.caption} {b.text}".strip(), "gone"
            else:
                b.kind = "p"
    blocks = [b for b in blocks if b.kind != "gone"]
    if HEAD_SPANS:
        for b in blocks:
            if b.kind == "table" and b.cells:
                b.cells, b.spans = stub_down(*lone_titles(b.cells, b.spans, int(b.header)), int(b.header))
    if TWO_AMOUNTS:
        for b in blocks:
            if b.kind == "table" and b.cells:
                n = len(b.cells[0])
                b.cells, _ = split_amounts(b.cells, b.spans, {}, int(b.header))
                if len(b.cells[0]) > n and b.columns and len(b.columns) == n:
                    side = b.columns[-1]
                    mid = None if side is None else (side[0] + side[1]) / 2
                    b.columns = [*b.columns[:-1], *([None, None] if side is None else [(side[0], mid), (mid, side[1])])]
    sections = getattr(nets, "sections", None)
    if sections is not None:
        for b in blocks:
            if b.kind == "table" and b.cells:
                b.marks = section_marks(sections, b, drawn, body)
    return blocks


def without_edges(box: Box, texts: list[Box]) -> Box:
    """A picture's box without the edge of a text line that stands just above or below it."""
    x0, y0, x1, y1 = box
    edge = PICTURE_EDGE * (y1 - y0)
    for t in texts:
        if across(t, box) > 0:
            if y1 - edge < t[1] < y1 <= t[3]:
                y1 = t[1]
            if y0 + edge > t[3] > y0 >= t[1]:
                y0 = t[3]
    return x0, y0, x1, y1


def equation_order(lines: list[Line]) -> list[Line]:
    """The pieces of equations as they are read: one equation after the other, each from left to right, and what stands over something else, as in a
    fraction, before what stands under it."""
    high = lambda a, b: (min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])) / max(1.0, min(tall(a), tall(b)))
    level = lambda a, b: high(a, b) > EQUATION[0] and across(a.box, b.box) <= EQUATION[1] * min(tall(a), tall(b))

    def cut(items: list[Line], side: int, slack: float) -> list[list[Line]]:
        parts: list[list[Line]] = []
        for line in sorted(items, key=lambda line: line.box[side]):
            if parts and line.box[side] < max(q.box[side + 2] for q in parts[-1]) - slack * min(tall(line), tall(parts[-1][-1])):
                parts[-1].append(line)
            else:
                parts.append([line])
        return parts

    def read(items: list[Line]) -> list[Line]:
        for side, slack in ((0, EQUATION[1]), (1, EQUATION[2])):
            parts = cut(items, side, slack)
            if len(parts) > 1:
                return [line for part in parts for line in read(part)]
        return items

    left, rows = list(lines), []
    while left:  # the pieces of one equation: beside each other, and at least partly on one height
        row, new = [], [left.pop(0)]
        while new:
            row += new
            new = [line for line in left if any(level(line, q) for q in new)]
            left = [line for line in left if not any(line is q for q in new)]
        rows.append(row)
    middle = lambda row: float(np.median([(line.box[1] + line.box[3]) / 2 for line in row]))
    return [line for row in sorted(rows, key=middle) for line in read(row)]


def pictures_in_order(pictures: list[Block]) -> list[Block]:
    """Pictures from top to bottom, those that stand beside each other from left to right."""
    rows: list[list[Block]] = []
    for f in sorted(pictures, key=lambda f: f.box[1]):
        x0, y0, x1, y1 = f.box
        if rows and all(min(y1, g.box[3]) - max(y0, g.box[1]) > 0.5 * min(y1 - y0, g.box[3] - g.box[1]) and across(f.box, g.box) <= 0 for g in rows[-1]):
            rows[-1].append(f)
        else:
            rows.append([f])
    return [f for row in rows for f in sorted(row, key=lambda f: f.box[0])]


def side_captions(blocks: list[Block], pictures: list[Block], known: Known | None, body: float) -> list[Block]:
    """Captions of pictures that stand side by side, one block each: a row of pieces of which one begins like a caption right over or under a
    picture, or of which each lies right under a picture of its own, as names do, with the rows right under it that go on in line with the pieces.
    A label alone ("Figure 3.") keeps the title beside it, and a row away from pictures, as in a list of figures, stays whole."""
    out: list[Block] = []
    near = lambda line: any(across(line.box, f.box) > 0 and max(line.box[1] - f.box[3], f.box[1] - line.box[3]) <= CAPTION_FAR * body for f in pictures)
    caption = lambda line: (bool(CAPTION.match(line.text)) or known is not None and known.chance([line], "caption") >= LINE_CAPTION) and near(line)
    over = lambda line: [id(f) for f in pictures if across(line.box, f.box) > 0 and 0 <= (line.box[1] + line.box[3]) / 2 - f.box[3] <= CAPTION_GAP * body]
    names = lambda row: len(row) > 1 and all(len(over(line)) == 1 for line in row) and len({over(line)[0] for line in row}) == len(row)
    open_: list[Block] = []
    for b in blocks:
        lines = b.lines if b.kind == "row" or b.kind == "p" and len(b.lines) == 1 else []
        under = [[c for c in open_ if across(line.box, c.box) > 0 and line.box[1] - c.box[3] < 0.8 * body and not CAPTION.match(line.text)] for line in lines]
        if open_ and lines and all(len(c) == 1 for c in under):
            for line, (c,) in zip(lines, under):
                c.lines.append(line)
                c.box = union(c.box, line.box)
        elif b.kind == "row" and (any(caption(line) for line in b.lines) or names(b.lines)):
            open_, named = [], not any(caption(line) for line in b.lines)
            for line in b.lines:
                if open_ and CAPTION.fullmatch(" ".join(x.text for x in open_[-1].lines).strip()) and not CAPTION.match(line.text):
                    open_[-1].lines.append(line)
                    open_[-1].box = union(open_[-1].box, line.box)
                else:
                    open_.append(Block("p", [line], line.box, name=named))
            out += open_
        else:
            open_ = []
            out.append(b)
    return out


def next_picture(caption: Block, blocks: list[Block], far: float, kind: str = "figure") -> Block | None:
    """The picture (or table) without a caption that stands nearest right over or under a caption, with no text between the two."""
    gap = lambda f: max(caption.box[1] - f.box[3], f.box[1] - caption.box[3])
    free = [f for f in blocks if f.kind == kind and not f.caption and across(f.box, caption.box) > 0 and gap(f) <= far]
    for f in sorted(free, key=gap):
        y0, y1 = min(f.box[3], caption.box[3]), max(f.box[1], caption.box[1])
        if not any(b is not f and b is not caption and b.kind not in ("gone", "head", "foot") and across(b.box, caption.box) > 0 and y0 < (b.box[1] + b.box[3]) / 2 < y1 for b in blocks):
            return f
    return None


def beside(caption: Block, blocks: list[Block], near: float) -> Block | None:
    """The picture a caption stands to the left or right of."""
    x0, y0, x1, y1 = caption.box
    found = [f for f in blocks if f.kind == "figure" and min(f.box[3], y1) - max(f.box[1], y0) > 0.5 * (y1 - y0) and max(x0 - f.box[2], f.box[0] - x1) < near]
    return min(found, key=lambda f: max(x0 - f.box[2], f.box[0] - x1), default=None)


def notes_last(blocks: list[Block], known: Known) -> list[Block]:
    """The footnotes at the foot of a column after the page's last column."""
    text = [b for b in blocks if b.kind not in ("head", "foot")]
    notes: list[Block] = []
    for b in reversed(text):
        if b.kind in ("p", "li") and known.chance(b.lines, "footnote") >= NOTE_SURE \
                and not any(o.box[1] >= b.box[3] - 0.5 * tall(b.lines[-1]) and across(o.box, b.box) > 0 for o in text if not any(o is n for n in notes)):
            notes.append(b)
    if not notes:
        return blocks
    held = {id(b) for b in notes}
    for b in notes:
        b.note = True
    last = max((k for k, b in enumerate(blocks) if id(b) not in held and b.kind not in ("head", "foot")), default=-1)
    return [b for b in blocks[:last + 1] if id(b) not in held] + [b for b in text if id(b) in held] + [b for b in blocks[last + 1:] if id(b) not in held]


def markers(text: str) -> set[tuple[str, int]]:
    """What the number or letter before an item can stand for: "b)" is the second letter, "v." the fifth Roman number and the 22nd letter."""
    m = MARKER.match(text)
    if not m:
        return set()
    sign, end = m.group(1), m.group(2)
    if sign.isdigit():
        return {(end + "1", int(sign))}
    found = {(end + ("a" if sign.islower() else "A"), ord(sign.lower()) - 96)} if len(sign) == 1 else set()
    return found | ({(end + "i", ROMANS.index(sign.lower()) + 1)} if sign.lower() in ROMANS else set())


def in_sequence(lines: list[Line], body: float) -> set[int]:
    """The lines that begin with a number or letter of a list, for one that stands below or above has the number after or before it."""
    marks = [markers(line.text) for line in lines]
    out: set[int] = set()
    for i, line in enumerate(lines):
        after = {(kind, k + 1) for kind, k in marks[i]}
        for j in range(i + 1, min(len(lines), i + SEQUENCE_REACH) if after else 0):
            if after & marks[j] and abs(lines[j].box[0] - line.box[0]) < body:
                out |= {id(line), id(lines[j])}
                break
    return out


def kept_breaks(block: Block, blocks: list[Block], words: dict | None) -> str:
    """The text of a paragraph, with the ends of lines that were meant, as in an address or a list of names. Such a line leaves room for the
    first words of the next one, which starts with a capital letter or a number."""
    lines, high = block.lines, float(np.median([tall(line) for line in block.lines]))
    if any(b.box[1] < a.box[3] - 0.6 * high for a, b in zip(lines, lines[1:])):
        return block.text
    left, right = block.box[0], block.box[2]
    starts = [begins(b.text) and not GOES_ON.search(a.text) for a, b in zip(lines, lines[1:])]
    if all(starts):
        right = max([right] + [b.box[2] for b in blocks if b is not block and b.kind in ("p", "li") and abs(b.box[0] - left) < high])
    one, two = ([used(a, left, right, high) + first_words(b, n) + 0.8 * high < right - left for a, b in zip(lines, lines[1:])] for n in (1, 2))
    meant = [new and free for new, free in zip(starts, two)]
    ends = [line.box[2] - line.box[0] for line in lines]
    if all(starts) and (2 * sum(one) >= len(one) or len(one) >= NAMES_FROM and max(ends) - min(ends[:-1]) > NAMES_FROM * high) and not block.text.isupper():
        meant = starts
    if sum(meant) <= 2 * sum(free and not new for new, free in zip(starts, one)):
        return block.text
    parts = [[lines[0]]]
    for line, new in zip(lines[1:], meant):
        if new:
            parts.append([])
        parts[-1].append(line)
    return "\n".join(joined(part, words) for part in parts)


def begins(text: str) -> bool:
    word = text.split()[0] if text.split() else ""
    return word[:1].isupper() or word[:1].isdigit() or word[:1] in "(\u2610\u2611$\u20ac\u00a3" or word.endswith(":") or "@" in word or word.startswith(("http", "www."))


def first_words(line: Line, n: int) -> float:
    if line.words:
        return line.words[min(n, len(line.words)) - 1].box[2] - line.box[0]
    return (line.box[2] - line.box[0]) * len(" ".join(line.text.split()[:n])) / max(1, len(line.text))


def used(line: Line, left: float, right: float, high: float) -> float:
    """How much of the block's width a line takes; a centred one is measured by itself."""
    middle = abs(line.box[0] + line.box[2] - left - right) < 0.5 * high and line.box[0] - left > high
    return line.box[2] - (line.box[0] if middle else left)


def listed_alike(blocks: list[Block]) -> None:
    """Makes list items of entries that look like the list items beside them: a page's lines that begin with one mark right before the first
    word ("-Two cameras") at one edge, and entries hanging from one edge one below the other, as in a list of references, when most are items."""
    marked: dict[str, list[Block]] = {}
    for b in blocks:
        if b.kind in ("p", "li") and b.lines and (sign := MARKED.match(b.text)):
            marked.setdefault(sign.group(1), []).append(b)
    for found in marked.values():
        for b in found:
            if any(o is not b and abs(o.box[0] - b.box[0]) <= 0.7 * tall(b.lines[0]) for o in found):
                b.kind = "li"
    run: list[Block] = []
    for b in [*blocks, None]:
        if b is not None and hangs(b, run[-1] if run else None):
            run.append(b)
            continue
        if sum(len(o.lines) > 1 for o in run) >= 2 and 2 * sum(o.kind == "li" for o in run) >= len(run) >= 3:
            for o in run:
                o.kind = "li"
        run = [b] if b is not None and hangs(b, None) else []


def hangs(b: Block, above: Block | None) -> bool:
    """Whether a text's further lines all begin well to the right of its first, and that at the edge of the text above it."""
    if b.kind not in ("p", "li") or not b.lines or b.math:
        return False
    high = tall(b.lines[0])
    if any(line.box[0] < b.lines[0].box[0] + 0.8 * high for line in b.lines[1:]):
        return False
    return len(b.lines) > 1 if above is None else abs(b.lines[0].box[0] - above.lines[0].box[0]) <= 0.7 * high and b.box[1] >= above.box[3] - high


def numbered_heads(blocks: list[Block], words: dict | None) -> list[Block]:
    """The blocks with a heading's number that stands on a line of its own, or apart on the same line, joined to the heading below or
    beside it."""
    out: list[Block] = []

    def number_of(last: Block, b: Block) -> bool:
        text, high = last.text.strip(), min(tall(last.lines[-1]), tall(b.lines[0]))
        if across(last.box, b.box) > 0:
            return HEAD_NUMBER.fullmatch(text) is not None and b.box[1] - last.box[3] < 1.5 * high
        level = min(last.box[3], b.lines[0].box[3]) - max(last.box[1], b.lines[0].box[1]) > 0.5 * high
        return SIDE_NUMBER.fullmatch(text) is not None and level and 0 <= b.box[0] - last.box[2] <= SIDE_FAR * high

    for b in blocks:
        last = out[-1] if out else None
        if last is not None and last.kind == b.kind == "h" and not NUMBERED.match(b.text) and number_of(last, b):
            last.lines += b.lines
            last.box, last.text = union(last.box, b.box), joined(last.lines, words)
            continue
        out.append(b)
    return out


def depth(text: str) -> int:
    m = re.match(r"(?:[A-Z]|\d{1,2})((?:\.\d{1,2}){0,4})\.?\s", text)
    return m.group(1).count(".") + 1 if m else 1


def style(block: Block) -> tuple[int, bool, bool]:
    return round(float(np.log(max(block.size, 0.5)) / np.log(1.15))), block.weight >= BOLD, block.text.upper() == block.text


def levels(heads: list[Block]) -> None:
    keys = sorted({style(b) for b in heads}, reverse=True)
    for b in heads:
        b.level = keys.index(style(b)) + 1
    numbered = [b for b in heads if NUMBERED.match(b.text)]
    if len(numbered) < max(2, 0.5 * len(heads)):
        return
    sizes: dict[int, list[float]] = {}
    for b in numbered:
        b.level = depth(b.text)
        sizes.setdefault(b.level, []).append(float(np.log(max(b.size, 0.5))))
    middle = {d: float(np.median(v)) for d, v in sizes.items()}
    for b in heads:
        if not NUMBERED.match(b.text):
            size = float(np.log(max(b.size, 0.5)))
            b.level = min(middle, key=lambda d: (abs(middle[d] - size), d))


def arrange(pages: list[tuple[int, list[Block]]], title: str) -> str:
    """Marks running heads and feet that repeat, the title and heading levels; returns the title."""
    seen: dict[str, int] = {}
    sizes: dict[str, list[float]] = {}
    for _, blocks in pages:
        for text in {re.sub(r"\d+", "#", b.text.lower()) for b in blocks if b.band and b.text}:
            seen[text] = seen.get(text, 0) + 1
        for b in blocks:
            if b.band and b.text:
                sizes.setdefault(re.sub(r"\d+", "#", b.text.lower()), []).append(b.size)
    for _, blocks in pages:
        for b in blocks:
            key = re.sub(r"\d+", "#", b.text.lower())
            if (b.band and b.kind in ("p", "row", "h") and seen.get(key, 0) >= 2
                    and not (BIG_REPEAT and b.size > BIG_REPEAT * float(np.median(sizes[key])))):
                b.kind = b.band
    letterheads([blocks for _, blocks in pages])
    heads = [b for _, blocks in pages for b in blocks if b.kind == "h"]
    if pages:
        first = [b for b in pages[0][1] if b.kind not in ("head", "foot", "figure")][:3]
        top = max((b for b in first if b.kind == "h"), key=lambda b: b.size, default=None)
        if top is not None and top.size >= TITLE and top.size >= 0.9 * max(b.size for b in heads) and not NUMBERED.match(top.text):
            top.kind = "title"
            heads.remove(top)
            title = top.text
    levels(heads)
    under = 1 if any(b.kind == "title" for _, blocks in pages for b in blocks) else 0
    open_: list[int] = []
    for _, blocks in pages:
        for b in blocks:
            if b.kind == "title":
                b.tag, open_ = 1, []
            elif b.kind == "h":
                while open_ and open_[-1] >= b.level:
                    open_.pop()
                open_.append(b.level)
                b.tag = min(6, len(open_) + under)
    return title


def grouped(blocks: list[Block]) -> list[Block | tuple[str, list[str]]]:
    """A page's blocks without its running heads and feet, each run of list items as ("ul" or "ol", items)."""
    flow = [b for b in blocks if b.kind not in ("head", "foot")]
    out: list[Block | tuple[str, list[str]]] = []
    i = 0
    while i < len(flow):
        if flow[i].kind != "li":
            out.append(flow[i])
            i += 1
            continue
        kind = "ol" if ORDERED.match(flow[i].text) else "ul"
        j = i
        while j < len(flow) and flow[j].kind == "li" and ("ol" if ORDERED.match(flow[j].text) else "ul") == kind:
            j += 1
        items = [b.text for b in flow[i:j]]
        signs = [t[0] for t in items if t[0] in BULLET_SIGNS]
        if len(signs) == len(items) and len(set(signs)) > 1:
            items = [max(signs, key=signs.count) + t[1:] for t in items]
        out.append((kind, items))
        i = j
    return out


def column_groups(b: Block) -> list[int]:
    """The widths of the groups of columns under a table's spanning headings, when these part the columns in one way."""
    cols, starts = len(b.cells[0]), {}
    for (r, c), (_, w) in b.spans.items():
        if r < header_rows(b) and 1 < w < cols:
            if any(c < at + n and at < c + w and (at, n) != (c, w) for at, n in starts.items()):
                return []
            starts[c] = w
    out, c = [], 0
    while starts and c < cols:
        out.append(starts.get(c, 1))
        c += out[-1]
    return out


def row_labels(b: Block) -> bool:
    """Whether the first column names the rows of a table: short texts with letters, nearly all of them different."""
    heads = header_rows(b)
    names = [row[0].strip() for r, row in enumerate(b.cells) if r >= heads and b.spans.get((r, 0), (1, 1))[1] == 1 and any(t.strip() for t in row[1:])]
    named = [t for t in names if any(ch.isalpha() for ch in t)]
    return (0 < heads < len(b.cells) and len(b.cells[0]) > 1 and len(names) > 1 and len(named) >= LABELLED * len(names)
            and len(set(named)) >= LABELLED * len(named) and float(np.median([len(t) for t in named])) <= LABEL_LENGTH)


def page_html(pages: list[tuple[int, list[Block]]], title: str, lang: str = "en") -> str:
    """The web page for blocks that have been through `arrange`."""
    from samocr import __version__

    esc = lambda s: html.escape(s, quote=False).replace("\n", "<br>\n")
    out = ["<!DOCTYPE html>", f'<html lang="{html.escape(lang)}">', "<head>", '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">', f'<meta name="generator" content="SamOCR {__version__}">',
           f"<title>{esc(title)}</title>", f"<style>\n{STYLE}\n</style>", "</head>", "<body>", "<main>"]

    def element(b: Block) -> str:
        if b.kind == "title":
            return f"<h1>{esc(b.text)}</h1>"
        if b.kind == "h":
            return f"<h{b.tag}>{esc(b.text)}</h{b.tag}>"
        if b.kind in ("row", "head", "foot") and len(b.lines) > 1:
            return '<p class="row">' + " ".join(f"<span>{esc(line.text)}</span>" for line in b.lines) + "</p>"
        if b.kind == "table":
            heads, groups, labels, titled = header_rows(b), column_groups(b), row_labels(b), section_rows(b)
            hidden = {(r + i, c + j) for (r, c), (h, w) in b.spans.items() for i in range(h) for j in range(w)} - set(b.spans)
            rows = []
            for r, row in enumerate(b.cells):
                parts = []
                for c, text in enumerate(row):
                    if (r, c) in hidden:
                        continue
                    h, w = b.spans.get((r, c), (1, 1))
                    scope = (("colgroup" if w > 1 and groups else "col") if r < heads else "rowgroup" if r in titled and text.strip()
                             else "row" if c == 0 and labels and w == 1 and text.strip() else "")
                    cell = f'th scope="{scope}"' if scope else "td"
                    extra = (f' rowspan="{h}"' if h > 1 else "") + (f' colspan="{w}"' if w > 1 else "")
                    parts.append(f"<{cell}{extra}>{esc(text)}</{cell[:2]}>")
                rows.append("<tr>" + "".join(parts) + "</tr>")
            caption = f"<caption>{esc(b.caption)}</caption>" if b.caption else ""
            cols = "".join(f'<colgroup span="{n}"></colgroup>' for n in groups)
            head = "<thead>" + "".join(rows[:heads]) + "</thead>" if 0 < heads < len(rows) else ""
            cuts = sorted({heads if head else 0} | {r for r in titled if r > heads})
            parts = ["<tbody>" + "".join(rows[a:z]) + "</tbody>" for a, z in zip(cuts, cuts[1:] + [len(rows)])]
            return "<table>" + caption + cols + head + "".join(parts) + "</table>"
        if b.kind == "figure":
            caption = f"<figcaption>{esc(b.caption)}</figcaption>" if b.caption else ""
            image = f'<img src="{b.picture}" alt="{html.escape(b.text)}">'
            return "<figure>" + (caption + image if b.above else image + caption) + "</figure>"
        return f"<p>{esc(b.text)}</p>"

    for n, blocks in pages:
        out.append(f'<section class="page" id="page-{n}" aria-label="Page {n}">')
        head = [b for b in blocks if b.kind == "head"]
        if head:
            out.append('<header class="running">' + "".join(element(b) for b in head) + "</header>")
        for item in grouped(blocks):
            if isinstance(item, tuple):
                kind, items = item
                out.append(f'<{kind} class="marks">' + "".join(f"<li>{esc(t)}</li>" for t in items) + f"</{kind}>")
            else:
                out.append(element(item))
        foot = [b for b in blocks if b.kind == "foot"]
        if foot:
            out.append('<footer class="running">' + "".join(element(b) for b in foot) + "</footer>")
        out.append("</section>")
    out += ["</main>", "</body>", "</html>", ""]
    return "\n".join(out)


def document(pages: list[tuple[int, list[Block]]], title: str, lang: str = "en", words: dict | None = None, looks: list[Over | None] | None = None) -> str:
    """The web page for the blocks of each page; `looks`: for each page, what `Breaks` saw at the page break before it."""
    title = arrange(pages, title)
    return page_html([(n, blocks) for (n, _), blocks in zip(pages, mended([b for _, b in pages], words, looks)[0])], title, lang)


class Breaks:
    """Looks over each page break as the pages of a document come in, for tables that go on; keeps no more than one page."""

    def __init__(self, roles: Roles | None = None, nets: list | None = None, line_nets: list | None = None):
        self.nets, self.before = (roles, nets, line_nets), None

    def next(self, number: int, image: Image.Image | np.ndarray, lines: list[Line], blocks: list[Block], words: dict | None = None) -> Over | None:
        """What the page `number` and the one before it show together; None when that is not at hand or no table comes near the page break."""
        if not self.nets[1]:
            return None
        lay = lambda gray, lines, one_table=None: level_layout(lambda box: "", gray, lines, words, *self.nets, one_table)
        before, self.before = self.before, (number, Side(np.asarray(upright(image).convert("L")), lines, blocks))
        if not before or before[0] != number - 1:
            return None
        return look_over(*(replace(side, blocks=blocks) for side, blocks in zip((before[1], self.before[1]), without_ends([before[1].blocks, blocks]))), lay)


def to_html(pages: list[tuple[Image.Image | np.ndarray, list[Line]]], title: str = "Scan", lang: str = "en",
            words: dict | None = None, roles: Roles | None = None, nets: list | None = None, line_nets: list | None = None) -> str:
    """A web page from page pictures and the lines OCR.read found on each."""
    breaks, laid, looks = Breaks(roles, nets, line_nets), [], []
    if LINE_NUMBERS:
        texts = of_document([(n, lines, upright(image).width) for n, (image, lines) in enumerate(pages, 1)])
        pages = [(without_ink(upright(image), lines, count) if count else image, lines) for (image, _), (lines, count) in zip(pages, texts)]
    for n, (image, lines) in enumerate(pages, 1):
        laid.append((n, layout(image, lines, words, roles, nets, line_nets)))
        looks.append(breaks.next(n, image, lines, laid[-1][1], words))
    return document(laid, title, lang, words, looks)


def page_images(path: str | Path, dpi: float | None = None, pages: list[int] | None = None) -> Iterator[tuple[int, Image.Image, float | None]]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            for n in pages or range(1, len(pdf) + 1):
                yield n, pdf[n - 1].render(scale=(dpi or PDF_DPI) / 72).to_pil(), dpi or PDF_DPI
        finally:
            pdf.close()
        return
    with Image.open(path) as image:
        for i in range(getattr(image, "n_frames", 1)):
            if pages and i + 1 not in pages:
                continue
            image.seek(i)
            yield i + 1, ImageOps.exif_transpose(image).convert("RGB"), dpi or image_dpi(image)


def asked_pages(path: Path, pages: list[int] | None) -> list[int]:
    """The numbers of the pages to read, as they come: those of a PDF in the order asked for."""
    numbers = page_numbers(path, pages)
    return sorted(numbers, key=pages.index) if pages and path.suffix.lower() == ".pdf" else numbers


def with_dollars(cells: list[list[str]]) -> list[list[str]]:
    """The cells with an S or a 5 before an amount read as the dollar sign that other cells in their row or column start with;
    a 5 on its own before an amount with a comma or a point is always one."""
    if SPACED_TABLES and sum(bool((m := SPACED.search(text)) and m[1] not in ("5", "8")) for row in cells for text in row) >= 2:
        return cells
    cells = [[SURELY_DOLLAR.sub("$ ", text) for text in row] for row in cells]
    for digit in (None, "5", "8"):
        signs = [(r, c) for r, row in enumerate(cells) for c, text in enumerate(row) if text.startswith("$")]
        rows, cols = {r for r, _ in signs}, {c for _, c in signs} if digit is None else set()
        cells = [["$ " + text[m.end():] if (m := NO_DOLLAR.match(text)) and m[1] == digit and (r in rows or c in cols) else text for c, text in enumerate(row)]
                 for r, row in enumerate(cells)]
    return cells


def joined_signs(cells: list[list[str]], spans: dict, boxes: dict, heads: int) -> tuple[list[list[str]], dict, dict]:
    """The body cells that a column cut took off an amount put back with it: a currency word before it ("Rs."), DR or CR after it, the
    first group of an amount with spaces for thousands ("7" of "7 866.83"), each only where it stands a word space from the amount.
    Columns left empty by it go (with the cell boxes)."""
    out, joined = [list(row) for row in cells], {}
    n = len(out[0]) if out else 0

    def close(r: int, a: int, b: int) -> bool:
        x, y = boxes.get((r, a)), boxes.get((r, b))
        return x is not None and y is not None and 0 <= y[0] - x[2] <= SIGN_GAP * max(1.0, min(x[3] - x[1], y[3] - y[1]))

    for r in range(heads, len(out)):
        for c in range(n - 1):
            if (r, c) in spans or (r, c + 1) in spans:
                continue
            one, two = out[r][c].strip(), out[r][c + 1].strip()
            if not one or not two or not close(r, c, c + 1):
                continue
            if (CURRENCY_WORD.fullmatch(one) and AMOUNT_START.match(two) or DEBIT_MARK.fullmatch(two) and AMOUNT_START.match(one.lstrip("$€£¥-("))
                    or FIRST_GROUP.fullmatch(one) and NEXT_GROUPS.fullmatch(two)):
                keep, drop = (c + 1, c) if not DEBIT_MARK.fullmatch(two) else (c, c + 1)
                out[r][keep], out[r][drop] = f"{one} {two}", ""
                boxes[r, keep] = union(boxes[r, c], boxes[r, c + 1])
                boxes.pop((r, drop), None)
                joined.setdefault(drop, Counter())[keep] += 1
    hidden = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)}
    for c, into in joined.items():
        to = into.most_common(1)[0][0]
        if all(not out[r][c].strip() for r in range(heads, len(out))):
            for r in range(heads):
                if out[r][c].strip() and not out[r][to].strip() and not {(r, c), (r, to)} & (hidden | set(spans)):
                    out[r][to], out[r][c] = out[r][c], ""
                    if (r, c) in boxes:
                        boxes[r, to] = boxes.pop((r, c))
    gone = [c for c in sorted(joined) if all(not out[r][c].strip() and (r, c) not in hidden for r in range(len(out)))]
    if not gone:
        return out, spans, boxes
    keep = [c for c in range(n) if c not in gone]
    place = {c: i for i, c in enumerate(keep)}
    shrunk = {}
    for (r, c), (h, w) in spans.items():
        width = sum(c <= k < c + w for k in keep)
        if c in place and width:
            shrunk[r, place[c]] = (h, width)
    return [[row[c] for c in keep] for row in out], {k: v for k, v in shrunk.items() if v != (1, 1)}, {(r, place[c]): b for (r, c), b in boxes.items() if c in place}


def split_amounts(cells: list[list[str]], spans: dict, boxes: dict, heads: int) -> tuple[list[list[str]], dict]:
    """Two amounts with cents in one body cell (two columns the line finder read as one line) split: the second goes into the empty
    cell to the right, or, in the last column, into a new last column (added only where two or more rows need it). A DR or CR mark
    read at the start of an amount whose left neighbour is a bare amount goes back to that amount. Cell boxes are cut by characters;
    a split cell that reached over the next column loses that span (spans changed in place)."""
    out = [list(row) for row in cells]
    n = len(out[0]) if out else 0
    covered = {(r + i, c + j) for (r, c), (h, w) in spans.items() for i in range(h) for j in range(w)} - set(spans)

    def cut(r: int, c: int, to: int, first: str, second: str) -> None:
        out[r][c], out[r][to] = first, second
        box = boxes.get((r, c))
        if box is not None:
            x = box[0] + (box[2] - box[0]) * len(first) / max(1, len(first) + 1 + len(second))
            boxes[r, c], boxes[r, to] = (box[0], box[1], x, box[3]), (x, box[1], box[2], box[3])

    def two(text: str):
        m = TWO_IN_CELL.fullmatch(text)
        return m if m and any(MONEY_LOOK.search(m[k]) for k in (1, 2)) else None

    last = [r for r in range(heads, len(out)) if n and (r, n - 1) not in covered and two(out[r][n - 1].strip())]
    if len(last) >= 2:
        out = [row + [""] for row in out]
        for r in last:
            m = two(out[r][n - 1].strip())
            cut(r, n - 1, n, m[1], m[2])
        n += 1
    for r in range(heads, len(out)):
        for c in range(n):
            if (r, c) in covered:
                continue
            text = out[r][c].strip()
            m = two(text)
            h, w = spans.get((r, c), (1, 1))
            if m and h == 1 and w > 1:  # the cell reaches over the next column: it goes back to one column each
                cut(r, c, c + 1, m[1], m[2])
                del spans[r, c]
                if w > 2:
                    spans[r, c + 1] = (1, w - 1)
                continue
            if m and c + 1 < n and (r, c + 1) not in covered and not out[r][c + 1].strip():
                cut(r, c, c + 1, m[1], m[2])
                continue
            m = MARK_FIRST.fullmatch(text)
            left = out[r][c - 1].strip() if c else ""
            if m and c and (r, c - 1) not in covered and re.fullmatch(AMOUNT_CENTS, left) and not DEBIT_MARK.search(left[-3:]):
                out[r][c - 1], out[r][c] = f"{left} {m[1]}", m[2]
    return out, boxes


def moved_dollars(cells: list[list[str]]) -> list[list[str]]:
    """A dollar sign read at the end of a cell after its amount: the sign of the amount in the next cell, or, when that one has its
    own, this amount's sign read out of place."""
    out = [list(row) for row in cells]
    for row in out:
        for c, text in enumerate(row):
            m = TRAILING_DOLLAR.fullmatch(text.strip())
            if not m:
                continue
            after = next((k for k in range(c + 1, len(row)) if row[k].strip()), None)
            if after == c + 1 and AMOUNT_START.match(row[after].strip()) and not row[after].lstrip().startswith("$"):
                row[c], row[after] = m[1], "$ " + row[after].strip()
            elif (after is None or row[after].lstrip().startswith("$")) and not m[1].startswith("$"):
                row[c] = "$ " + m[1]
    return out


def empty_share(grid: list[list[str]], spans: dict | None = None) -> float:
    """The share of a grid's cells with no text, leaving out those a merged cell covers."""
    covered = set()
    for (r, c), (h, w) in (spans or {}).items():
        covered |= {(r + i, c + j) for i in range(h) for j in range(w)} - {(r, c)}
    texts = [t for r, row in enumerate(grid) for c, t in enumerate(row) if (r, c) not in covered]
    return sum(not t.strip() for t in texts) / max(1, len(texts))


def net_cells(nets: list, lines: list[Line], drawn: tuple[list, list], body: float) -> tuple[list[list[str]], dict, int, dict] | None:
    made = structure(nets, lines, *drawn, body, keep_all=True, floor=TABLE_NET_MEMBER)
    return None if made is None else (*made[:3], made[4])


@lru_cache(maxsize=12)
def _loaded(load: Callable, path: str):
    return load(path)


def _beside_models(ocr: OCR, name: str, load: Callable):
    """The network in the file `name` that goes with the OCR's models, if there is one."""
    models = getattr(ocr, "options", {}).get("models")
    root = Path(models) if models else model_dir()
    path = root / name
    if not path.exists() and root == cache_dir() and name in manifest():
        path = fetch(name)
    return _loaded(load, str(path)) if path.exists() else None


def page_tables(ocr: OCR) -> list | None:
    """The table networks that go with the OCR's models."""
    return _beside_models(ocr, TABLES_FILE, load_tables)


def page_lines(ocr: OCR) -> list | None:
    """The networks that tell what each line of a page is."""
    return _beside_models(ocr, LINES_FILE, load_lines)


def page_roles(ocr: OCR) -> Roles | None:
    """The page finder that goes with the OCR's models; for light only its first (smaller) network."""
    roles = _beside_models(ocr, ROLES_FILE, Roles)
    if roles is not None and getattr(ocr, "options", {}).get("quality") in ONE_PAGE_FINDER and len(roles.nets) > 1:
        roles = copy.copy(roles)
        roles.nets = roles.nets[:1]
    return roles


@dataclass
class Page:
    number: int
    blocks: list[Block]
    lines: list[Line]
    width: int
    height: int
    dpi: float
    picture: object = None
    runs_on: bool = False
    over: Over | None = None
    quarters: int = 0  # quarter turns to the left that set the page upright
    count: Count | None = None  # the numbers beside the lines that count them; they are not among `lines`


def page_words(ocr: OCR, lines: list[Line]) -> tuple[str, dict | None]:
    """The language of the text and how often each of its words is used."""
    lexicon = getattr(ocr.recognizer, "lexicon", None)
    if lexicon is None:
        return "en", None
    language = lexicon.language([line.text for line in lines])
    return language, lexicon.of(language).freq


def turned_left(image: Image.Image, quarters: int) -> Image.Image:
    ways = Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270
    return image.transpose(ways[quarters - 1]) if quarters else image


def set_upright(image: Image.Image, lines: list[Line]) -> tuple[Image.Image, list[Line], int]:
    """The picture and lines of a page as they stand when it is turned the way its text runs, and by how many quarter turns to the left:
    most pages stand like that already."""
    quarters = lies(lines)
    if not quarters:
        return image, lines, 0
    image = turned_left(image, quarters)
    return image, [laid_line(line, 4 - quarters, (image.height, image.width)) for line in lines], quarters


@dataclass
class Kit:
    """What it takes to read a page and lay it out."""
    ocr: OCR
    roles: Roles | None = None
    nets: list | None = None
    line_nets: list | None = None

    @classmethod
    def of(cls, ocr: OCR, roles: Roles | bool | None = None) -> Kit:
        roles = page_roles(ocr) if roles is None or roles is True else roles or None
        return cls(ocr, roles, page_tables(ocr), page_lines(ocr) if roles else None)

    def page(self, number: int, image: Image.Image, dpi: float | None, lines: list[Line], keep: Callable[[Image.Image], object] | None = None) -> tuple[Page, Image.Image]:
        """A page laid out, and its picture as it stands upright."""
        image, lines, quarters = set_upright(image, lines)
        lines, count = counted(lines, image.width) if LINE_NUMBERS else (lines, None)
        return Page(number, self.laid(image, lines, count), lines, image.width, image.height, dpi or max(image.size) / PAGE_LENGTH, keep(image) if keep else None,
                    quarters=quarters, count=count), image

    def laid(self, image: Image.Image, lines: list[Line], count: Count | None) -> list[Block]:
        return layout(without_ink(image, lines, count), lines, page_words(self.ocr, lines)[1], self.roles, self.nets, self.line_nets)


def read_pages(ocr: OCR, path: str | Path, dpi: float | None = None, pages: list[int] | None = None, cores: int | None = None,
               roles: Roles | bool | None = None, keep: Callable[[Image.Image], object] | None = None) -> list[Page]:
    """Read an image file or PDF and lay out each page; `keep` turns each page picture into what its Page holds. With `cores`, that many
    pages are read and laid out at the same time, each in its own process."""
    from samocr.at_once import documents_at_once, settle

    numbers = asked_pages(Path(path), pages) if cores and cores > 1 else []
    if len(numbers) > 1 and (roles is None or isinstance(roles, bool)):
        done, = documents_at_once(ocr, [path], dpi, [numbers], cores, roles is not False, keep)
        return done
    kit = Kit.of(ocr, roles)
    done, breaks = [], Breaks(kit.roles, kit.nets, kit.line_nets)
    with threads(cores):
        for n, image, d in page_images(path, dpi, pages):
            page, image = kit.page(n, image, d, ocr.read(image, d), keep)
            page.over = breaks.next(n, without_ink(image, page.lines, page.count), page.lines, page.blocks, page_words(ocr, page.lines)[1])
            done.append(page)
        settle(kit, path, dpi, done)
    return done


def export(ocr: OCR, path: str | Path, dpi: float | None = None, pages: list[int] | None = None, cores: int | None = None,
           lang: str | None = None, roles: Roles | bool | None = None) -> str:
    """Read an image file or PDF and return it as one web page; roles=False lays it out without the page finder."""
    done = read_pages(ocr, path, dpi, pages, cores, roles)
    language, words = page_words(ocr, [line for p in done for line in p.lines])
    return document([(p.number, p.blocks) for p in done], Path(path).stem, lang or language, words, [p.over for p in done])
