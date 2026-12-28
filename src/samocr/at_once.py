"""The pages of documents read and laid out at the same time, each in a process of its own.

A look over a page break follows when both of its pages are laid out. It belongs to the very blocks of its two pages; between two processes
they are named by their place on the page, so that what comes back holds the caller's own blocks."""
from __future__ import annotations

import io
import multiprocessing
import pickle
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from PIL import Image

from samocr.html import Block, Breaks, Kit, Page, page_images, page_words, turned_left
from samocr.line_numbers import by_others, without_ink
from samocr.pipeline import OCR, with_parent
from samocr.seams import Over, flow, worth_a_look

AHEAD = 3  # jobs handed out for each process: it has work while a finished document is being written

WORKER: tuple[Kit, Callable | None] | None = None


def start_worker(options: dict, threads: int, roles: bool, keep: Callable | None) -> None:
    global WORKER
    with_parent(threads)
    WORKER = Kit.of(OCR(**options), roles), keep


def page_job(job: tuple[str, int, float | None]) -> Page:
    """Reads and lays out one page of a document in a process of its own."""
    path, number, dpi = job
    kit, keep = WORKER
    (_, image, d), = page_images(path, dpi, [number])
    return kit.page(number, image, d, kit.ocr.read(image, d), keep)[0]


def look_job(job: tuple[str, float | None, Page, Page]) -> bytes:
    """Looks over the page break between two pages of a document in a process of its own."""
    return sent(looked_over(WORKER[0], *job), parts_of(*job[2:]))


def again_job(job: tuple[str, float | None, Page]) -> list[Block]:
    """Lays out a page of a document again, in a process of its own."""
    return laid_again(WORKER[0], *job)


def looked_over(kit: Kit, path: str | Path, dpi: float | None, upper: Page, lower: Page) -> Over | None:
    """The look over the page break between two pages of a document."""
    breaks, words = Breaks(kit.roles, kit.nets, kit.line_nets), page_words(kit.ocr, lower.lines)[1]
    for page in upper, lower:
        image = without_ink(upright(path, dpi, page), page.lines, page.count)
        over = breaks.next(page.number, image, page.lines, page.blocks, words)
    return over


def laid_again(kit: Kit, path: str | Path, dpi: float | None, page: Page) -> list[Block]:
    """The blocks of a page whose line numbers are known by now."""
    return kit.laid(upright(path, dpi, page), page.lines, page.count)


def known_by_others(pages: list[Page]) -> list[int]:
    """Takes the line numbers out of the lines of those pages that show them only beside the pages before and after; which pages these are."""
    found = by_others([(p.number, p.lines, p.width, p.count) for p in pages])
    for k, (lines, count) in found.items():
        pages[k].lines, pages[k].count = lines, count
    return sorted(found)


def breaks_beside(which: list[int], pages: list[Page]) -> list[int]:
    """The page breaks before and after these pages, each named by the page behind it."""
    return sorted({n for k in which for n in (k, k + 1) if 0 < n < len(pages)})


def settle(kit: Kit, path: str | Path, dpi: float | None, pages: list[Page]) -> None:
    """Lays out again what the whole document shows to have line numbers, and looks over the page breaks there once more."""
    again = known_by_others(pages)
    for k in again:
        pages[k].blocks = laid_again(kit, path, dpi, pages[k])
    for n in breaks_beside(again, pages):
        pages[n].over = looked_over(kit, path, dpi, pages[n - 1], pages[n]) if broken(pages[n - 1], pages[n]) else None


def upright(path: str | Path, dpi: float | None, page: Page) -> Image.Image:
    """The picture of a page as it was laid out."""
    (_, image, _), = page_images(path, dpi, [page.number])
    return turned_left(image, page.quarters)


def parts_of(*pages: Page) -> list:
    """The lines and blocks of pages in an order of their own, by which another process names them."""
    return [x for p in pages for x in (*p.lines, *(y for b in p.blocks for y in (b, *b.lines)))]


def sent(over: Over | None, parts: list) -> bytes:
    """What a look saw, with the pages' own lines and blocks (`parts`) given by their number."""
    number, out = {id(x): i for i, x in enumerate(parts)}, io.BytesIO()
    pickler = type("Numbered", (pickle.Pickler,), {"persistent_id": lambda self, x: number.get(id(x))})
    pickler(out).dump(over)
    return out.getvalue()


def taken_back(data: bytes, parts: list) -> Over | None:
    """The look that `sent` wrote, holding the very lines and blocks `parts`."""
    unpickler = type("Numbered", (pickle.Unpickler,), {"persistent_load": lambda self, i: parts[i]})
    return unpickler(io.BytesIO(data)).load()


def portable(function: Callable | None) -> bool:
    """Whether another process can be given `function`: one with a name of its own in a module can."""
    try:
        return pickle.loads(pickle.dumps(function)) is function
    except Exception:
        return False


def documents_at_once(ocr: OCR, paths: list[str | Path], dpi: float | None, numbers: list[list[int]], cores: int, roles: bool = True,
                      keep: Callable | None = None) -> Iterator[list[Page]]:
    """The pages `numbers` of each document and the looks over their page breaks, up to `cores` of them at the same time. A look goes
    before the pages not yet begun, so a document is ready soon after its last page."""
    documents: list[list[Page | None]] = [[None] * len(ns) for ns in numbers]
    left = [len(ns) for ns in numbers]  # jobs that each document still waits for
    failed: dict[int, Exception] = {}
    todo = iter([(d, k, "page") for d, ns in enumerate(numbers) for k in range(len(ns))])
    first: deque[tuple[int, int, str]] = deque()  # looks, and pages to lay out again
    again: dict[int, list[int]] = {}  # the pages of a document that are laid out again
    running: dict[Future, tuple[int, int, str]] = {}
    processes, sent_too = max(1, min(cores, sum(left))), portable(keep)
    pool = ProcessPoolExecutor(processes, multiprocessing.get_context("spawn"), start_worker,
                               (ocr.options, max(1, cores // processes), roles, keep if sent_too else None))

    def start(d: int, k: int, kind: str) -> Future:
        if kind == "page":
            return pool.submit(page_job, (str(paths[d]), numbers[d][k], dpi))
        given = [replace(page, picture=None, over=None) for page in documents[d][k - (kind == "look"):k + 1]]
        return pool.submit(look_job if kind == "look" else again_job, (str(paths[d]), dpi, *given))

    def look_over(d: int, breaks: list[int]) -> None:
        for n in breaks:
            if broken(documents[d][n - 1], documents[d][n]):
                first.append((d, n, "look"))
                left[d] += 1

    def settled(d: int) -> bool:
        """Whether a document with no job left is ready. The first time, the pages that the others show to have line numbers are laid out
        again; when they are, the page breaks beside them are looked over once more."""
        if d not in again:
            again[d] = known_by_others(documents[d])
            first.extend((d, k, "again") for k in again[d])
            left[d] += len(again[d])
        elif again[d]:
            beside, again[d] = breaks_beside(again[d], documents[d]), []
            for n in beside:
                documents[d][n].over = None
            look_over(d, beside)
        return not left[d]

    def finish(result: Page | bytes | list[Block], d: int, k: int, kind: str) -> None:
        pages = documents[d]
        if kind == "look":
            pages[k].over = taken_back(result, parts_of(pages[k - 1], pages[k]))
            return
        if kind == "again":
            pages[k].blocks = result
            return
        pages[k] = result
        if not sent_too:
            result.picture = keep(upright(paths[d], dpi, result))
        look_over(d, [n for n in breaks_beside([k], pages) if pages[n - 1] and pages[n]])

    try:
        for d, pages in enumerate(documents):
            while d not in failed and (left[d] or not settled(d)):
                while len(running) < AHEAD * processes and (job := first.popleft() if first else next(todo, None)):
                    running[start(*job)] = job
                for done in wait(running, return_when=FIRST_COMPLETED).done:
                    job = running.pop(done)
                    left[job[0]] -= 1
                    try:
                        finish(done.result(), *job)
                    except Exception as error:  # told when the documents before it are done
                        failed.setdefault(job[0], error)
            if d in failed:
                raise failed[d]
            documents[d] = []
            yield pages
    finally:
        pool.shutdown(cancel_futures=True)


def broken(upper: Page, lower: Page) -> bool:
    """Whether a table may go on from one page to the other."""
    above, below = flow(upper.blocks), flow(lower.blocks)
    return lower.number == upper.number + 1 and bool(above and below) and worth_a_look(above, below)
