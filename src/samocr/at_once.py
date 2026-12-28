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

from samocr.html import Breaks, Kit, Page, page_images, page_words, turned_left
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
    path, dpi, upper, lower = job
    kit, breaks = WORKER[0], Breaks(WORKER[0].roles, WORKER[0].nets, WORKER[0].line_nets)
    words = page_words(kit.ocr, lower.lines)[1]
    for page in upper, lower:
        over = breaks.next(page.number, upright(path, dpi, page), page.lines, page.blocks, words)
    return sent(over, parts_of(upper, lower))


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
    todo = iter([(d, k, False) for d, ns in enumerate(numbers) for k in range(len(ns))])
    looks: deque[tuple[int, int, bool]] = deque()
    running: dict[Future, tuple[int, int, bool]] = {}
    processes, sent_too = max(1, min(cores, sum(left))), portable(keep)
    pool = ProcessPoolExecutor(processes, multiprocessing.get_context("spawn"), start_worker,
                               (ocr.options, max(1, cores // processes), roles, keep if sent_too else None))

    def start(d: int, k: int, look: bool) -> Future:
        if not look:
            return pool.submit(page_job, (str(paths[d]), numbers[d][k], dpi))
        upper, lower = (replace(page, picture=None, over=None) for page in documents[d][k - 1:k + 1])
        return pool.submit(look_job, (str(paths[d]), dpi, upper, lower))

    def finish(result: Page | bytes, d: int, k: int, look: bool) -> None:
        pages = documents[d]
        if look:
            pages[k].over = taken_back(result, parts_of(pages[k - 1], pages[k]))
            return
        pages[k] = result
        if not sent_too:
            result.picture = keep(upright(paths[d], dpi, result))
        for n in k, k + 1:
            if 0 < n < len(pages) and pages[n - 1] and pages[n] and broken(pages[n - 1], pages[n]):
                looks.append((d, n, True))
                left[d] += 1

    try:
        for d, pages in enumerate(documents):
            while left[d] and d not in failed:
                while len(running) < AHEAD * processes and (job := looks.popleft() if looks else next(todo, None)):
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
