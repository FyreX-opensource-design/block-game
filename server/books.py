"""Markdown books that items can open.

A file in ``assets/books`` is one book. The file name is the book id, and the
first heading is its title::

    # Farmer's Journal

    Rice can grow farther from fresh water than wheat.

    ---

    ## Grinding

    - Wheat becomes wheat flour.

The reader understands headings, paragraphs, lists, quotes, fenced code, and
inline bold, italic, and code. A line that is only ``---`` starts a new page.
An item opens a book when its ``book`` field names one of these files.
"""

import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"

_ID = re.compile(r"[a-z0-9_]+")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


class Block:
    def __init__(self, kind, text="", level=1, items=()):
        self.kind = kind
        self.text = text
        self.level = int(level)
        self.items = tuple(items)


def load_books(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "books"
    books = {}
    if not root.is_dir():
        return books
    for path in sorted(root.glob("*.md")):
        book_id = path.stem
        if _ID.fullmatch(book_id) is None:
            raise ValueError(f"{path.name}: book id must be a lowercase name")
        if book_id in books:
            raise ValueError(f"{path.name}: duplicate book {book_id}")
        title, blocks = document_from_markdown(path.read_text(encoding="utf-8"), path.name)
        books[book_id] = Book(book_id, title, blocks, str(path))
    return books


class Book:
    def __init__(self, book_id, title, blocks, source):
        self.id = book_id
        self.title = title
        self.blocks = tuple(blocks)
        self.source = str(source)

    def pages(self, width=42, height=16, measure=None):
        return paginate(self.blocks, width, height, measure)


def document_from_markdown(text, source="book"):
    blocks = parse_markdown(text, source)
    title = "Book"
    if blocks and blocks[0].kind == "heading" and blocks[0].level == 1:
        title = plain_text(blocks[0].text).strip() or title
        blocks = blocks[1:]
    return title, blocks


def parse_markdown(text, source="book"):
    if not isinstance(text, str):
        raise ValueError(f"{source}: a book must be text")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("```"):
            code, index = _fenced(lines, index)
            blocks.append(Block("code", code))
            continue
        if stripped in ("---", "***", "___"):
            blocks.append(Block("rule"))
            index += 1
            continue
        if stripped.startswith("#"):
            marks, body = _heading(stripped)
            blocks.append(Block("heading", body, level=marks))
            index += 1
            continue
        if stripped.startswith(">"):
            quote, index = _collect(lines, index, lambda row: row.strip().startswith(">"))
            text = " ".join(_strip_quote(row) for row in quote)
            blocks.append(Block("quote", text))
            continue
        if _list_marker(stripped) is not None:
            items, index = _collect_list(lines, index)
            blocks.append(Block("list", items=items))
            continue
        paragraph, index = _collect(lines, index, _is_paragraph)
        blocks.append(Block("paragraph", " ".join(row.strip() for row in paragraph)))
    return blocks


def paginate(blocks, width=42, height=16, measure=None):
    """Fold blocks into pages of at most ``height`` wrapped lines.

    ``width`` is a character count. Pass ``measure(text, style, kind)`` to wrap
    by that function's units instead, using the same number as the line limit.
    """
    if measure is None:
        width = max(12, int(width))
    else:
        width = max(32.0, float(width))
    height = max(4, int(height))
    pages = [[]]

    def new_page():
        if pages[-1]:
            pages.append([])

    def add(line):
        if len(pages[-1]) >= height:
            new_page()
        pages[-1].append(line)

    for block in blocks:
        if block.kind == "rule":
            new_page()
            continue
        for line in _block_lines(block, width, measure):
            add(line)
    if len(pages) > 1 and not pages[-1]:
        pages.pop()
    if not pages[0]:
        pages[0].append(Line([("This page is blank.", "muted")], "body"))
    return tuple(Page(lines) for lines in pages)


class Line:
    def __init__(self, runs, kind="body"):
        self.runs = tuple((text, style) for text, style in runs if text)
        self.kind = kind

    @property
    def text(self):
        return "".join(text for text, _style in self.runs)


class Page:
    def __init__(self, lines):
        self.lines = tuple(lines)


def plain_text(text):
    return "".join(run for run, _style in parse_inline(text))


def parse_inline(text):
    """Split a markdown span into ``(text, style)`` runs."""
    runs = []
    cursor = 0
    source = str(text)
    while cursor < len(source):
        if source.startswith("**", cursor) or source.startswith("__", cursor):
            mark = source[cursor : cursor + 2]
            end = source.find(mark, cursor + 2)
            if end != -1:
                runs.append((source[cursor + 2 : end], "bold"))
                cursor = end + 2
                continue
        if source.startswith("`", cursor):
            end = source.find("`", cursor + 1)
            if end != -1:
                runs.append((source[cursor + 1 : end], "code"))
                cursor = end + 1
                continue
        if source.startswith("*", cursor) or source.startswith("_", cursor):
            mark = source[cursor]
            end = source.find(mark, cursor + 1)
            if end != -1 and end > cursor + 1:
                runs.append((source[cursor + 1 : end], "italic"))
                cursor = end + 1
                continue
        link = _LINK.match(source, cursor)
        if link:
            runs.extend(parse_inline(link.group(1)))
            cursor = link.end()
            continue
        nxt = len(source)
        for token in ("**", "__", "`", "*", "_", "["):
            found = source.find(token, cursor + 1)
            if found != -1:
                nxt = min(nxt, found)
        runs.append((source[cursor:nxt], "body"))
        cursor = nxt
    return _merge(runs)


def wrap_runs(runs, limit, measure=None, preserve=False):
    """Wrap runs so each line's measured width stays within ``limit``.

    Without ``measure``, width is the character count. ``measure(text, style)``
    uses the same units as ``limit``.
    """
    if measure is None:
        measure = lambda text, style: float(len(text))
        limit = max(8, int(limit))
    else:
        limit = float(limit)
    lines = []
    line = []
    used = 0.0

    def newline():
        nonlocal used, line
        if line:
            lines.append(line)
        line = []
        used = 0.0

    def push(piece, style):
        nonlocal used
        if piece:
            line.append((piece, style))
            used += float(measure(piece, style))

    for text, style in runs:
        remaining = text
        while remaining:
            if not preserve:
                remaining = remaining.lstrip() if used == 0 else remaining
            if not remaining:
                break
            room = limit - used
            if room <= 0:
                newline()
                continue
            if float(measure(remaining, style)) <= room:
                push(remaining, style)
                break
            cut = _fit_break(remaining, style, room, measure, preserve)
            if cut <= 0:
                if used:
                    newline()
                    continue
                cut = max(1, _fit_count(remaining, style, room, measure))
            push(remaining[:cut], style)
            newline()
            remaining = remaining[cut:]
    if line:
        lines.append(line)
    return lines


def _fit_break(text, style, room, measure, preserve):
    """How many characters of ``text`` fit on the current line."""
    fit = _fit_count(text, style, room, measure)
    if preserve or fit <= 0:
        return fit
    window = text[:fit]
    if fit < len(text) and text[fit] == " ":
        window = text[: fit + 1]
    space = window.rfind(" ")
    if space > 0:
        return space
    # The next word is longer than this line. Leave it for the next line when
    # the current line already holds something; otherwise break the word.
    first = text.split(" ", 1)[0]
    if len(first) > fit:
        return 0
    return fit


def _fit_count(text, style, room, measure):
    lo = 0
    hi = len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if float(measure(text[:mid], style)) <= room:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _block_lines(block, width, measure=None):
    def units(text, style, kind):
        if measure is None:
            return float(len(text))
        return float(measure(text, style, kind))

    def bound(kind):
        if measure is None:
            return None
        return lambda text, style: units(text, style, kind)

    if block.kind == "heading":
        kind = f"h{min(block.level, 3)}"
        runs = parse_inline(block.text)
        if block.level <= 2:
            runs = [(text, "bold") for text, _style in runs]
        return [Line(line, kind) for line in wrap_runs(runs, width, bound(kind))]
    if block.kind == "list":
        lines = []
        for number, item in enumerate(block.items, start=1):
            prefix = f"{number}. " if item[0] == "ordered" else "• "
            inset = max(units(prefix, "muted", "list"), units(" " * len(prefix), "muted", "list"))
            body = wrap_runs(parse_inline(item[1]), max(8.0, width - inset), bound("list"))
            for index, wrapped in enumerate(body):
                lead = prefix if index == 0 else " " * len(prefix)
                lines.append(Line([(lead, "muted")] + wrapped, "list"))
        return lines
    if block.kind == "quote":
        inset = units("│ ", "muted", "quote")
        wrapped = wrap_runs(parse_inline(block.text), max(8.0, width - inset), bound("quote"))
        return [Line([("│ ", "muted")] + line, "quote") for line in wrapped]
    if block.kind == "code":
        raw = block.text.split("\n") if block.text else [""]
        lines = []
        for row in raw:
            wrapped = wrap_runs([(row if row else " ", "code")], width, bound("code"), preserve=True)
            lines.extend(Line(line, "code") for line in wrapped)
        return lines
    return [Line(line, "body") for line in wrap_runs(parse_inline(block.text), width, bound("body"))]


def _heading(stripped):
    marks = len(stripped) - len(stripped.lstrip("#"))
    body = stripped[marks:].strip()
    if body.endswith("#"):
        body = body.rstrip("#").strip()
    return min(marks, 3), body


def _fenced(lines, index):
    collected = []
    index += 1
    while index < len(lines) and not lines[index].strip().startswith("```"):
        collected.append(lines[index])
        index += 1
    if index < len(lines):
        index += 1
    return "\n".join(collected), index


def _collect(lines, index, predicate):
    collected = []
    while index < len(lines) and predicate(lines[index]):
        collected.append(lines[index])
        index += 1
    return collected, index


def _is_paragraph(line):
    stripped = line.strip()
    if not stripped or stripped.startswith("```") or stripped.startswith("#") or stripped.startswith(">"):
        return False
    if stripped in ("---", "***", "___") or _list_marker(stripped) is not None:
        return False
    return True


def _strip_quote(line):
    stripped = line.strip()
    if stripped.startswith(">"):
        return stripped[1:].lstrip()
    return stripped


def _list_marker(stripped):
    if stripped.startswith("- ") or stripped.startswith("* "):
        return "bullet", stripped[2:].strip()
    match = re.match(r"\d+[.)]\s+(.*)", stripped)
    if match:
        return "ordered", match.group(1).strip()
    return None


def _collect_list(lines, index):
    items = []
    while index < len(lines):
        marker = _list_marker(lines[index].strip())
        if marker is None:
            break
        items.append(marker)
        index += 1
    return items, index


def _merge(runs):
    merged = []
    for text, style in runs:
        if not text:
            continue
        if merged and merged[-1][1] == style:
            merged[-1] = (merged[-1][0] + text, style)
        else:
            merged.append((text, style))
    return merged


BOOKS = load_books()
