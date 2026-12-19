"""The open-book screen for markdown documents."""

from client.menu import BUTTON, BUTTON_DISABLED, BUTTON_HOVER, DIM, Frame
from server.books import BOOKS

COVER = (0.34, 0.18, 0.11, 1.0)
PAPER = (0.91, 0.85, 0.72, 1.0)
SPINE = (0.22, 0.12, 0.08, 1.0)
INK = (62, 42, 28, 255)
MUTED = (122, 96, 70, 255)
CODE_INK = (86, 54, 32, 255)
CODE_PAPER = (0.82, 0.74, 0.60, 1.0)

_STYLE = {
    "body": (INK, False, False),
    "bold": (INK, True, False),
    "italic": (INK, False, True),
    "code": (CODE_INK, False, False),
    "muted": (MUTED, False, False),
}
_SIZE = {"h1": 18, "h2": 16, "h3": 15, "body": 14, "list": 14, "quote": 14, "code": 13}
_STEP = 22
_WIDTH_LABELS = {}


def _font(kind, style):
    color, bold, italic = _STYLE.get(style, _STYLE["body"])
    if kind in ("h1", "h2"):
        bold = True
        color = (48, 28, 16, 255)
    if kind == "quote":
        italic = True
    return color, bold, italic


def text_width(text, size, bold=False, italic=False):
    """Pixel width of ``text`` in the font the book is drawn with."""
    if not text:
        return 0.0
    key = (int(size), bool(bold), bool(italic))
    label = _WIDTH_LABELS.get(key)
    if label is None:
        import pyglet

        label = pyglet.text.Label(
            "",
            font_size=size,
            weight="bold" if bold else "normal",
            italic=bool(italic),
        )
        _WIDTH_LABELS[key] = label
    label.text = text
    return float(label.content_width)


def run_width(text, style, kind):
    _color, bold, italic = _font(kind, style)
    return text_width(text, _SIZE.get(kind, 14), bold, italic)


class BookView:
    def __init__(self):
        self.book_id = ""
        self.page = 0
        self.hover = None
        self._page_count = 1

    def open(self, book_id):
        self.book_id = str(book_id)
        self.page = 0
        self.hover = None

    def turn(self, direction):
        last = max(0, self._page_count - 1)
        self.page = max(0, min(self.page + int(direction) * 2, last))
        self.page -= self.page % 2

    def layout(self, width, height):
        frame = Frame()
        frame.rect(0, 0, width, height, DIM)
        book = BOOKS.get(self.book_id)
        spread_w = min(860, max(420, width - 48))
        spread_h = min(520, max(280, height - 96))
        x = max(16, (width - spread_w) / 2)
        y = max(56, (height - spread_h) / 2)
        frame.rect(x - 10, y - 10, spread_w + 20, spread_h + 20, COVER)
        page_w = (spread_w - 16) / 2
        frame.rect(x, y, page_w, spread_h, PAPER)
        frame.rect(x + page_w + 16, y, page_w, spread_h, PAPER)
        frame.rect(x + page_w, y, 16, spread_h, SPINE)
        title = book.title if book is not None else "Missing book"
        frame.label(title, width / 2, y + spread_h + 22, 18, "center", "center", INK, bold=True)

        text_width = max(80, page_w - 36)
        rows = max(6, int((spread_h - 48) / _STEP))
        pages = book.pages(text_width, rows, run_width) if book is not None else ()
        self._page_count = max(1, len(pages))
        self.page = min(max(0, self.page), self._page_count - 1)
        self.page -= self.page % 2
        shown = [self.page, self.page + 1]
        for slot, page_index in enumerate(shown):
            left = x if slot == 0 else x + page_w + 16
            if page_index < len(pages):
                self._draw_page(frame, pages[page_index], left, y, page_w, spread_h)
            number = f"{page_index + 1}" if page_index < len(pages) else ""
            if number:
                frame.label(number, left + page_w / 2, y + 16, 12, "center", "center", MUTED)
            action = "book:prev" if slot == 0 else "book:next"
            enabled = self.page > 0 if slot == 0 else self.page + 2 < self._page_count
            frame.hit(left, y, page_w, spread_h, action, enabled)

        self._button(frame, x, 16, "Previous", "book:prev", self.page > 0)
        self._button(frame, x + spread_w - 140, 16, "Next", "book:next", self.page + 2 < self._page_count)
        self._button(frame, x + spread_w / 2 - 60, 16, "Close", "book:close", True)
        return frame

    def _draw_page(self, frame, page, left, bottom, page_w, page_h):
        cursor = bottom + page_h - 30
        margin = 18
        limit = left + page_w - margin
        for line in page.lines:
            size = _SIZE.get(line.kind, 14)
            pen = left + margin
            widths = []
            fonts = []
            for text, style in line.runs:
                color, bold, italic = _font(line.kind, style)
                fonts.append((color, bold, italic))
                widths.append(text_width(text, size, bold, italic))
            if line.kind == "code" and line.text.strip():
                bar = min(page_w - margin * 2, max(sum(widths) + 8, 12))
                frame.rect(left + margin - 4, cursor - 5, bar, _STEP - 4, CODE_PAPER)
            for (text, style), (color, bold, italic), width in zip(line.runs, fonts, widths):
                if pen >= limit:
                    break
                frame.label(text, pen, cursor, size, "left", "center", color, bold=bold, italic=italic)
                pen += width
            cursor -= _STEP

    def _button(self, frame, x, y, text, action, enabled):
        if not enabled:
            color = BUTTON_DISABLED
        elif self.hover == action:
            color = BUTTON_HOVER
        else:
            color = BUTTON
        frame.rect(x, y, 120, 32, color)
        frame.label(text, x + 60, y + 16, 16, "center", "center")
        frame.hit(x, y, 120, 32, action, enabled)
