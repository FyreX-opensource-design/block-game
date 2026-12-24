"""MCA-style talk panel for Silkins and other NPCs."""

from client.menu import HitBox, LabelSpec

PANEL = (0.10, 0.08, 0.09, 0.94)
BUTTON = (0.42, 0.24, 0.34, 1.0)
BUTTON_HOVER = (0.56, 0.32, 0.44, 1.0)
INK = (244, 240, 230, 255)
MUTED = (210, 186, 198, 255)
HEART = (232, 96, 128, 255)
HEART_EMPTY = (92, 64, 74, 255)
TITLE = (244, 214, 226, 255)


class TalkState:
    def __init__(self):
        self.open = False
        self.uuid = ""
        self.name = "Silkin"
        self.hearts = 0
        self.text = ""
        self.options = []
        self.hits = []

    def open_talk(self, state):
        self.open = True
        self.apply(state)

    def apply(self, state):
        state = state or {}
        self.uuid = str(state.get("uuid") or self.uuid)
        self.name = str(state.get("name") or self.name or "Silkin")
        try:
            self.hearts = max(0, min(10, int(state.get("hearts", self.hearts) or 0)))
        except (TypeError, ValueError):
            self.hearts = 0
        self.text = str(state.get("text") or "")
        options = []
        for item in state.get("options") or ():
            if isinstance(item, dict):
                options.append((str(item.get("id") or ""), str(item.get("label") or "")))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                options.append((str(item[0]), str(item[1])))
        self.options = options

    def close(self):
        self.open = False
        self.hits = []

    def hit(self, x, y):
        for box in self.hits:
            if box.x <= x <= box.x + box.w and box.y <= y <= box.y + box.h:
                return box.action
        return None

    def layout(self, width, height, hover=None):
        """Return panel rects and labels. Coordinates match the window, y up."""
        self.hits = []
        if not self.open:
            return [], []
        panel_w = min(560, max(320, width - 48))
        option_h = 28
        panel_h = 168 + option_h * max(1, len(self.options))
        x = (width - panel_w) * 0.5
        y = 36
        rects = [(x, y, panel_w, panel_h, PANEL)]
        labels = [
            LabelSpec(self.name, x + 18, y + panel_h - 24, size=20, color=TITLE, bold=True),
            LabelSpec(self._heart_line(), x + panel_w - 18, y + panel_h - 24, size=16, anchor_x="right", color=HEART),
        ]
        text_y = y + panel_h - 58
        for line in _wrap(self.text, 54):
            labels.append(LabelSpec(line, x + 18, text_y, size=15, color=INK))
            text_y -= 20
        button_y = y + 16 + option_h * (len(self.options) - 1)
        for key, label in self.options:
            bx = x + 16
            by = button_y
            bw = panel_w - 32
            color = BUTTON_HOVER if hover == key else BUTTON
            rects.append((bx, by, bw, option_h - 4, color))
            labels.append(LabelSpec(label, bx + 12, by + (option_h - 4) * 0.5, size=15, color=INK))
            self.hits.append(HitBox(bx, by, bw, option_h - 4, key))
            button_y -= option_h
        return rects, labels

    def _heart_line(self):
        filled = max(0, min(10, int(self.hearts)))
        return f"Hearts {filled}/10"


def _wrap(text, width):
    words = str(text or "").split()
    if not words:
        return [""]
    lines = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines[:5]
