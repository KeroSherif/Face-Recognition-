"""Custom Canvas-based widgets for the neon dark theme GUI."""

from tkinter import BooleanVar, Canvas, Frame, Tk

from gui.theme import COLORS as C, FONT, FONT_BOLD, FONT_MONO


def _round_rect_points(x1, y1, x2, y2, r):
    """Return smooth polygon points for a rounded rectangle."""
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


class RoundedCard(Canvas):
    """Canvas that draws a rounded-rect card background."""

    def __init__(self, parent, radius=18, bg_color=C["card"],
                 border_color=C["card_border"], **kw):
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("bg", parent["bg"] if isinstance(parent, (Frame, Canvas, Tk)) else C["bg"])
        super().__init__(parent, **kw)
        self._radius = radius
        self._bg_color = bg_color
        self._border_color = border_color
        self.bind("<Configure>", self._redraw)

    def _redraw(self, _event=None):
        self.delete("bg_rect")
        w, h, r = self.winfo_width(), self.winfo_height(), self._radius
        pts = [
            1 + r, 1, 1 + r, 1,
            w - 1 - r, 1, w - 1 - r, 1,
            w - 1, 1, w - 1, 1 + r, w - 1, 1 + r,
            w - 1, h - 1 - r, w - 1, h - 1 - r,
            w - 1, h - 1, w - 1 - r, h - 1, w - 1 - r, h - 1,
            1 + r, h - 1, 1 + r, h - 1,
            1, h - 1, 1, h - 1 - r, 1, h - 1 - r,
            1, 1 + r, 1, 1 + r, 1, 1,
        ]
        self.create_polygon(pts, smooth=True,
                            fill=self._bg_color, outline=self._border_color,
                            width=1.5, tags="bg_rect")
        self.tag_lower("bg_rect")


class NeonButton(Canvas):
    """Glowing rounded button with hover animation."""

    def __init__(self, parent, text="", icon="", command=None,
                 color=C["accent"], hover=None, text_color="#000",
                 width=160, height=38, font_size=10, **kw):
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("bg", parent["bg"] if isinstance(parent, (Frame, Canvas, Tk)) else C["bg"])
        kw.setdefault("cursor", "hand2")
        super().__init__(parent, width=width, height=height, **kw)
        self._color = color
        self._hover = hover or self._lighter(color)
        self._text_color = text_color
        self._text = f"{icon}  {text}" if icon else text
        self._command = command
        self._font = (FONT_BOLD, font_size)
        self._pressed = False

        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Configure>", lambda _: self._draw(self._color))
        self._draw(self._color)

    @staticmethod
    def _lighter(hex_color):
        r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
        r, g, b = min(255, r + 40), min(255, g + 40), min(255, b + 40)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw(self, fill):
        self.delete("all")
        w, h, r = self.winfo_width() or 160, self.winfo_height() or 38, 12
        for i in range(3, 0, -1):
            pts = _round_rect_points(2 - i, 2 - i, w - 2 + i, h - 2 + i, r + i)
            self.create_polygon(pts, smooth=True, fill="", outline=fill[:7], width=1.4)
        pts = _round_rect_points(2, 2, w - 2, h - 2, r)
        self.create_polygon(pts, smooth=True, fill=fill, outline=fill, width=0)
        self.create_text(w // 2, h // 2, text=self._text,
                         fill=self._text_color, font=self._font)

    def _on_enter(self, _):
        self._draw(self._hover)

    def _on_leave(self, _):
        self._draw(self._color)
        self._pressed = False

    def _on_press(self, _):
        self._pressed = True
        self._draw(self._color)

    def _on_release(self, _):
        if self._pressed and self._command:
            self._command()
        self._pressed = False
        self._draw(self._color)


class ToggleSwitch(Canvas):
    """Animated toggle switch tied to a BooleanVar."""

    WIDTH, HEIGHT, RAD = 44, 24, 10

    def __init__(self, parent, variable: BooleanVar, **kw):
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("bg", parent["bg"] if isinstance(parent, (Frame, Canvas, Tk)) else C["card"])
        kw.setdefault("cursor", "hand2")
        super().__init__(parent, width=self.WIDTH, height=self.HEIGHT, **kw)
        self._var = variable
        self.bind("<ButtonRelease-1>", self._toggle)
        self._var.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _draw(self):
        self.delete("all")
        on = self._var.get()
        bg = C["toggle_on"] if on else C["toggle_off"]
        w, h, r = self.WIDTH, self.HEIGHT, self.HEIGHT // 2
        pts = _round_rect_points(0, 0, w, h, r)
        self.create_polygon(pts, smooth=True, fill=bg, outline=bg)
        cx = w - r - 2 if on else r + 2
        self.create_oval(cx - self.RAD + 2, h // 2 - self.RAD + 2,
                         cx + self.RAD - 2, h // 2 + self.RAD - 2,
                         fill="#ffffff", outline="#ffffff")

    def _toggle(self, _):
        self._var.set(not self._var.get())


class FPSBar(Canvas):
    """Neon horizontal FPS gauge."""

    def __init__(self, parent, width=220, height=18, **kw):
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("bg", C["card"])
        super().__init__(parent, width=width, height=height, **kw)
        self._max = 60.0
        self._val = 0.0
        self.bind("<Configure>", lambda _: self.set(self._val))
        self.set(0)

    def set(self, fps: float):
        self._val = fps
        self.delete("all")
        w, h = self.winfo_width() or 220, self.winfo_height() or 18
        r = h // 2
        pts = _round_rect_points(1, 1, w - 1, h - 1, r)
        self.create_polygon(pts, smooth=True, fill=C["entry_bg"], outline=C["entry_border"])
        ratio = min(fps / self._max, 1.0)
        fw = max(int((w - 4) * ratio), 0)
        if fw > r * 2:
            color = C["success"] if ratio > 0.4 else (C["warn"] if ratio > 0.15 else C["danger"])
            pts2 = _round_rect_points(2, 2, 2 + fw, h - 2, r - 1)
            self.create_polygon(pts2, smooth=True, fill=color, outline=color)
        self.create_text(w // 2, h // 2, text=f"{fps:.1f} FPS",
                         fill=C["text"], font=(FONT_MONO, 8, "bold"))


class PulsingDot(Canvas):
    """Small status indicator dot."""

    def __init__(self, parent, size=14, **kw):
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("bg", parent["bg"] if isinstance(parent, (Frame, Canvas, Tk)) else C["card"])
        super().__init__(parent, width=size, height=size, **kw)
        self._size = size
        self._color = C["text_muted"]
        self._glow = False
        self._draw()

    def set_color(self, color, glow=False):
        self._color = color
        self._glow = glow
        self._draw()

    def _draw(self):
        self.delete("all")
        s, pad = self._size, 2
        if self._glow:
            self.create_oval(0, 0, s, s, fill="", outline=self._color, width=1)
        self.create_oval(pad, pad, s - pad, s - pad,
                         fill=self._color, outline=self._color)
