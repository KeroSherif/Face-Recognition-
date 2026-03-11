"""Main GUI application – builds the interface and runs the video loop."""

import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import (
    BooleanVar, Canvas, DoubleVar, Entry, Frame, IntVar, Label,
    Scale as TkScale, StringVar, Tk, filedialog, messagebox,
)

import cv2
import numpy as np
from PIL import Image, ImageTk

from gui.theme import COLORS as C, FONT, FONT_BOLD, FONT_MONO
from gui.widgets import FPSBar, NeonButton, PulsingDot, RoundedCard, ToggleSwitch
from engine.recognition import FaceRecognitionEngine
from engine.analyzer import FaceAnalyzer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SmartFaceGUI:
    """Top-level controller: owns the Tk window, engine, and analyzer."""

    def __init__(self, root: Tk):
        self.root = root
        self.root.title("Smart Face Recognition Studio")
        self.root.geometry("1280x800")
        self.root.minsize(1050, 700)
        self.root.configure(bg=C["bg"])

        # ── paths ──
        self.known_dir = PROJECT_ROOT / "known_faces"
        self.known_dir.mkdir(parents=True, exist_ok=True)

        cascade_path = PROJECT_ROOT / "assets" / "haarcascade_frontalface_default.xml"

        # ── engine & analyzer ──
        self.engine = FaceRecognitionEngine(self.known_dir)
        self.analyzer = FaceAnalyzer(cascade_path, self.engine)

        # ── runtime state ──
        self.stop_event = threading.Event()
        self.worker = None
        self.last_inference: list = []
        self._display_frame = None
        self._photo_image = None
        self._display_running = False
        self._recording = False
        self._video_writer = None
        self._output_dir = PROJECT_ROOT / "output"
        self._output_dir.mkdir(parents=True, exist_ok=True)

        # ── Tk variables ──
        self.source_var          = StringVar(value="Webcam")
        self.name_var            = StringVar(value="")
        self.selected_image_var  = StringVar(value="")

        self.show_age_var        = BooleanVar(value=True)
        self.show_gender_var     = BooleanVar(value=True)
        self.show_emotion_var    = BooleanVar(value=True)
        self.show_recognition_var = BooleanVar(value=True)

        self.scale_var           = DoubleVar(value=0.70)
        self.analyze_every_var   = IntVar(value=4)
        self.recognize_every_var = IntVar(value=8)
        self.threshold_var       = DoubleVar(value=0.36)

        self.status_var = StringVar(value="Ready")

        # ── build UI ──
        self._build_ui()
        self._refresh_known_faces_label()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ═══════════════════════ BUILD UI ════════════════════════════════

    def _build_ui(self):
        self._build_header()
        body = Frame(self.root, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=18, pady=(0, 14))
        self._build_sidebar(body)
        self._build_main_panel(body)

    # ─── Header ──────────────────────────────────────────────────────
    def _build_header(self):
        hdr = Frame(self.root, bg=C["sidebar"], height=74)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        inner = Frame(hdr, bg=C["sidebar"])
        inner.pack(fill="both", expand=True, padx=22, pady=12)

        Label(inner, text="\U0001F9E0", font=(FONT, 26),
              bg=C["sidebar"], fg=C["accent"]).pack(side="left", padx=(0, 12))

        text_frame = Frame(inner, bg=C["sidebar"])
        text_frame.pack(side="left", fill="y")
        Label(text_frame, text="Smart Face Recognition Studio",
              font=(FONT_BOLD, 17), bg=C["sidebar"], fg=C["text"]).pack(anchor="w")
        Label(text_frame,
              text="Real-time face detection, analysis & recognition  \u2022  Optimized for live streaming",
              font=(FONT, 9), bg=C["sidebar"], fg=C["text_dim"]).pack(anchor="w")

        status_fr = Frame(inner, bg=C["sidebar"])
        status_fr.pack(side="right")
        self.status_dot = PulsingDot(status_fr, size=12)
        self.status_dot.pack(side="left", padx=(0, 6))
        self.status_lbl = Label(status_fr, textvariable=self.status_var,
                                font=(FONT_MONO, 9), bg=C["sidebar"], fg=C["text_dim"])
        self.status_lbl.pack(side="left")

        Canvas(self.root, height=2, bg=C["accent_dim"], highlightthickness=0).pack(fill="x")

    # ─── Sidebar ─────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb = Frame(parent, bg=C["sidebar"], width=295)
        sb.pack(side="left", fill="y", padx=(0, 14), pady=(12, 0))
        sb.pack_propagate(False)

        # Source selector
        self._section_label(sb, "\U0001F3AF  INPUT SOURCE")
        src_card = self._make_card(sb, height=110)
        src_inner = Frame(src_card, bg=C["card"])
        src_inner.place(relx=0.05, rely=0.12, relwidth=0.9, relheight=0.78)
        sources = [
            ("\U0001F4F7  Webcam",       "Webcam"),
            ("\U0001F4C1  Video File",   "Video File"),
            ("\U0001F5BC  Single Image", "Single Image"),
        ]
        for txt, val in sources:
            rb = Frame(src_inner, bg=C["card"], cursor="hand2")
            rb.pack(fill="x", pady=1)
            sel = self.source_var.get() == val
            dot = Label(rb, text="\u25CF" if sel else "\u25CB",
                        font=(FONT, 10),
                        fg=C["accent"] if sel else C["text_muted"], bg=C["card"])
            dot.pack(side="left", padx=(4, 8))
            lbl = Label(rb, text=txt, font=(FONT, 10), bg=C["card"], fg=C["text"])
            lbl.pack(side="left")
            for w in (rb, dot, lbl):
                w.bind("<Button-1>", lambda _e, v=val: self._select_source(v))

        # Overlay toggles
        self._section_label(sb, "\U0001F39B  OVERLAY OPTIONS")
        tog_card = self._make_card(sb, height=142)
        tog_inner = Frame(tog_card, bg=C["card"])
        tog_inner.place(relx=0.05, rely=0.08, relwidth=0.9, relheight=0.84)
        for lbl_text, var, ico in [
            ("Recognition", self.show_recognition_var, "\U0001F464"),
            ("Age",         self.show_age_var,         "\U0001F382"),
            ("Gender",      self.show_gender_var,      "\u2642\uFE0F"),
            ("Emotion",     self.show_emotion_var,     "\U0001F60A"),
        ]:
            row = Frame(tog_inner, bg=C["card"])
            row.pack(fill="x", pady=2)
            Label(row, text=f"{ico}  {lbl_text}", font=(FONT, 10),
                  bg=C["card"], fg=C["text"]).pack(side="left")
            ToggleSwitch(row, variable=var).pack(side="right", padx=(0, 4))

        # Save face
        self._section_label(sb, "\U0001F4BE  SAVE NEW FACE")
        save_card = self._make_card(sb, height=120)
        save_inner = Frame(save_card, bg=C["card"])
        save_inner.place(relx=0.05, rely=0.1, relwidth=0.9, relheight=0.8)

        entry_fr = Frame(save_inner, bg=C["entry_border"], bd=0, highlightthickness=0)
        entry_fr.pack(fill="x", pady=(0, 8), ipady=1, ipadx=1)
        self.name_entry = Entry(entry_fr, textvariable=self.name_var,
                                bg=C["entry_bg"], fg=C["text"], insertbackground=C["accent"],
                                font=(FONT, 10), bd=0, relief="flat")
        self.name_entry.pack(fill="x", padx=2, pady=2, ipady=4)
        self._add_placeholder(self.name_entry, "Enter name...")

        btn_row = Frame(save_inner, bg=C["card"])
        btn_row.pack(fill="x")
        NeonButton(btn_row, text="Choose Photo", icon="\U0001F4F7",
                   command=self._pick_image, color=C["card_border"],
                   hover="#1e2d5a", text_color=C["text"],
                   width=125, height=32, font_size=9).pack(side="left", padx=(0, 6))
        NeonButton(btn_row, text="Save", icon="\U0001F4BE",
                   command=self._save_face, color=C["accent2"],
                   hover=C["accent2_dim"], text_color="#fff",
                   width=100, height=32, font_size=9).pack(side="left")

        self.sel_img_lbl = Label(save_inner, text="No image selected",
                                 font=(FONT, 8), bg=C["card"], fg=C["text_muted"])
        self.sel_img_lbl.pack(anchor="w", pady=(6, 0))

        # Performance tuning
        self._section_label(sb, "\u26A1  PERFORMANCE")
        perf_card = self._make_card(sb, height=175)
        perf_inner = Frame(perf_card, bg=C["card"])
        perf_inner.place(relx=0.05, rely=0.06, relwidth=0.9, relheight=0.88)

        s_row = Frame(perf_inner, bg=C["card"])
        s_row.pack(fill="x", pady=(2, 4))
        Label(s_row, text="Render Scale", font=(FONT, 9),
              bg=C["card"], fg=C["text"]).pack(side="left")
        self.scale_val_lbl = Label(s_row, text="70%", font=(FONT_MONO, 9, "bold"),
                                   bg=C["card"], fg=C["accent"])
        self.scale_val_lbl.pack(side="right")

        self.scale_slider = TkScale(
            perf_inner, from_=45, to=100, orient="horizontal",
            bg=C["card"], fg=C["accent"], troughcolor=C["entry_bg"],
            highlightthickness=0, bd=0, sliderrelief="flat",
            activebackground=C["accent"], font=(FONT_MONO, 8),
            showvalue=False, command=self._on_scale_change,
        )
        self.scale_slider.set(70)
        self.scale_slider.pack(fill="x", pady=(0, 6))

        for lbl, var, lo, hi in [
            ("Analyze every N",     self.analyze_every_var,   1,    15),
            ("Recognize every N",   self.recognize_every_var, 1,    20),
            ("Threshold",           self.threshold_var,       0.20, 0.80),
        ]:
            row = Frame(perf_inner, bg=C["card"])
            row.pack(fill="x", pady=2)
            Label(row, text=lbl, font=(FONT, 8),
                  bg=C["card"], fg=C["text_dim"]).pack(side="left")
            ve = Entry(row, width=5, bg=C["entry_bg"], fg=C["accent"],
                       insertbackground=C["accent"], font=(FONT_MONO, 9),
                       bd=0, relief="flat", justify="center")
            ve.pack(side="right", padx=(4, 0))
            if isinstance(var, IntVar):
                ve.insert(0, str(var.get()))
                ve.bind("<FocusOut>",
                        lambda _e, v=var, lo_=int(lo), hi_=int(hi), ent=ve:
                        self._clamp_int(v, ent, lo_, hi_))
            else:
                ve.insert(0, f"{var.get():.2f}")
                ve.bind("<FocusOut>",
                        lambda _e, v=var, lo_=lo, hi_=hi, ent=ve:
                        self._clamp_float(v, ent, lo_, hi_))

    # ─── Main panel ──────────────────────────────────────────────────
    def _build_main_panel(self, parent):
        mp = Frame(parent, bg=C["bg"])
        mp.pack(side="right", fill="both", expand=True, pady=(12, 0))

        # ── Live Video Preview ──
        self._section_label(mp, "\U0001F4FA  LIVE PREVIEW")

        video_border = Frame(mp, bg=C["card_border"], bd=0)
        video_border.pack(fill="both", expand=True, pady=(0, 10))

        self.video_canvas = Canvas(
            video_border, bg="#000000", highlightthickness=0, cursor="crosshair",
        )
        self.video_canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self.video_canvas.bind("<Configure>", self._on_video_resize)

        # ── Bottom Control Bar ──
        bar = Frame(mp, bg=C["bg"])
        bar.pack(fill="x", pady=(0, 6))

        NeonButton(bar, text="START", icon="\u25B6",
                   command=self.start, color=C["accent"],
                   hover="#33f0ff", text_color="#000",
                   width=160, height=42, font_size=11).pack(side="left", padx=(0, 8))
        NeonButton(bar, text="STOP", icon="\u25A0",
                   command=self.stop, color=C["warn"],
                   hover="#ff8b5e", text_color="#fff",
                   width=160, height=42, font_size=11).pack(side="left", padx=(0, 8))
        NeonButton(bar, text="EXIT", icon="\u2716",
                   command=self._on_close, color=C["danger"],
                   hover="#f87171", text_color="#fff",
                   width=100, height=42, font_size=11).pack(side="left")

        # Screenshot & Record
        media_fr = Frame(bar, bg=C["bg"])
        media_fr.pack(side="left", padx=(16, 0))
        NeonButton(media_fr, text="Screenshot", icon="\U0001F4F8",
                   command=self._take_screenshot, color=C["accent2"],
                   hover=C["accent2_dim"], text_color="#fff",
                   width=130, height=42, font_size=10).pack(side="left", padx=(0, 6))
        self._rec_btn = NeonButton(media_fr, text="Record", icon="\u23FA",
                   command=self._toggle_recording, color=C["danger"],
                   hover="#f87171", text_color="#fff",
                   width=120, height=42, font_size=10)
        self._rec_btn.pack(side="left")

        # Right side of bar: FPS + known faces
        info_fr = Frame(bar, bg=C["bg"])
        info_fr.pack(side="right")

        self.fps_bar = FPSBar(info_fr, width=160, height=20)
        self.fps_bar.pack(side="right", padx=(10, 0))
        Label(info_fr, text="\U0001F3AE", font=(FONT, 10),
              bg=C["bg"], fg=C["text_dim"]).pack(side="right", padx=(10, 4))

        self.known_faces_lbl = Label(info_fr, text="0", font=(FONT_BOLD, 13),
                                     bg=C["bg"], fg=C["accent2"])
        self.known_faces_lbl.pack(side="right")
        Label(info_fr, text="\U0001F465  Known Faces", font=(FONT, 10),
              bg=C["bg"], fg=C["text_dim"]).pack(side="right", padx=(0, 6))

        # Show placeholder
        self.root.after(50, self._show_placeholder)

    # ═══════════════════════ UI HELPERS ══════════════════════════════

    @staticmethod
    def _section_label(parent, text):
        Label(parent, text=text, font=(FONT_BOLD, 9),
              bg=parent["bg"], fg=C["text_muted"]).pack(anchor="w", pady=(10, 4), padx=2)

    @staticmethod
    def _make_card(parent, height=120):
        card = RoundedCard(parent, radius=14, bg_color=C["card"],
                           border_color=C["card_border"], height=height)
        card.pack(fill="x")
        return card

    @staticmethod
    def _add_placeholder(entry: Entry, placeholder: str):
        def _in(_):
            if entry.get() == placeholder:
                entry.delete(0, "end")
                entry.config(fg=C["text"])

        def _out(_):
            if not entry.get():
                entry.insert(0, placeholder)
                entry.config(fg=C["text_muted"])

        entry.insert(0, placeholder)
        entry.config(fg=C["text_muted"])
        entry.bind("<FocusIn>", _in)
        entry.bind("<FocusOut>", _out)

    def _select_source(self, value):
        self.source_var.set(value)
        for widget in self.root.winfo_children():
            self._refresh_source_dots(widget)

    def _refresh_source_dots(self, widget):
        try:
            children = widget.winfo_children()
        except Exception:
            return
        for child in children:
            self._refresh_source_dots(child)
            if isinstance(child, Label):
                txt = child.cget("text")
                if txt in ("\u25CF", "\u25CB"):
                    parent = child.master
                    for sib in parent.winfo_children():
                        if isinstance(sib, Label) and sib is not child:
                            for src_lbl, src_val in [
                                ("\U0001F4F7  Webcam", "Webcam"),
                                ("\U0001F4C1  Video File", "Video File"),
                                ("\U0001F5BC  Single Image", "Single Image"),
                            ]:
                                if sib.cget("text") == src_lbl:
                                    sel = self.source_var.get() == src_val
                                    child.config(
                                        text="\u25CF" if sel else "\u25CB",
                                        fg=C["accent"] if sel else C["text_muted"],
                                    )

    def _on_scale_change(self, val):
        iv = int(float(val))
        self.scale_var.set(iv / 100.0)
        self.scale_val_lbl.config(text=f"{iv}%")

    @staticmethod
    def _clamp_int(var, entry, lo, hi):
        try:
            v = max(lo, min(hi, int(entry.get())))
        except ValueError:
            v = var.get()
        var.set(v)
        entry.delete(0, "end")
        entry.insert(0, str(v))

    @staticmethod
    def _clamp_float(var, entry, lo, hi):
        try:
            v = max(lo, min(hi, float(entry.get())))
        except ValueError:
            v = var.get()
        var.set(v)
        entry.delete(0, "end")
        entry.insert(0, f"{v:.2f}")

    # ═══════════════════════ FACE SAVE ══════════════════════════════

    def _pick_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")])
        if path:
            self.selected_image_var.set(path)
            self.sel_img_lbl.config(text=Path(path).name, fg=C["accent"])

    def _save_face(self):
        name = self.name_var.get().strip()
        image_path = self.selected_image_var.get()

        if not name or name == "Enter name...":
            messagebox.showwarning("Missing Name", "Please type a name first.")
            return
        if not image_path:
            messagebox.showwarning("Missing Image", "Please choose an image first.")
            return

        safe = "".join(ch for ch in name if ch.isalnum() or ch in ("_", "-", " ")).strip()
        if not safe:
            messagebox.showwarning("Invalid Name", "Name contains unsupported characters.")
            return

        dst = self.known_dir / f"{safe}.jpg"
        shutil.copy(image_path, dst)
        self.status_var.set(f"Saved: {dst.name}")
        self.engine.load_embeddings(force=True)
        self._refresh_known_faces_label()

    def _refresh_known_faces_label(self):
        count = self.engine.known_count()
        self.root.after(0, lambda: self.known_faces_lbl.config(text=str(count)))

    # ═══════════════════════ SCREENSHOT / RECORDING ══════════════════

    def _take_screenshot(self):
        frame = self._display_frame
        if frame is None:
            self.status_var.set("No frame to capture")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._output_dir / f"screenshot_{ts}.png"
        cv2.imwrite(str(path), frame)
        self.status_var.set(f"Screenshot saved: {path.name}")

    def _toggle_recording(self):
        if self._recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        frame = self._display_frame
        if frame is None:
            self.status_var.set("Start stream first")
            return
        h, w = frame.shape[:2]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._output_dir / f"recording_{ts}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._video_writer = cv2.VideoWriter(str(path), fourcc, 20.0, (w, h))
        self._recording = True
        self._rec_path = path
        self.status_var.set("Recording...")
        self._rec_btn._color = C["success"]
        self._rec_btn._draw(C["success"])

    def _stop_recording(self):
        self._recording = False
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        self.status_var.set(f"Recording saved: {self._rec_path.name}")
        self._rec_btn._color = C["danger"]
        self._rec_btn._draw(C["danger"])

    # ═══════════════════════ START / STOP ════════════════════════════

    def start(self):
        if self.worker and self.worker.is_alive():
            self.status_var.set("Already running")
            return
        self.stop_event.clear()
        self._display_frame = None
        self.fps_bar.set(0)
        self._start_display_loop()
        self.status_var.set("Loading known faces...")
        self.status_dot.set_color(C["warn"], glow=True)
        self.worker = threading.Thread(target=self._run_stream, daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        self.status_var.set("Stopping...")
        self.status_dot.set_color(C["warn"], glow=True)

    def _set_status(self, text: str):
        def _apply():
            self.status_var.set(text)
            if "Running" in text:
                self.status_dot.set_color(C["success"], glow=True)
            elif "Stopped" in text or "Ready" in text:
                self.status_dot.set_color(C["text_muted"], glow=False)
        self.root.after(0, _apply)

    def _set_fps(self, fps: float):
        self.root.after(0, lambda: self.fps_bar.set(fps))

    # ═══════════════════════ DISPLAY LOOP ════════════════════════════

    def _show_placeholder(self):
        """Draw placeholder text on the video canvas."""
        self.video_canvas.delete("all")
        cw = max(self.video_canvas.winfo_width(), 200)
        ch = max(self.video_canvas.winfo_height(), 150)
        self.video_canvas.create_text(
            cw // 2, ch // 2 - 25,
            text="\U0001F4F7", font=(FONT, 48), fill=C["text_muted"],
        )
        self.video_canvas.create_text(
            cw // 2, ch // 2 + 35,
            text="Press START to begin", font=(FONT, 14), fill=C["text_muted"],
        )

    def _on_video_resize(self, _event=None):
        if self._display_frame is None and not self._display_running:
            self._show_placeholder()

    def _start_display_loop(self):
        if self._display_running:
            return
        self._display_running = True
        self._tick_display()

    def _stop_display_loop(self):
        self._display_running = False

    def _tick_display(self):
        """Periodically blit the latest frame onto the video canvas."""
        if not self._display_running:
            return
        frame = self._display_frame
        if frame is not None:
            self._blit_frame(frame)
        self.root.after(16, self._tick_display)  # ~60 Hz

    def _blit_frame(self, frame: np.ndarray):
        cw = self.video_canvas.winfo_width()
        ch = self.video_canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        fw, fh = pil.size
        ratio = min(cw / fw, ch / fh)
        new_w, new_h = int(fw * ratio), int(fh * ratio)
        if new_w > 0 and new_h > 0:
            pil = pil.resize((new_w, new_h), Image.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(pil)
        self.video_canvas.delete("all")
        self.video_canvas.create_image(
            cw // 2, ch // 2, anchor="center", image=self._photo_image,
        )

    # ═══════════════════════ VIDEO LOOP ══════════════════════════════

    def _run_stream(self):
        self.engine.load_embeddings()
        self._refresh_known_faces_label()

        source = self.source_var.get()
        cap = None

        if source == "Webcam":
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif source == "Video File":
            path = filedialog.askopenfilename(
                filetypes=[("Video Files", "*.mp4;*.avi;*.mov;*.mkv")])
            if not path:
                self._set_status("No video selected")
                return
            cap = cv2.VideoCapture(path)
        else:  # Single Image
            path = filedialog.askopenfilename(
                filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")])
            if not path:
                self._set_status("No image selected")
                return
            frame = cv2.imread(path)
            if frame is None:
                self._set_status("Could not read image")
                return
            scale = max(0.45, min(1.0, float(self.scale_var.get())))
            small = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_LINEAR)
            ann = self.analyzer.analyze(
                small, 0,
                show_recognition=self.show_recognition_var.get(),
                show_age=self.show_age_var.get(),
                show_gender=self.show_gender_var.get(),
                show_emotion=self.show_emotion_var.get(),
                recognize_every=1,
                threshold=self.threshold_var.get(),
            )
            self.analyzer.draw(frame, ann, scale)
            self._display_frame = frame
            self._set_status("Image analyzed")
            return

        if not cap or not cap.isOpened():
            self._set_status("Could not open source")
            return

        self._set_status("Running...")
        frame_idx = 0
        fps = 0.0
        t_prev = time.perf_counter()

        try:
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                scale = max(0.45, min(1.0, float(self.scale_var.get())))
                small = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_LINEAR)

                if frame_idx % max(1, self.analyze_every_var.get()) == 0:
                    self.last_inference = self.analyzer.analyze(
                        small, frame_idx,
                        show_recognition=self.show_recognition_var.get(),
                        show_age=self.show_age_var.get(),
                        show_gender=self.show_gender_var.get(),
                        show_emotion=self.show_emotion_var.get(),
                        recognize_every=self.recognize_every_var.get(),
                        threshold=self.threshold_var.get(),
                    )

                self.analyzer.draw(frame, self.last_inference, scale)

                now = time.perf_counter()
                dt = now - t_prev
                t_prev = now
                if dt > 0:
                    cur = 1.0 / dt
                    fps = cur if fps == 0 else (fps * 0.92 + cur * 0.08)
                    self._set_fps(fps)

                self._display_frame = frame

                # Write frame to video if recording
                if self._recording and self._video_writer is not None:
                    self._video_writer.write(frame)
        finally:
            if self._recording:
                self._recording = False
                if self._video_writer is not None:
                    self._video_writer.release()
                    self._video_writer = None
            if cap is not None:
                cap.release()
            self.stop_event.set()
            self._set_status("Stopped")
            self.root.after(300, self._stop_display_loop)

    def _on_close(self):
        self.stop()
        self.root.after(150, self.root.destroy)
