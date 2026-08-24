#!/usr/bin/env python3
"""Debug dashboard for the AI stereo laser targeting system."""

from __future__ import annotations

import json
import math
import random
import shutil
import sys
import threading
import time
import traceback
import tkinter as tk
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from camera import CSICamera, read_frames_parallel  # noqa: E402
from capture import ManualMark, save_capture  # noqa: E402
from phase1.fov_probe import (  # noqa: E402
    DEFAULT_TRAIN_STEPS,
    FovBounds,
    FovProbeProgress,
    estimate_fov_probe_seconds,
    estimate_train_at_range_seconds,
    probe_fov,
)
from phase1.galvo import SOFT_MAX, clamp_soft, try_open_galvo  # noqa: E402
from phase1.laser_detector import (  # noqa: E402
    detect_laser,
    draw_laser_dot,
    probe_red_laser,
)
from phase1.log import SWEEP_ROOT  # noqa: E402
from phase1.merge_sweeps import merge_csvs  # noqa: E402
from phase1.sweep import SweepProgress, SweepRunner  # noqa: E402
from phase1.train import (  # noqa: E402
    TRAINING_SUMMARY_PATH,
    TrainConfig,
    load_training_csv,
    train_model,
)
from phase2.mlp_model import MappingMLP  # noqa: E402
from phase2.stereo_matcher import (  # noqa: E402
    draw_stereo_frame,
    format_stereo_status,
    galvo_rect_from_center,
    match_stereo,
    normalized_stereo_centers,
)
from phase2.yolo_detector import Detection, YoloDetector, draw_detections  # noqa: E402

MODEL_PATH = Path("/mnt/ssd/models/mapping_model.pt")
MODELS_DIR = MODEL_PATH.parent
DATA_ROOT = Path("/mnt/ssd/data")
PREFS_PATH = Path(__file__).resolve().parent / "dashboard_prefs.json"
WINDOW_SIZE = "1600x920"
CONTENT_MIN_WIDTH = 1400
CONTENT_MIN_HEIGHT = 820
PLACEHOLDER_TEXT = "[ Unavailable — hardware not connected ]"
CAMERA_REFRESH_MS = 33  # ~30 FPS UI refresh
CAMERA_DISPLAY_SIZE = (340, 220)
LATENCY_EMA_ALPHA = 0.25
SOFT_BOX_HALF = SOFT_MAX  # max-range square = soft clamp (±0.95)
LEFT_RAIL_MIN = 420
RIGHT_RAIL_MIN = 220
CENTER_MIN = 520
# Multi-range probe distances (cm) — FOV→Train tags artifacts per selection.
MULTI_RANGE_CM: tuple[int, ...] = (20, 25, 30)
MERGED_RANGE_DIR = SWEEP_ROOT / "merged_20_25_30"
MERGED_MODEL_PATH = MODELS_DIR / "merged_20_25_30.pt"
RANGE_MODE_CUSTOM = "custom"
RANGE_MODE_SET = "set"
# Custom board distance (cm) — any positive int; tags as range_XXcm like set mode.
CUSTOM_RANGE_CM_MIN = 1
CUSTOM_RANGE_CM_MAX = 1000
CUSTOM_RANGE_CM_DEFAULT = 50
# Live track box: P1 only, laser stays on. Size = YOLO half × local MLP scale.
# Center+size update on every real match (EMA); hold last path if YOLO drops
# (lit box can blind cameras — no blanking duty cycle).
LIVE_BOX_SAMPLES_PER_EDGE = 12
LIVE_BOX_PPS = 12000
LIVE_BOX_PIXEL_EPS = 0.008  # update when YOLO box moves/resizes
LIVE_BOX_MIN_REWRITE_S = 0.05
LIVE_BOX_BLANK_SAMPLES = 8
LIVE_BOX_MIN_HALF = 0.04
LIVE_BOX_MAX_HALF = 0.45
LIVE_BOX_SIZE_SCALE = 0.9  # FOV fallback scale if Jacobian collapses
LIVE_BOX_JACOBIAN_EPS = 0.03  # norm-space probe for local galvo/pixel scale
LIVE_BOX_SMOOTH = 0.45  # EMA toward new center/size
LIVE_STEREO_MAX_PAIRS = 8
LIVE_MAX_STEREO_SKEW_MS = 50.0
LIVE_AIM_UI_INTERVAL_S = 0.1
LIVE_TRACK_POLL_S = 0.004
# Red-pointer live track: downsample detect + galvo smoothing.
LIVE_RED_DETECT_MAX_SIDE = 640
LIVE_RED_AIM_EPS = 0.003  # skip tiny USB rewrites
LIVE_RED_SMOOTH = 0.60  # EMA toward new gx/gy (higher = snappier)
LIVE_RED_MAX_STEP = 0.15  # clamp one-frame galvo jumps (outlier bloom swaps)
LIVE_RED_MAX_FRAME_AGE_S = 0.150  # unused legacy; kept for prefs compatibility
LIVE_RED_HIT_CONFIRM = 2  # consecutive stereo hits before lighting
LIVE_RED_MISS_GRACE = 5  # hold last aim through brief dropouts, then blank
# Detection worker idle poll when no new camera frames are waiting.
DETECT_IDLE_POLL_S = 0.005

# Per-stage keys for the Latency Breakdown panel.
STAGE_CAMERA_READ = "camera_read"
STAGE_YOLO_BATCH = "yolo_batch"
STAGE_MLP_INFERENCE = "mlp_inference"

LATENCY_STAGES: tuple[tuple[str, str, str], ...] = (
    (STAGE_CAMERA_READ, "Camera read", "Grab newest frame from both cameras"),
    (STAGE_YOLO_BATCH, "YOLO batch", "Person detection inference (YOLO / Stereo modes)"),
    (STAGE_MLP_INFERENCE, "MLP inference", "Pixel → galvo mapping"),
)


class UI:
    """Retina-Burn-Inator visual tokens — sampled from assets Doofenshmirtz art."""

    # Sky behind the tower
    BG = "#5EC8F0"
    BG_DEEP = "#3BB0DC"
    # Building purple body / panels
    SURFACE = "#8E8EB8"
    SURFACE_MUTED = "#6F6F9C"
    SURFACE_DISABLED = "#5A5A82"
    SURFACE_LIGHT = "#A8A8D0"
    BORDER = "#4A4A72"
    BORDER_SOFT = "#7A7AA8"
    # Neon green sign glow (primary accent)
    ACCENT = "#45BF8C"
    ACCENT_BRIGHT = "#7AF8A8"
    ACCENT_SOFT = "#B6FFD4"
    ACCENT_DARK = "#1F7A55"
    # Sign / chrome
    HEADER_BG = "#6A6A98"
    HEADER_BORDER = "#3D355B"
    # Dark purple lettering on the neon sign — prefer white for readability
    TEXT = "#2A2248"
    TEXT_ON_NEON = "#FFFFFF"
    TEXT_ON_PURPLE = "#F0EEF8"
    TEXT_MUTED = "#3D355B"
    TEXT_DIM = "#4E4670"
    TEXT_LIGHT = "#E8E6F4"
    TEXT_WHITE = "#FFFFFF"
    SUCCESS = "#FFFFFF"
    WARNING = "#FFE08A"
    DANGER = "#C41E3A"
    DANGER_STRONG = "#8B0000"
    LIVE = "#FFFFFF"
    ORANGE = "#E07020"
    FEED_BG = "#2A2248"
    FEED_FG = "#A8A8D0"
    FEED_HIDDEN = "#6F6F9C"
    # Laser-armed = only the master-arm card goes red (no full-UI wash)
    WARN_BG = "#5EC8F0"
    WARN_SURFACE = "#8E8EB8"
    WARN_SURFACE_MUTED = "#6F6F9C"
    WARN_BORDER = "#4A4A72"
    WARN_HEADER = "#6A6A98"
    WARN_TEXT = "#FFFFFF"
    WARN_TEXT_MUTED = "#FFE4E4"
    WARN_BANNER_ON = "#C41E3A"
    WARN_BANNER_OFF = "#3D355B"
    SELF_DESTRUCT_RED = "#E10600"
    SELF_DESTRUCT_DARK = "#8B0000"
    SELF_DESTRUCT_RING = "#FF4D4D"
    FONT = ("DejaVu Sans", 10)
    FONT_SM = ("DejaVu Sans", 9)
    FONT_XS = ("DejaVu Sans", 8)
    FONT_BOLD = ("DejaVu Sans", 11, "bold")
    FONT_TITLE = ("DejaVu Sans", 10, "bold")
    FONT_BRAND = ("DejaVu Serif", 22, "bold")
    FONT_BRAND_FALLBACK = ("DejaVu Sans", 20, "bold")
    FONT_LASER = ("DejaVu Sans", 22, "bold")
    FONT_LASER_SUB = ("DejaVu Sans", 11, "bold")
    FONT_MONO = ("DejaVu Sans Mono", 12)
    FONT_MONO_LG = ("DejaVu Sans Mono", 22, "bold")
    FONT_ITALIC = ("DejaVu Sans", 9, "italic")
    FONT_SECTION = ("DejaVu Sans", 9, "bold")


def _brand_font() -> tuple:
    """Prefer a chunky serif like the Doofenshmirtz sign lettering."""
    try:
        # Probe by creating a throwaway root-less font request via tkinter after root exists;
        # callers that run pre-root should use FONT_BRAND_FALLBACK.
        return UI.FONT_BRAND
    except Exception:
        return UI.FONT_BRAND_FALLBACK


class DetectionMode(str, Enum):
    YOLO = "yolo"
    STEREO = "stereo"
    LASER = "laser"


class AppPhase(str, Enum):
    PHASE1 = "phase1"
    PHASE2 = "phase2"
    HOWTO = "howto"


# How-it-works screen: manual slides for a recorded walkthrough (Phase 2 focus).
HOWTO_SLIDES: tuple[dict, ...] = (
    {
        "id": "hook",
        "chip": "Hook",
        "chapter": "01 · Live targeting",
        "headline": "See it. Map it. Hit it.",
        "sub": "Two cameras watch the scene. A small neural net aims a laser through fast mirrors — in real time.",
        "scene": "pipeline",
        "script": (
            "This is a stereo-camera laser targeting system. "
            "Two cameras watch the same scene, a tiny neural network figures out where to aim, "
            "and a galvanometer steers a laser onto the target — live."
        ),
    },
    {
        "id": "see",
        "chip": "See",
        "chapter": "02 · Cameras",
        "headline": "Two eyes on the target.",
        "sub": "Each camera runs object detection. We match the same object across both views and pull a stereo coordinate pair.",
        "scene": "cameras",
        "script": (
            "It starts with the cameras. We have a stereo pair — left and right — looking at the same space. "
            "Object detection runs on both feeds, we keep the target we care about, "
            "and we match it across the two views so we know where that object sits in both images."
        ),
    },
    {
        "id": "mlp",
        "chip": "MLP",
        "chapter": "03 · Mapping",
        "headline": "Cameras feed the MLP.",
        "sub": "Stereo pixels (x1,y1,x2,y2) go into a small multilayer perceptron. It outputs galvo aim angles (gx, gy).",
        "scene": "mlp",
        "script": (
            "Those stereo coordinates feed into an MLP — a multilayer perceptron. "
            "[Briefly explain what an MLP is in your own words.] "
            "In this system it's doing one job: take the four numbers from the two cameras "
            "and predict the mirror angles that point the laser at that same physical spot."
        ),
    },
    {
        "id": "aim",
        "chip": "Aim",
        "chapter": "04 · Galvo + laser",
        "headline": "Mirrors steer the beam.",
        "sub": "The MLP's angles drive the galvanometer. Tiny mirrors deflect the green laser onto the target.",
        "scene": "galvo",
        "script": (
            "The network's output goes to the galvanometer — basically two tiny mirrors that can flick extremely fast. "
            "Those mirrors aim the laser. So the path is simple: cameras see the target, "
            "the MLP maps that to aim angles, the galvo points the beam."
        ),
    },
    {
        "id": "why",
        "chip": "Why",
        "chapter": "05 · Why it matters",
        "headline": "Learned aiming beats brittle math.",
        "sub": "Instead of hand-tuning stereo geometry for every lens and mounting quirk, the model learns the real mapping from data.",
        "scene": "why",
        "script": (
            "What's game-changing is that we don't hand-tune a fragile geometry pipeline. "
            "Lenses, mounting offsets, mirror quirks — the model absorbs that from real examples. "
            "You get a short path from pixels to a physical beam, running on edge hardware."
        ),
    },
    {
        "id": "apps",
        "chip": "Apps",
        "chapter": "06 · Applications",
        "headline": "One stack, many jobs.",
        "sub": "Same idea: find something in stereo, aim energy or attention with precision — pest control, animal training, medical assist, search, lab work, motion tracking.",
        "scene": "apps",
        "script": (
            "And that opens a ton of applications — anywhere you need to find something visually and put a precise point on it. "
            "Pest control, animal training cues, medical assist devices, search-and-locate, "
            "plant tissue work, tracking animal movement — same pipeline, different targets."
        ),
    },
)


class PanelId(str, Enum):
    MLP = "mlp"
    CAMERAS = "cameras"
    CAPTURE = "capture"
    GALVO = "galvo"
    TRACKING = "tracking"
    LATENCY = "latency"
    SYSTEM_HEALTH = "system_health"


@dataclass(frozen=True)
class PanelSpec:
    panel_id: PanelId
    title: str
    region: str  # "left" | "center" | "right"
    default_enabled: bool
    pinned: bool = False  # pinned rails stay visible


PANEL_SPECS: tuple[PanelSpec, ...] = (
    PanelSpec(PanelId.CAMERAS, "Camera Feeds", "left", True, pinned=True),
    PanelSpec(PanelId.GALVO, "Galvo Position", "center", True),
    PanelSpec(PanelId.MLP, "MLP / Train", "center", True),
    PanelSpec(PanelId.TRACKING, "Tracking", "center", True),
    PanelSpec(PanelId.CAPTURE, "Capture", "center", False),
    PanelSpec(PanelId.LATENCY, "Latency Breakdown", "right", True),
    PanelSpec(PanelId.SYSTEM_HEALTH, "System Health", "right", False),
)

# Only one panel can occupy the right rail at a time.
SLOT_EXCLUSIVE: dict[str, tuple[PanelId, ...]] = {
    "right": (PanelId.LATENCY, PanelId.SYSTEM_HEALTH),
}

PANEL_BY_ID = {spec.panel_id: spec for spec in PANEL_SPECS}


def _apply_theme(root: tk.Tk) -> None:
    """Configure root + ttk widgets for the Retina-Burn-Inator look."""
    root.configure(bg=UI.BG)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", font=UI.FONT, background=UI.SURFACE, foreground=UI.TEXT)
    style.configure("TFrame", background=UI.SURFACE)
    style.configure("TLabel", background=UI.SURFACE, foreground=UI.TEXT, font=UI.FONT)
    style.configure(
        "TButton",
        font=UI.FONT_SM,
        padding=(14, 8),
        background=UI.SURFACE_LIGHT,
        foreground=UI.TEXT,
        bordercolor=UI.BORDER,
        lightcolor=UI.SURFACE_LIGHT,
        darkcolor=UI.BORDER,
        focuscolor=UI.ACCENT_SOFT,
        relief="flat",
    )
    style.map(
        "TButton",
        background=[("active", UI.ACCENT_SOFT), ("disabled", UI.SURFACE_DISABLED)],
        foreground=[("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "Accent.TButton",
        font=UI.FONT_TITLE,
        padding=(16, 9),
        background=UI.ACCENT,
        foreground=UI.TEXT_WHITE,
        bordercolor=UI.ACCENT_DARK,
        lightcolor=UI.ACCENT_BRIGHT,
        darkcolor=UI.ACCENT_DARK,
    )
    style.map(
        "Accent.TButton",
        background=[("active", UI.ACCENT_BRIGHT), ("disabled", UI.BORDER)],
        foreground=[("disabled", UI.TEXT_DIM)],
    )
    # Bright green "do this next" CTA — same tokens, slightly tighter padding.
    style.configure(
        "Next.TButton",
        font=UI.FONT_BOLD,
        padding=(16, 10),
        background=UI.ACCENT_BRIGHT,
        foreground=UI.TEXT,
        bordercolor=UI.ACCENT_DARK,
        lightcolor=UI.ACCENT_SOFT,
        darkcolor=UI.ACCENT_DARK,
    )
    style.map(
        "Next.TButton",
        background=[("active", UI.ACCENT), ("disabled", UI.SURFACE_DISABLED)],
        foreground=[("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "Danger.TButton",
        font=UI.FONT_TITLE,
        padding=(18, 10),
        background=UI.DANGER,
        foreground=UI.TEXT_WHITE,
        bordercolor=UI.DANGER_STRONG,
        lightcolor=UI.DANGER,
        darkcolor=UI.DANGER_STRONG,
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#E23A52"), ("disabled", UI.BORDER)],
        foreground=[("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "Stop.TButton",
        font=UI.FONT_SM,
        padding=(14, 8),
        background=UI.BORDER,
        foreground=UI.TEXT_WHITE,
        bordercolor=UI.HEADER_BORDER,
        lightcolor=UI.BORDER,
        darkcolor=UI.HEADER_BORDER,
    )
    style.map(
        "Stop.TButton",
        background=[("active", UI.SURFACE_MUTED), ("disabled", UI.SURFACE_DISABLED)],
        foreground=[("!disabled", UI.TEXT_WHITE), ("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "Phase.TButton",
        font=UI.FONT_SM,
        padding=(10, 6),
        background=UI.SURFACE_MUTED,
        foreground=UI.TEXT_MUTED,
        bordercolor=UI.BORDER,
    )
    style.map(
        "Phase.TButton",
        background=[("active", UI.SURFACE_LIGHT), ("disabled", UI.SURFACE_DISABLED)],
        foreground=[("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "PhaseActive.TButton",
        font=UI.FONT_BOLD,
        padding=(12, 8),
        background=UI.ACCENT,
        foreground=UI.TEXT_ON_NEON,
        bordercolor=UI.ACCENT_DARK,
        lightcolor=UI.ACCENT_BRIGHT,
        darkcolor=UI.ACCENT_DARK,
    )
    style.map(
        "PhaseActive.TButton",
        background=[("active", UI.ACCENT_BRIGHT), ("disabled", UI.SURFACE_DISABLED)],
        foreground=[("!disabled", UI.TEXT_ON_NEON), ("disabled", UI.TEXT_DIM)],
    )
    style.configure(
        "TCheckbutton",
        background=UI.SURFACE,
        foreground=UI.TEXT,
        font=UI.FONT_SM,
        focuscolor=UI.ACCENT_SOFT,
    )
    style.map("TCheckbutton", background=[("active", UI.SURFACE)])
    style.configure(
        "TRadiobutton",
        background=UI.SURFACE,
        foreground=UI.TEXT,
        font=UI.FONT_SM,
        focuscolor=UI.ACCENT_SOFT,
    )
    style.map("TRadiobutton", background=[("active", UI.SURFACE)])
    style.configure(
        "Mode.TRadiobutton",
        background=UI.SURFACE_MUTED,
        foreground=UI.TEXT_ON_PURPLE,
        font=UI.FONT_SM,
    )
    style.map("Mode.TRadiobutton", background=[("active", UI.SURFACE_MUTED)])
    style.configure(
        "TScrollbar",
        background=UI.BORDER_SOFT,
        troughcolor=UI.BG,
        bordercolor=UI.BG,
        arrowcolor=UI.TEXT_MUTED,
    )


def _styled_entry(parent: tk.Widget, **kwargs: object) -> tk.Entry:
    entry = tk.Entry(
        parent,
        relief=tk.FLAT,
        bg=UI.SURFACE_LIGHT,
        fg=UI.TEXT,
        insertbackground=UI.TEXT,
        highlightthickness=2,
        highlightbackground=UI.BORDER,
        highlightcolor=UI.ACCENT,
        font=UI.FONT_SM,
        **kwargs,  # type: ignore[arg-type]
    )
    return entry


def _panel(parent: tk.Widget, title: str, *, disabled: bool = False) -> tk.Frame:
    """Purple building-panel card with neon accent strip (Retina-Burn-Inator)."""
    halo = tk.Frame(parent, bg=parent.cget("bg") if parent.cget("bg") else UI.BG, padx=3, pady=3)
    outer = tk.Frame(halo, bg=UI.BORDER if not disabled else UI.BORDER_SOFT, padx=3, pady=3)
    outer.pack(fill=tk.BOTH, expand=True)
    card = tk.Frame(outer, bg=UI.SURFACE if not disabled else UI.SURFACE_DISABLED)
    card.pack(fill=tk.BOTH, expand=True)

    header = tk.Frame(card, bg=UI.SURFACE_MUTED if not disabled else UI.SURFACE_DISABLED)
    header.pack(fill=tk.X)
    accent = tk.Frame(
        header,
        bg=UI.ACCENT_BRIGHT if not disabled else UI.BORDER,
        width=6,
    )
    accent.pack(side=tk.LEFT, fill=tk.Y)
    tk.Label(
        header,
        text=title,
        font=UI.FONT_BOLD,
        bg=header["bg"],
        fg=UI.TEXT_DIM if disabled else UI.TEXT_ON_PURPLE,
        anchor="w",
        padx=14,
        pady=10,
    ).pack(side=tk.LEFT, fill=tk.X, expand=True)

    divider = tk.Frame(card, bg=UI.ACCENT if not disabled else UI.BORDER_SOFT, height=2)
    divider.pack(fill=tk.X)

    inner = tk.Frame(
        card,
        bg=UI.SURFACE if not disabled else UI.SURFACE_DISABLED,
        padx=14,
        pady=12,
    )
    inner.pack(fill=tk.BOTH, expand=True)

    halo._content = inner  # type: ignore[attr-defined]
    halo._card = card  # type: ignore[attr-defined]
    halo._outer = outer  # type: ignore[attr-defined]
    halo._header = header  # type: ignore[attr-defined]
    halo._accent = accent  # type: ignore[attr-defined]
    return halo


def _placeholder_panel(parent: tk.Widget, title: str) -> tk.Frame:
    panel = _panel(parent, title, disabled=True)
    tk.Label(
        panel._content,
        text=PLACEHOLDER_TEXT,
        fg=UI.TEXT_DIM,
        bg=panel._content["bg"],
        font=UI.FONT,
        justify=tk.CENTER,
    ).pack(expand=True)
    return panel


def _bind_wraplength(label: tk.Label, *, pad: int = 28) -> None:
    """Keep long status text readable as the panel resizes."""

    def on_configure(event: tk.Event) -> None:
        width = max(120, int(event.width) - pad)
        if label.cget("wraplength") != width:
            label.configure(wraplength=width)

    label.bind("<Configure>", on_configure)


def _section_header(parent: tk.Widget, title: str, *, pady: tuple[int, int] = (10, 4)) -> None:
    """Section title + thin separator for panel rhythm."""
    bg = parent.cget("bg")
    block = tk.Frame(parent, bg=bg)
    block.pack(fill=tk.X, pady=pady)
    tk.Label(
        block,
        text=title,
        font=UI.FONT_SECTION,
        bg=bg,
        fg=UI.TEXT,
        anchor="w",
    ).pack(fill=tk.X)
    tk.Frame(block, bg=UI.BORDER_SOFT, height=1).pack(fill=tk.X, pady=(4, 6))


class DashboardApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Retina-Burn-Inator — Laser AI")
        self.root.geometry(WINDOW_SIZE)
        self.root.minsize(1280, 800)
        _apply_theme(root)

        self.model, self.untrained = self._load_model()
        self._training_summary = self._load_training_summary()

        self._app_phase = self._load_phase_pref()
        self._panel_enabled = self._load_panel_prefs()
        self._panel_vars: dict[PanelId, tk.BooleanVar] = {}
        self._chrome_frames: list[tk.Widget] = []
        self._brand_art_photo: ImageTk.PhotoImage | None = None
        # MLP / Tracking panel widgets — may be absent after phase rebuild.
        self.entries: dict[str, tk.Entry] = {}
        self.output_label: tk.Label | None = None
        self.status_label: tk.Label | None = None
        self.training_summary_label: tk.Label | None = None
        self.untrained_banner: tk.Label | None = None
        self._untrained_banner_host: tk.Widget | None = None

        # ── Header + neon brand sign + master laser arm ────────────────────
        self._header = tk.Frame(root, bg=UI.HEADER_BG, padx=18, pady=12)
        self._header.pack(fill=tk.X)
        self._chrome_frames.append(self._header)
        self._header_border = tk.Frame(root, bg=UI.HEADER_BORDER, height=3)
        self._header_border.pack(fill=tk.X)

        # Doofenshmirtz-style neon green sign with dark purple lettering.
        self._brand_sign_halo = tk.Frame(self._header, bg=UI.HEADER_BG, padx=2, pady=2)
        self._brand_sign_halo.pack(fill=tk.X)
        self._brand_sign = tk.Frame(self._brand_sign_halo, bg=UI.BORDER, padx=3, pady=3)
        self._brand_sign.pack(fill=tk.X)
        brand_row = tk.Frame(self._brand_sign, bg=UI.ACCENT_BRIGHT, padx=16, pady=10)
        brand_row.pack(fill=tk.X)
        self._brand_row = brand_row
        self._chrome_frames.append(brand_row)

        art_path = REPO_ROOT / "assets" / "artworks-rB6CyTzty0kyIIwp-hQkWEg-t1080x1080.jpg"
        if art_path.is_file():
            try:
                art = Image.open(art_path).convert("RGB")
                art.thumbnail((56, 56), Image.Resampling.LANCZOS)
                self._brand_art_photo = ImageTk.PhotoImage(art)
                self._brand_art_label = tk.Label(
                    brand_row,
                    image=self._brand_art_photo,
                    bg=UI.ACCENT_BRIGHT,
                    bd=0,
                )
                self._brand_art_label.pack(side=tk.LEFT, padx=(0, 12))
            except OSError:
                self._brand_art_label = None
        else:
            self._brand_art_label = None

        brand_text = tk.Frame(brand_row, bg=UI.ACCENT_BRIGHT)
        brand_text.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._brand_text = brand_text
        try:
            brand_font = UI.FONT_BRAND
        except Exception:
            brand_font = UI.FONT_BRAND_FALLBACK
        self._brand_label = tk.Label(
            brand_text,
            text="RETINA-BURN-INATOR",
            font=brand_font,
            bg=UI.ACCENT_BRIGHT,
            fg=UI.TEXT_ON_NEON,
            anchor="w",
        )
        self._brand_label.pack(anchor="w")
        self._subtitle_label = tk.Label(
            brand_text,
            text="Evil Inc. stereo laser lab  ·  Debug dashboard",
            font=UI.FONT_SM,
            bg=UI.ACCENT_BRIGHT,
            fg=UI.TEXT_WHITE,
            anchor="w",
        )
        self._subtitle_label.pack(anchor="w")
        phase_switch = tk.Frame(brand_row, bg=UI.ACCENT_BRIGHT)
        phase_switch.pack(side=tk.RIGHT)
        self._phase_switch = phase_switch
        self._phase1_btn = ttk.Button(
            phase_switch,
            text="Phase 1",
            command=lambda: self._set_app_phase(AppPhase.PHASE1),
        )
        self._phase1_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._phase2_btn = ttk.Button(
            phase_switch,
            text="Phase 2",
            command=lambda: self._set_app_phase(AppPhase.PHASE2),
        )
        self._phase2_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._howto_btn = ttk.Button(
            phase_switch,
            text="How it works",
            command=lambda: self._set_app_phase(AppPhase.HOWTO),
        )
        self._howto_btn.pack(side=tk.LEFT)
        self._howto_after_id: str | None = None
        self._howto_slide = 0
        self._howto_canvas: tk.Canvas | None = None
        self._howto_chapter: tk.StringVar | None = None
        self._howto_headline: tk.StringVar | None = None
        self._howto_sub: tk.StringVar | None = None
        self._howto_script: tk.StringVar | None = None
        self._howto_progress: tk.StringVar | None = None
        self._howto_chip_btns: list[ttk.Button] = []
        self._howto_prev_btn: ttk.Button | None = None
        self._howto_next_btn: ttk.Button | None = None
        self._update_phase_toggle_styles()

        # Master arm card — only this turns red when armed (Doof self-destruct).
        self._laser_banner = tk.Frame(self._header, bg=UI.WARN_BANNER_OFF, padx=16, pady=12)
        self._laser_banner.pack(fill=tk.X, pady=(12, 0))
        banner_inner = tk.Frame(self._laser_banner, bg=UI.WARN_BANNER_OFF)
        banner_inner.pack(fill=tk.X)
        self._laser_banner_inner = banner_inner

        self._laser_enabled = tk.BooleanVar(value=False)
        # Thread-safe mirror of the master arm — aim threads must not read BooleanVar.
        self._laser_armed = False
        self._laser_headline = tk.StringVar(value="LASER OFF")
        text_col = tk.Frame(banner_inner, bg=UI.WARN_BANNER_OFF)
        text_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._laser_text_col = text_col
        self._laser_headline_label = tk.Label(
            text_col,
            textvariable=self._laser_headline,
            font=UI.FONT_LASER,
            bg=UI.WARN_BANNER_OFF,
            fg=UI.TEXT_WHITE,
            anchor="w",
        )
        self._laser_headline_label.pack(anchor="w")

        self._laser_status = tk.StringVar(value="Master arm OFF")
        # Fixed 2-line slot so longer status wraps instead of growing the card.
        self._laser_status_label = tk.Label(
            text_col,
            textvariable=self._laser_status,
            font=UI.FONT_LASER_SUB,
            bg=UI.WARN_BANNER_OFF,
            fg=UI.TEXT_WHITE,
            anchor="nw",
            justify=tk.LEFT,
            height=2,
            wraplength=720,
        )
        self._laser_status_label.pack(anchor="w", fill=tk.X, pady=(4, 0))

        def _laser_status_wrap(event: tk.Event) -> None:
            # Use available text-column width; keep height capped at 2 lines.
            width = max(200, int(event.width) - 8)
            if self._laser_status_label.cget("wraplength") != width:
                self._laser_status_label.configure(wraplength=width)

        text_col.bind("<Configure>", _laser_status_wrap)

        # Big red Doofenshmirtz-style self-destruct circle.
        self._laser_btn_size = 88
        self._laser_arm_canvas = tk.Canvas(
            banner_inner,
            width=self._laser_btn_size,
            height=self._laser_btn_size,
            bg=UI.WARN_BANNER_OFF,
            highlightthickness=0,
            cursor="hand2",
        )
        self._laser_arm_canvas.pack(side=tk.RIGHT, padx=(12, 0))
        self._laser_arm_canvas.bind("<Button-1>", lambda _e: self._toggle_laser_from_banner())
        self._laser_btn_items: dict[str, int] = {}
        self._draw_self_destruct_button(armed=False)
        self._laser_arm_btn = None  # legacy ttk button removed; canvas is the control

        # ── Three-column shell: latency | controls | cameras ───────────────
        main = tk.Frame(root, bg=UI.BG, padx=12, pady=12)
        main.pack(fill=tk.BOTH, expand=True)
        self._main = main
        self._chrome_frames.append(main)
        main.columnconfigure(0, weight=0, minsize=LEFT_RAIL_MIN)
        main.columnconfigure(1, weight=1, minsize=CENTER_MIN)
        main.columnconfigure(2, weight=0, minsize=RIGHT_RAIL_MIN)
        main.rowconfigure(0, weight=1)

        self._left_rail = tk.Frame(main, bg=UI.BG)
        self._left_rail.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._left_canvas: tk.Canvas | None = None
        self._left_scroll_inner: tk.Frame | None = None
        self._center_col = tk.Frame(main, bg=UI.BG)
        self._center_col.grid(row=0, column=1, sticky="nsew", padx=4)
        self._center_canvas: tk.Canvas | None = None
        self._center_scroll_inner: tk.Frame | None = None
        self._right_rail = tk.Frame(main, bg=UI.BG)
        self._right_rail.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        self._chrome_frames.extend([self._left_rail, self._center_col, self._right_rail])

        self._region_frames = {
            "left": self._left_rail,
            "center": self._center_col,
            "right": self._right_rail,
        }

        self._camera_photos: list[ImageTk.PhotoImage | None] = [None, None]

        self._detection_mode = tk.StringVar(value=DetectionMode.YOLO.value)
        self._yolo: YoloDetector | None = None
        self._yolo_error: str | None = None
        self._detection_status = tk.StringVar(value="")
        self._detection_status_label: tk.Label | None = None
        self._detection_mode_hint: tk.Label | None = None
        self._engine_warning_label: tk.Label | None = None
        self._camera_visible: list[tk.BooleanVar] = [tk.BooleanVar(value=True), tk.BooleanVar(value=True)]
        self._latest_frames: list[np.ndarray | None] = [None, None]
        self._latest_frame_times: list[float | None] = [None, None]
        self._manual_marks: list[ManualMark | None] = [None, None]
        # Latest stereo matches from the detect worker — live aim consumes this (no 2nd infer).
        self._stereo_track_lock = threading.Lock()
        self._stereo_track_matches: list[tuple[Detection, Detection, int, int]] = []
        self._stereo_track_seq = 0
        # YOLO/stereo run off the Tk thread; UI paints the latest annotated result.
        self._frames_lock = threading.Lock()
        self._frame_seq = 0
        self._detect_mode_snap = DetectionMode.YOLO.value
        self._camera_visible_snap = [True, True]
        self._detect_stop = threading.Event()
        self._detect_wake = threading.Event()
        self._detect_thread: threading.Thread | None = None
        # Red-laser aim pauses YOLO/stereo so TensorRT doesn't stall the aim loop.
        self._detect_worker_idle = False
        self._detect_result_lock = threading.Lock()
        self._detect_annotated: list[np.ndarray | None] = [None, None]
        self._detect_yolo_ms: float | None = None
        self._detect_status_text = ""
        self._detect_status_fg = UI.SUCCESS
        self._detect_applied_seq = -1
        self._detect_result_seq = 0
        self._yolo_seq_fallback_noted = False
        # Pixel centers last fed into the MLP by Aim YOLO center (cam0=x1,y1 / cam1=x2,y2).
        self._aim_mlp_pixels: list[tuple[int, int] | None] = [None, None]
        self._aim_mlp_norm: tuple[float, float, float, float] | None = None
        self._capture_status = tk.StringVar(value="Click a feed to mark the laser, then Capture.")
        self._camera_feeds: list[tk.Label | None] = [None, None]
        self._camera_statuses: list[tk.Label | None] = [None, None]
        self._camera_latency_labels: list[tk.Label | None] = [None, None]
        self._camera_latency_ema: list[float | None] = [None, None]
        self._stage_latency_ema: dict[str, float | None] = {key: None for key, _, _ in LATENCY_STAGES}
        self._stage_latency_labels: dict[str, tk.Label | None] = {key: None for key, _, _ in LATENCY_STAGES}
        self._cameras: list[CSICamera] = [CSICamera(0), CSICamera(1)]
        self._frame_update_generation = 0
        self._galvo, galvo_status = try_open_galvo()
        self._galvo_live = "Helios DAC connected" in galvo_status
        self._galvo_gx_display = tk.StringVar(value="+0.0000")
        self._galvo_gy_display = tk.StringVar(value="+0.0000")
        self._fov_bounds: FovBounds | None = FovBounds.load()
        self._fov_status = tk.StringVar(
            value=(
                f"FOV: {self._fov_bounds.format()}"
                if self._fov_bounds is not None
                else "FOV: not set — run FOV detect at this range."
            )
        )
        self._sweep_status = tk.StringVar(value=galvo_status)
        self._fov_thread: threading.Thread | None = None
        self._fov_stop = threading.Event()
        self._fov_start_btn: ttk.Button | None = None
        self._fov_stop_btn: ttk.Button | None = None
        self._train_thread: threading.Thread | None = None
        self._train_stop = threading.Event()
        self._train_start_btn: ttk.Button | None = None
        self._train_stop_btn: ttk.Button | None = None
        self._train_status = tk.StringVar(value="")
        mode_pref, cm_pref = self._load_range_prefs()
        self._range_mode = tk.StringVar(value=mode_pref)
        self._range_cm = tk.StringVar(
            value=str(cm_pref if cm_pref in MULTI_RANGE_CM else MULTI_RANGE_CM[0])
        )
        self._custom_range_cm = tk.StringVar(
            value=str(
                cm_pref
                if mode_pref == RANGE_MODE_CUSTOM
                else CUSTOM_RANGE_CM_DEFAULT
            )
        )
        self._multi_range_status = tk.StringVar(value="")
        self._merge_range_btn: ttk.Button | None = None
        self._multi_range_status_label: tk.Label | None = None
        self._custom_range_entry: tk.Entry | None = None
        self._set_range_radios: list[ttk.Radiobutton] = []
        self._set_range_frame: tk.Frame | None = None
        self._custom_range_frame: tk.Frame | None = None
        self._track_status = tk.StringVar(value="")
        self._verify_thread: threading.Thread | None = None
        self._verify_stop = threading.Event()
        self._verify_start_btn: ttk.Button | None = None
        self._verify_stop_btn: ttk.Button | None = None
        self._verify_done_session = False
        self._phase1_next_label: tk.Label | None = None
        self._phase1_steps_label: tk.Label | None = None
        self._phase2_next_label: tk.Label | None = None
        self._phase2_steps_label: tk.Label | None = None
        self._train_status_label: tk.Label | None = None
        self._track_status_label: tk.Label | None = None
        self._sweep_status_label: tk.Label | None = None
        self._galvo_gx_entry: tk.Entry | None = None
        self._galvo_gy_entry: tk.Entry | None = None
        self._circle_start_btn: ttk.Button | None = None
        self._circle_stop_btn: ttk.Button | None = None
        self._range_start_btn: ttk.Button | None = None
        self._circle_thread: threading.Thread | None = None
        self._circle_stop = threading.Event()
        self._aim_thread: threading.Thread | None = None
        self._aim_stop = threading.Event()
        self._aim_center_btn: ttk.Button | None = None
        self._aim_box_btn: ttk.Button | None = None
        self._aim_red_btn: ttk.Button | None = None
        self._aim_stop_btn: ttk.Button | None = None
        self._set_tracking_model_line = None  # set by Tracking panel build
        self._fov_t0: float | None = None
        self._train_t0: float | None = None
        self._train_eta_s: float = estimate_train_at_range_seconds()
        self._laser_check: ttk.Checkbutton | None = None
        if self._galvo_live:
            self._laser_status.set(
                "Helios ILDA ready — ACTIVATE to arm. Put board in ILDA/PC mode (not Test)."
            )
            try:
                getattr(self._galvo, "set_laser_mapping")(
                    channel="green",
                    invert=False,
                )
            except Exception:
                pass
            self._set_self_destruct_enabled(True)
        else:
            self._laser_status.set("Master arm OFF — Helios not connected.")
            self._set_self_destruct_enabled(False)

        self._build_panels_menu()
        self._rebuild_layout()
        self._apply_laser_chrome(False)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    @staticmethod
    def _format_eta(seconds: float | None) -> str:
        if seconds is None or seconds < 0 or seconds != seconds:  # NaN
            return "—"
        seconds = max(0.0, float(seconds))
        if seconds < 60:
            return f"~{seconds:.0f}s"
        mins = int(seconds // 60)
        secs = int(round(seconds - mins * 60))
        return f"~{mins}m{secs:02d}s"

    def _load_model(self) -> tuple[MappingMLP, bool]:
        if MODEL_PATH.is_file():
            return MappingMLP.load(str(MODEL_PATH)), False
        return MappingMLP(), True

    def _load_training_summary(self) -> dict | None:
        if not TRAINING_SUMMARY_PATH.is_file():
            return None
        try:
            raw = json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return raw if isinstance(raw, dict) else None

    def _reload_model(self) -> None:
        self.model, self.untrained = self._load_model()
        self._training_summary = self._load_training_summary()
        self._refresh_training_summary_label()
        banner = getattr(self, "untrained_banner", None)
        if banner is not None:
            if self.untrained:
                try:
                    banner.config(
                        text="No trained model — showing untrained output",
                        fg=UI.WARNING,
                    )
                    host = getattr(self, "_untrained_banner_host", banner)
                    if host is not None:
                        host.pack(fill=tk.X, pady=(0, 8))
                except tk.TclError:
                    pass
            else:
                host = getattr(self, "_untrained_banner_host", banner)
                if host is not None:
                    try:
                        host.pack_forget()
                    except tk.TclError:
                        pass
        self._refresh_tracking_model_status()
        self._refresh_phase2_next_step()

    def _both_cameras_open(self) -> bool:
        return bool(self._cameras) and all(camera.is_open for camera in self._cameras)

    def _phase2_next_step(self) -> str:
        """Return the next Phase 2 action id: model | cameras | stereo | track | running."""
        if self._aim_thread is not None and self._aim_thread.is_alive():
            return "running"
        if self.untrained or not self._training_summary:
            return "model"
        if not self._both_cameras_open():
            return "cameras"
        if self._detection_mode.get() != DetectionMode.STEREO.value:
            return "stereo"
        return "track"

    def _phase2_step_copy(self) -> tuple[str, str]:
        """(headline, checklist) for the Phase 2 recipe card."""
        nxt = self._phase2_next_step()
        model_ok = not self.untrained and bool(self._training_summary)
        cams_ok = self._both_cameras_open()
        stereo_ok = self._detection_mode.get() == DetectionMode.STEREO.value
        track_ok = nxt == "running"
        checks = [
            ("1. Trained MLP", model_ok),
            ("2. Both cameras open", cams_ok),
            ("3. Stereo mode", stereo_ok),
            ("4. Live track", track_ok),
        ]
        lines = [("✓ " if done else "○ ") + label for label, done in checks]
        headlines = {
            "model": (
                "Train the MLP in Phase 1 first (use the phase toggle in the header)"
            ),
            "cameras": "NEXT → Open both cameras",
            "stereo": "NEXT → Switch detection to Stereo",
            "track": "NEXT → Start Live track center (green button)",
            "running": "Tracking live — Stop ends the run",
        }
        return headlines[nxt], "\n".join(lines)

    def _refresh_phase2_next_step(self) -> None:
        """Highlight the next Phase 2 CTA in green; keep recipe card in sync."""
        if self._app_phase != AppPhase.PHASE2:
            return
        if self._phase2_next_label is None and self._phase2_steps_label is None:
            return
        nxt = self._phase2_next_step()
        headline, checklist = self._phase2_step_copy()
        if self._phase2_next_label is not None:
            try:
                self._phase2_next_label.config(text=headline)
            except tk.TclError:
                pass
        if self._phase2_steps_label is not None:
            try:
                self._phase2_steps_label.config(text=checklist)
            except tk.TclError:
                pass

        def style_for(step_id: str) -> str:
            return "Next.TButton" if nxt == step_id else "TButton"

        if self._aim_center_btn is not None:
            try:
                state = str(self._aim_center_btn.cget("state"))
                self._aim_center_btn.configure(style=style_for("track"))
                if state == "disabled":
                    self._aim_center_btn.state(["disabled"])
            except tk.TclError:
                pass
        if self._aim_stop_btn is not None:
            try:
                state = str(self._aim_stop_btn.cget("state"))
                stop_style = "Next.TButton" if nxt == "running" else "Danger.TButton"
                self._aim_stop_btn.configure(style=stop_style)
                if state == "disabled":
                    self._aim_stop_btn.state(["disabled"])
            except tk.TclError:
                pass

    def _runtime_status_fg(self, msg: str) -> str:
        text = msg.strip()
        if not text:
            return UI.TEXT_MUTED
        lower = text.lower()
        if any(w in lower for w in ("fail", "error", "unavailable", "not ready")):
            return UI.DANGER
        if any(w in lower for w in ("wait", "loading", "stopping")):
            return UI.WARNING
        return UI.SUCCESS

    def _apply_runtime_status_style(self, msg: str) -> None:
        fg = self._runtime_status_fg(msg)
        for label in (self._train_status_label, self._track_status_label):
            if label is None:
                continue
            try:
                label.config(fg=fg)
            except tk.TclError:
                pass

    def _format_training_summary(self) -> str:
        summary = self._training_summary
        if not summary:
            return "No training summary — run phase1/train.py"
        source = summary.get("source", "unknown")
        val_loss = summary.get("final_val_loss")
        val_mae = summary.get("val_mae_total")
        finished = summary.get("finished_at", "")[:19].replace("T", " ")
        parts = [f"Last train: {source}"]
        if finished:
            parts[0] += f" @ {finished}"
        if isinstance(val_loss, (int, float)):
            parts.append(f"val_loss={val_loss:.6f}")
        if isinstance(val_mae, (int, float)):
            parts.append(f"spatial_mae={val_mae:.6f}" if summary.get("val_mode_used") == "spatial" else f"val_mae={val_mae:.6f}")
        arch = summary.get("architecture") or {}
        if isinstance(arch, dict) and arch.get("param_count"):
            parts.append(f"MLP {arch.get('num_hidden', '?')}×{arch.get('hidden_size', '?')} ({arch['param_count']}p)")
        return " | ".join(parts)

    def _refresh_training_summary_label(self) -> None:
        label = getattr(self, "training_summary_label", None)
        if label is None:
            return
        try:
            label.config(text=self._format_training_summary())
        except tk.TclError:
            pass

    def _refresh_tracking_model_status(self) -> None:
        """Update Tracking panel model line when model/summary reloads."""
        setter = getattr(self, "_set_tracking_model_line", None)
        if callable(setter):
            setter()
        self._refresh_engine_warning_label()

    def _refresh_engine_warning_label(self) -> None:
        """Show persistent TensorRT engine provenance warning on the Tracking panel."""
        label = getattr(self, "_engine_warning_label", None)
        if label is None:
            return
        warning = self._yolo.engine_warning if self._yolo is not None else None
        try:
            if warning:
                label.config(text=warning)
            else:
                label.config(text="")
        except tk.TclError:
            pass

    def _refresh_detection_mode_hint(self) -> None:
        label = getattr(self, "_detection_mode_hint", None)
        if label is None:
            return
        hints = {
            DetectionMode.LASER.value: "Find the laser dot in each camera feed.",
            DetectionMode.YOLO.value: "Detect people per camera (no stereo matching).",
            DetectionMode.STEREO.value: (
                "Match people across both cameras — required for live aim."
            ),
        }
        try:
            label.config(text=hints.get(self._detection_mode.get(), ""))
        except tk.TclError:
            pass

    def _load_phase_pref(self) -> AppPhase:
        if PREFS_PATH.is_file():
            try:
                raw = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
                phase = raw.get("phase", AppPhase.PHASE1.value)
                if isinstance(phase, str):
                    try:
                        return AppPhase(phase)
                    except ValueError:
                        pass
            except (OSError, json.JSONDecodeError):
                pass
        return AppPhase.PHASE1

    def _load_range_prefs(self) -> tuple[str, int]:
        """Return (range_mode, range_cm) from prefs."""
        mode = RANGE_MODE_SET
        cm = MULTI_RANGE_CM[0]
        if PREFS_PATH.is_file():
            try:
                raw = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
                mode_raw = str(raw.get("range_mode", RANGE_MODE_SET)).strip().lower()
                if mode_raw in (RANGE_MODE_CUSTOM, RANGE_MODE_SET):
                    mode = mode_raw
                cm_raw = int(raw.get("range_cm", MULTI_RANGE_CM[0]))
                if CUSTOM_RANGE_CM_MIN <= cm_raw <= CUSTOM_RANGE_CM_MAX:
                    cm = cm_raw
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        if mode == RANGE_MODE_SET and cm not in MULTI_RANGE_CM:
            cm = MULTI_RANGE_CM[0]
        return mode, cm

    def _save_phase_pref(self) -> None:
        self._save_prefs()

    def _default_panel_prefs(self) -> dict[str, bool]:
        return {spec.panel_id.value: spec.default_enabled for spec in PANEL_SPECS}

    def _load_panel_prefs(self) -> dict[PanelId, bool]:
        defaults = self._default_panel_prefs()
        if PREFS_PATH.is_file():
            try:
                raw = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
                panels = raw.get("panels", {})
                if isinstance(panels, dict):
                    # Migrate old camera_1 / camera_2 prefs into combined cameras rail.
                    if "cameras" not in panels and (
                        "camera_1" in panels or "camera_2" in panels
                    ):
                        panels["cameras"] = bool(
                            panels.get("camera_1", True) or panels.get("camera_2", True)
                        )
                    for key, value in panels.items():
                        if key in defaults and isinstance(value, bool):
                            defaults[key] = value
            except (OSError, json.JSONDecodeError):
                pass

        # Pinned rails always stay on.
        for spec in PANEL_SPECS:
            if spec.pinned:
                defaults[spec.panel_id.value] = True

        enabled = {PanelId(key): value for key, value in defaults.items()}
        self._resolve_slot_conflicts(enabled)
        return enabled

    def _save_prefs(self) -> None:
        mode = getattr(self, "_range_mode", None)
        mode_val = (
            mode.get()
            if mode is not None
            else RANGE_MODE_SET
        )
        if mode_val not in (RANGE_MODE_CUSTOM, RANGE_MODE_SET):
            mode_val = RANGE_MODE_SET
        cm_val = self._selected_range_cm()
        payload = {
            "phase": getattr(self, "_app_phase", AppPhase.PHASE1).value,
            "range_mode": mode_val,
            "range_cm": cm_val,
            "panels": {
                panel_id.value: enabled for panel_id, enabled in self._panel_enabled.items()
            },
        }
        try:
            PREFS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    def _save_panel_prefs(self) -> None:
        self._save_prefs()

    def _resolve_slot_conflicts(self, enabled: dict[PanelId, bool]) -> None:
        for _region, panel_ids in SLOT_EXCLUSIVE.items():
            active = [panel_id for panel_id in panel_ids if enabled.get(panel_id, False)]
            if len(active) <= 1:
                continue
            keep = active[0]
            for panel_id in panel_ids:
                enabled[panel_id] = panel_id == keep

    def _active_panel_for_region(self, region: str) -> PanelId | None:
        if region in SLOT_EXCLUSIVE:
            for panel_id in SLOT_EXCLUSIVE[region]:
                if self._panel_enabled.get(panel_id, False):
                    return panel_id
            return None
        return None

    def _center_panels(self) -> list[PanelId]:
        """Center stack filtered by prefs and active app phase."""
        panels: list[PanelId] = []
        for spec in PANEL_SPECS:
            if spec.region != "center":
                continue
            if not self._panel_enabled.get(spec.panel_id, False):
                continue
            if self._app_phase == AppPhase.PHASE1 and spec.panel_id == PanelId.TRACKING:
                continue
            if self._app_phase == AppPhase.PHASE2 and spec.panel_id == PanelId.MLP:
                continue
            panels.append(spec.panel_id)
        return panels

    def _update_phase_toggle_styles(self) -> None:
        if not hasattr(self, "_phase1_btn"):
            return
        self._phase1_btn.configure(
            style="PhaseActive.TButton"
            if self._app_phase == AppPhase.PHASE1
            else "Phase.TButton"
        )
        self._phase2_btn.configure(
            style="PhaseActive.TButton"
            if self._app_phase == AppPhase.PHASE2
            else "Phase.TButton"
        )
        if hasattr(self, "_howto_btn"):
            self._howto_btn.configure(
                style="PhaseActive.TButton"
                if self._app_phase == AppPhase.HOWTO
                else "Phase.TButton"
            )

    def _set_app_phase(self, phase: AppPhase) -> None:
        if phase == self._app_phase:
            return
        if self._motion_busy():
            self._set_runtime_status("Stop FOV / train / verify / aim before switching phase.")
            return
        self._app_phase = phase
        self._update_phase_toggle_styles()
        self._save_phase_pref()
        self._rebuild_layout()
        self.root.after_idle(self._refresh_phase1_next_step)
        self.root.after_idle(self._refresh_phase2_next_step)

    def _set_panel_enabled(self, panel_id: PanelId, enabled: bool) -> None:
        spec = PANEL_BY_ID[panel_id]
        if spec.pinned and not enabled:
            # Cameras rail stays open.
            if panel_id in self._panel_vars:
                self._panel_vars[panel_id].set(True)
            return
        self._panel_enabled[panel_id] = enabled
        if enabled and spec.region in SLOT_EXCLUSIVE:
            for other_id in SLOT_EXCLUSIVE[spec.region]:
                if other_id != panel_id:
                    self._panel_enabled[other_id] = False
                    if other_id in self._panel_vars:
                        self._panel_vars[other_id].set(False)
        self._resolve_slot_conflicts(self._panel_enabled)
        self._sync_panel_vars()
        self._save_panel_prefs()
        self._rebuild_layout()

    def _sync_panel_vars(self) -> None:
        for panel_id, var in self._panel_vars.items():
            var.set(self._panel_enabled.get(panel_id, False))

    def _build_panels_menu(self) -> None:
        menubar = tk.Menu(self.root)
        panels_menu = tk.Menu(menubar, tearoff=0)

        for spec in PANEL_SPECS:
            var = tk.BooleanVar(value=self._panel_enabled.get(spec.panel_id, spec.default_enabled))
            self._panel_vars[spec.panel_id] = var
            label = f"{spec.title} (pinned)" if spec.pinned else spec.title
            panels_menu.add_checkbutton(
                label=label,
                variable=var,
                command=lambda pid=spec.panel_id: self._set_panel_enabled(pid, self._panel_vars[pid].get()),
            )

        menubar.add_cascade(label="Panels", menu=panels_menu)
        self.root.config(menu=menubar)

    def _clear_region(self, region: str) -> None:
        frame = self._region_frames[region]
        if region == "left":
            self._left_canvas = None
            self._left_scroll_inner = None
        if region == "center":
            self._center_canvas = None
            self._center_scroll_inner = None
        # Rebind a single shared wheel handler after rebuild (see _install_rail_wheel).
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            try:
                self.root.unbind_all(seq)
            except tk.TclError:
                pass
        for child in frame.winfo_children():
            child.destroy()

    def _make_rail_scroll(
        self,
        outer: tk.Frame,
        *,
        canvas_attr: str,
        inner_attr: str,
    ) -> tk.Frame:
        """Vertical scroll shell for a side/center rail."""
        bg = outer.cget("bg")
        canvas = tk.Canvas(outer, bg=bg, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=bg)

        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _sync_scroll_region(_event: tk.Event | None = None) -> None:
            canvas.update_idletasks()
            bbox = canvas.bbox("all")
            if bbox is not None:
                canvas.configure(scrollregion=bbox)

        def _fit_inner_width(event: tk.Event) -> None:
            canvas.itemconfigure(window_id, width=max(1, int(event.width)))

        inner.bind("<Configure>", _sync_scroll_region)
        canvas.bind("<Configure>", _fit_inner_width)

        setattr(self, canvas_attr, canvas)
        setattr(self, inner_attr, inner)
        outer.after_idle(_sync_scroll_region)
        return inner

    def _install_rail_wheel(self) -> None:
        """Mousewheel scrolls whichever rail the pointer is over (left or center)."""

        def _wheel(event: tk.Event) -> str | None:
            try:
                under = self.root.winfo_containing(event.x_root, event.y_root)
            except tk.TclError:
                under = None
            cur: tk.Misc | None = under
            target: tk.Canvas | None = None
            while cur is not None:
                if cur in (
                    self._left_rail,
                    getattr(self, "_left_canvas", None),
                    getattr(self, "_left_scroll_inner", None),
                ):
                    target = self._left_canvas
                    break
                if cur in (
                    self._center_col,
                    getattr(self, "_center_canvas", None),
                    getattr(self, "_center_scroll_inner", None),
                ):
                    target = self._center_canvas
                    break
                cur = getattr(cur, "master", None)
            if target is None:
                return None
            if getattr(event, "delta", 0):
                steps = int(-1 * (event.delta / 120)) or (-1 if event.delta > 0 else 1)
                target.yview_scroll(steps, "units")
            elif getattr(event, "num", None) == 4:
                target.yview_scroll(-3, "units")
            elif getattr(event, "num", None) == 5:
                target.yview_scroll(3, "units")
            else:
                return None
            return "break"

        self.root.bind_all("<MouseWheel>", _wheel)
        self.root.bind_all("<Button-4>", _wheel)
        self.root.bind_all("<Button-5>", _wheel)

    def _rebuild_layout(self) -> None:
        self._stop_howto_anim()
        self._frame_update_generation += 1
        self._stop_detect_worker()

        for camera in self._cameras:
            camera.release()
        self._cameras = []
        self._camera_feeds = [None, None]
        self._camera_statuses = [None, None]
        self._camera_latency_labels = [None, None]
        self._camera_latency_ema = [None, None]
        self._stage_latency_labels = {key: None for key, _, _ in LATENCY_STAGES}
        self._detection_status_label = None
        self._detection_mode_hint = None
        self._reset_center_widget_refs()

        for region in ("left", "center", "right"):
            self._clear_region(region)

        if self._app_phase == AppPhase.HOWTO:
            self._show_howto_layout()
            self._build_howto_screen(self._center_col)
            self._apply_laser_chrome(self._laser_is_armed())
            return

        self._cameras = [CSICamera(0), CSICamera(1)]
        self._restore_ops_layout()

        # Left rail — scrollable camera feeds (both fully reachable)
        left_inner = self._make_rail_scroll(
            self._left_rail,
            canvas_attr="_left_canvas",
            inner_attr="_left_scroll_inner",
        )
        self._build_cameras_panel(left_inner)

        # Center column — scrollable Galvo / MLP|Tracking / Capture stack
        center_ids = self._center_panels()
        if not center_ids:
            self._build_disabled_region(self._center_col, "center")
        else:
            scroll_inner = self._make_rail_scroll(
                self._center_col,
                canvas_attr="_center_canvas",
                inner_attr="_center_scroll_inner",
            )
            for panel_id in center_ids:
                host = tk.Frame(scroll_inner, bg=scroll_inner.cget("bg"))
                host.pack(fill=tk.X, expand=False, pady=(0, 8), padx=(0, 2))
                if panel_id == PanelId.GALVO:
                    self._build_galvo_panel(host)
                elif panel_id == PanelId.MLP:
                    self._build_mlp_panel(host)
                elif panel_id == PanelId.TRACKING:
                    self._build_tracking_panel(host)
                elif panel_id == PanelId.CAPTURE:
                    self._build_capture_panel(host)

        # Right rail — latency (or system health)
        right_active = self._active_panel_for_region("right")
        if right_active == PanelId.LATENCY:
            self._build_latency_panel(self._right_rail)
        elif right_active == PanelId.SYSTEM_HEALTH:
            _placeholder_panel(self._right_rail, "System Health").pack(fill=tk.BOTH, expand=True)
        else:
            self._build_disabled_region(self._right_rail, "right")

        self._install_rail_wheel()
        self._init_cameras()
        self._apply_laser_chrome(self._laser_is_armed())

    def _show_howto_layout(self) -> None:
        """Full-width How it works screen — hide camera / latency rails."""
        self._left_rail.grid_remove()
        self._right_rail.grid_remove()
        self._main.columnconfigure(0, weight=0, minsize=0)
        self._main.columnconfigure(1, weight=1, minsize=CENTER_MIN)
        self._main.columnconfigure(2, weight=0, minsize=0)
        self._center_col.grid(row=0, column=0, columnspan=3, sticky="nsew", padx=4)

    def _restore_ops_layout(self) -> None:
        """Restore Phase 1 / Phase 2 three-column shell after How it works."""
        self._main.columnconfigure(0, weight=0, minsize=LEFT_RAIL_MIN)
        self._main.columnconfigure(1, weight=1, minsize=CENTER_MIN)
        self._main.columnconfigure(2, weight=0, minsize=RIGHT_RAIL_MIN)
        self._left_rail.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._center_col.grid(row=0, column=1, sticky="nsew", padx=4)
        self._right_rail.grid(row=0, column=2, sticky="nsew", padx=(8, 0))

    def _stop_howto_anim(self) -> None:
        """Cancel any leftover howto timers / keybinds before leaving the screen."""
        if self._howto_after_id is not None:
            try:
                self.root.after_cancel(self._howto_after_id)
            except (tk.TclError, ValueError):
                pass
            self._howto_after_id = None
        for seq in ("<Left>", "<Right>", "<Prior>", "<Next>"):
            try:
                self.root.unbind(seq)
            except tk.TclError:
                pass

    def _build_howto_screen(self, parent: tk.Widget) -> None:
        """Manual Phase-2 slide deck for recording a walkthrough."""
        panel = _panel(parent, "How it works")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        self._howto_chapter = tk.StringVar(value="")
        self._howto_headline = tk.StringVar(value="")
        self._howto_sub = tk.StringVar(value="")
        self._howto_script = tk.StringVar(value="")
        self._howto_progress = tk.StringVar(value="")

        caption = tk.Frame(content, bg=UI.ACCENT_SOFT, padx=12, pady=10)
        caption.pack(fill=tk.X, pady=(0, 8))
        top = tk.Frame(caption, bg=UI.ACCENT_SOFT)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            textvariable=self._howto_chapter,
            font=UI.FONT_SECTION,
            bg=UI.ACCENT_SOFT,
            fg=UI.ACCENT_DARK,
            anchor="w",
        ).pack(side=tk.LEFT)
        tk.Label(
            top,
            textvariable=self._howto_progress,
            font=UI.FONT_XS,
            bg=UI.ACCENT_SOFT,
            fg=UI.TEXT_MUTED,
            anchor="e",
        ).pack(side=tk.RIGHT)
        tk.Label(
            caption,
            textvariable=self._howto_headline,
            font=("DejaVu Sans", 18, "bold"),
            bg=UI.ACCENT_SOFT,
            fg=UI.TEXT,
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 0))
        tk.Label(
            caption,
            textvariable=self._howto_sub,
            font=UI.FONT_SM,
            bg=UI.ACCENT_SOFT,
            fg=UI.TEXT_MUTED,
            anchor="w",
            wraplength=980,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 0))

        stage = tk.Frame(content, bg=UI.FEED_BG, highlightbackground=UI.BORDER, highlightthickness=1)
        stage.pack(fill=tk.BOTH, expand=True)
        self._howto_canvas = tk.Canvas(stage, bg=UI.FEED_BG, highlightthickness=0, bd=0)
        self._howto_canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self._howto_canvas.bind("<Configure>", lambda _e: self._howto_redraw())
        self._howto_canvas.bind("<Button-1>", lambda _e: self._howto_next())

        notes = tk.Frame(content, bg=UI.SURFACE_MUTED, padx=12, pady=8)
        notes.pack(fill=tk.X, pady=(8, 0))
        tk.Label(
            notes,
            text="SCRIPT (say this)",
            font=UI.FONT_SECTION,
            bg=UI.SURFACE_MUTED,
            fg=UI.ACCENT_SOFT,
            anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            notes,
            textvariable=self._howto_script,
            font=UI.FONT_SM,
            bg=UI.SURFACE_MUTED,
            fg=UI.TEXT_LIGHT,
            anchor="w",
            wraplength=980,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 0))

        controls = tk.Frame(content, bg=content["bg"])
        controls.pack(fill=tk.X, pady=(8, 0))
        self._howto_prev_btn = ttk.Button(controls, text="← Prev", command=self._howto_prev)
        self._howto_prev_btn.pack(side=tk.LEFT)
        self._howto_next_btn = ttk.Button(
            controls, text="Next →", style="Next.TButton", command=self._howto_next
        )
        self._howto_next_btn.pack(side=tk.RIGHT)

        chips = tk.Frame(content, bg=content["bg"])
        chips.pack(fill=tk.X, pady=(8, 0))
        self._howto_chip_btns = []
        for i, slide in enumerate(HOWTO_SLIDES):
            btn = ttk.Button(
                chips,
                text=str(slide["chip"]),
                style="Phase.TButton",
                command=lambda idx=i: self._howto_goto(idx),
            )
            btn.pack(side=tk.LEFT, padx=(0, 4), pady=2)
            self._howto_chip_btns.append(btn)

        tk.Label(
            content,
            text="Click the diagram or press → / ←  ·  Cameras → MLP → galvo → laser",
            font=UI.FONT_XS,
            bg=content["bg"],
            fg=UI.TEXT_DIM,
            anchor="w",
        ).pack(fill=tk.X, pady=(8, 0))

        self.root.bind("<Left>", lambda _e: self._howto_prev())
        self.root.bind("<Right>", lambda _e: self._howto_next())
        self.root.bind("<Prior>", lambda _e: self._howto_prev())
        self.root.bind("<Next>", lambda _e: self._howto_next())

        self._howto_slide = 0
        self._howto_show_slide(0)

    def _howto_goto(self, idx: int) -> None:
        if self._app_phase != AppPhase.HOWTO:
            return
        self._howto_show_slide(idx)

    def _howto_prev(self) -> None:
        if self._app_phase != AppPhase.HOWTO:
            return
        self._howto_show_slide(max(0, self._howto_slide - 1))

    def _howto_next(self) -> None:
        if self._app_phase != AppPhase.HOWTO:
            return
        self._howto_show_slide(min(len(HOWTO_SLIDES) - 1, self._howto_slide + 1))

    def _howto_show_slide(self, idx: int) -> None:
        idx = max(0, min(len(HOWTO_SLIDES) - 1, idx))
        self._howto_slide = idx
        slide = HOWTO_SLIDES[idx]
        if self._howto_chapter is not None:
            self._howto_chapter.set(str(slide["chapter"]))
        if self._howto_headline is not None:
            self._howto_headline.set(str(slide["headline"]))
        if self._howto_sub is not None:
            self._howto_sub.set(str(slide["sub"]))
        if self._howto_script is not None:
            self._howto_script.set(str(slide["script"]))
        if self._howto_progress is not None:
            self._howto_progress.set(f"Slide {idx + 1} / {len(HOWTO_SLIDES)}")
        for i, btn in enumerate(self._howto_chip_btns):
            try:
                btn.configure(
                    style="PhaseActive.TButton" if i == idx else "Phase.TButton"
                )
            except tk.TclError:
                pass
        if self._howto_prev_btn is not None:
            self._howto_prev_btn.configure(state=tk.DISABLED if idx == 0 else tk.NORMAL)
        if self._howto_next_btn is not None:
            last = idx >= len(HOWTO_SLIDES) - 1
            self._howto_next_btn.configure(
                state=tk.DISABLED if last else tk.NORMAL,
                text="Done" if last else "Next →",
            )
        self._howto_redraw()

    def _howto_redraw(self) -> None:
        canvas = self._howto_canvas
        if canvas is None:
            return
        try:
            w = max(320, int(canvas.winfo_width()))
            h = max(220, int(canvas.winfo_height()))
        except tk.TclError:
            return
        canvas.delete("all")
        scene = str(HOWTO_SLIDES[self._howto_slide]["scene"])

        for x in range(40, w, 48):
            canvas.create_line(x, 0, x, h, fill="#3D355B", width=1)
        for y in range(20, h, 48):
            canvas.create_line(0, y, w, y, fill="#3D355B", width=1)

        cx = w * 0.5
        cy = h * 0.52
        laser = UI.ACCENT_BRIGHT
        cam = "#7AD4FF"
        amber = "#F0A84A"
        box = UI.SURFACE_MUTED
        ink = UI.TEXT_LIGHT

        def node(x: float, y: float, ww: float, hh: float, title: str, sub: str, outline: str) -> None:
            canvas.create_rectangle(
                x - ww / 2,
                y - hh / 2,
                x + ww / 2,
                y + hh / 2,
                fill=box,
                outline=outline,
                width=2,
            )
            canvas.create_text(x, y - 8, text=title, fill=ink, font=UI.FONT_BOLD)
            canvas.create_text(x, y + 12, text=sub, fill=UI.FEED_FG, font=UI.FONT_XS)

        def arrow(x0: float, y0: float, x1: float, y1: float, color: str) -> None:
            canvas.create_line(x0, y0, x1, y1, fill=color, width=3, arrow=tk.LAST)

        cam1 = (w * 0.14, cy - 60)
        cam2 = (w * 0.14, cy + 60)
        mlp = (cx, cy)
        galvo = (w * 0.72, cy)
        hit = (w * 0.9, cy)

        if scene == "pipeline":
            node(*cam1, 100, 52, "CAM 1", "left eye", cam)
            node(*cam2, 100, 52, "CAM 2", "right eye", cam)
            node(*mlp, 120, 72, "MLP", "map pixels → aim", laser)
            node(*galvo, 110, 72, "GALVO", "fast mirrors", amber)
            canvas.create_oval(hit[0] - 12, hit[1] - 12, hit[0] + 12, hit[1] + 12, fill=laser, outline="")
            canvas.create_text(hit[0], hit[1] - 30, text="HIT", fill=laser, font=UI.FONT_SECTION)
            arrow(cam1[0] + 52, cam1[1], mlp[0] - 64, mlp[1] - 12, cam)
            arrow(cam2[0] + 52, cam2[1], mlp[0] - 64, mlp[1] + 12, cam)
            arrow(mlp[0] + 64, mlp[1], galvo[0] - 58, galvo[1], laser)
            arrow(galvo[0] + 58, galvo[1], hit[0] - 16, hit[1], laser)
            canvas.create_text(
                cx,
                h * 0.14,
                text="Live path:  cameras  →  MLP  →  mirrors  →  laser",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

        elif scene == "cameras":
            node(w * 0.22, cy - 70, 150, 100, "CAM 1", "detect target", cam)
            node(w * 0.22, cy + 70, 150, 100, "CAM 2", "detect target", cam)
            canvas.create_rectangle(
                w * 0.22 - 40, cy - 95, w * 0.22 + 25, cy - 45, outline=laser, width=2
            )
            canvas.create_rectangle(
                w * 0.22 - 30, cy + 45, w * 0.22 + 35, cy + 95, outline=laser, width=2
            )
            node(cx + 40, cy, 160, 80, "STEREO MATCH", "same object, two views", laser)
            arrow(w * 0.22 + 78, cy - 70, cx + 40 - 85, cy - 10, cam)
            arrow(w * 0.22 + 78, cy + 70, cx + 40 - 85, cy + 10, cam)
            canvas.create_text(
                cx + 40,
                cy + 70,
                text="(x1, y1, x2, y2)",
                fill=cam,
                font=UI.FONT_BOLD,
            )
            canvas.create_text(
                cx,
                h * 0.14,
                text="Two views of one target become four numbers",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

        elif scene == "mlp":
            node(w * 0.18, cy, 130, 90, "STEREO", "(x1,y1,x2,y2)", cam)
            node(cx, cy, 200, 120, "MLP", "multilayer perceptron", laser)
            # net glyph
            nx, ny = cx, cy + 18
            canvas.create_oval(nx - 50, ny - 4, nx - 42, ny + 4, fill=cam, outline="")
            for oy in (-24, 0, 24):
                canvas.create_oval(nx - 4, ny + oy - 4, nx + 4, ny + oy + 4, fill=ink, outline="")
                canvas.create_line(nx - 42, ny, nx - 4, ny + oy, fill=UI.BORDER_SOFT)
            for oy in (-12, 12):
                canvas.create_oval(nx + 42, ny + oy - 4, nx + 50, ny + oy + 4, fill=laser, outline="")
                for iy in (-24, 0, 24):
                    canvas.create_line(nx + 4, ny + iy, nx + 42, ny + oy, fill=UI.BORDER_SOFT)
            node(w * 0.82, cy, 130, 90, "AIM", "(gx, gy)", amber)
            arrow(w * 0.18 + 68, cy, cx - 105, cy, cam)
            arrow(cx + 105, cy, w * 0.82 - 68, cy, amber)
            canvas.create_text(
                cx,
                h * 0.14,
                text="Learned map: camera pixels → mirror angles",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

        elif scene == "galvo":
            node(w * 0.2, cy, 120, 80, "MLP", "(gx, gy)", laser)
            node(cx, cy, 160, 100, "GALVO", "X / Y mirrors", amber)
            # mirror glyphs
            canvas.create_line(cx - 30, cy - 10, cx + 10, cy - 35, fill=ink, width=3)
            canvas.create_line(cx - 5, cy + 5, cx + 35, cy - 15, fill=ink, width=3)
            canvas.create_oval(w * 0.82 - 14, cy - 14, w * 0.82 + 14, cy + 14, fill=laser, outline="")
            canvas.create_text(w * 0.82, cy - 36, text="LASER", fill=laser, font=UI.FONT_SECTION)
            canvas.create_rectangle(
                w * 0.82 - 22, cy + 40, w * 0.82 + 22, cy + 95, outline=cam, width=2
            )
            canvas.create_text(w * 0.82, cy + 112, text="target", fill=UI.FEED_FG, font=UI.FONT_XS)
            arrow(w * 0.2 + 64, cy, cx - 85, cy, laser)
            arrow(cx + 85, cy, w * 0.82 - 18, cy, laser)
            canvas.create_text(
                cx,
                h * 0.14,
                text="Angles drive mirrors · mirrors aim the beam",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

        elif scene == "why":
            items = [
                (w * 0.2, "No brittle\ncalibration math"),
                (cx, "Learns real\nlenses & mounts"),
                (w * 0.8, "Edge-ready\nlive loop"),
            ]
            for x, label in items:
                canvas.create_oval(x - 70, cy - 70, x + 70, cy + 70, outline=laser, width=2, fill=box)
                canvas.create_text(x, cy, text=label, fill=ink, font=UI.FONT_SM, justify=tk.CENTER)
            canvas.create_text(
                cx,
                h * 0.14,
                text="Game-changing: pixels → physical aim, learned end-to-end",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

        elif scene == "apps":
            apps = [
                "Pest control",
                "Animal training",
                "Medical assist",
                "Search & locate",
                "Plant / lab work",
                "Motion tracking",
            ]
            cols = 3
            for i, name in enumerate(apps):
                r, c = divmod(i, cols)
                x = w * (0.2 + c * 0.3)
                y = h * (0.32 + r * 0.32)
                canvas.create_rectangle(
                    x - 90, y - 36, x + 90, y + 36, fill=box, outline=laser, width=2
                )
                canvas.create_text(x, y, text=name, fill=ink, font=UI.FONT_BOLD)
            canvas.create_text(
                cx,
                h * 0.12,
                text="Same pipeline · swap the target",
                fill=UI.FEED_FG,
                font=UI.FONT_SM,
            )

    def _reset_center_widget_refs(self) -> None:
        """Null panel-owned widgets before destroy so phase switches stay safe."""
        self.entries = {}
        self.output_label = None
        self.status_label = None
        self.training_summary_label = None
        self.untrained_banner = None
        self._untrained_banner_host = None
        self._train_start_btn = None
        self._train_stop_btn = None
        self._verify_start_btn = None
        self._verify_stop_btn = None
        self._phase1_next_label = None
        self._phase1_steps_label = None
        self._phase2_next_label = None
        self._phase2_steps_label = None
        self._train_status_label = None
        self._track_status_label = None
        self._sweep_status_label = None
        self._aim_center_btn = None
        self._aim_box_btn = None
        self._aim_red_btn = None
        self._aim_stop_btn = None
        self._fov_start_btn = None
        self._fov_stop_btn = None
        self._galvo_gx_entry = None
        self._galvo_gy_entry = None
        self._circle_start_btn = None
        self._circle_stop_btn = None
        self._range_start_btn = None
        self._set_tracking_model_line = None  # type: ignore[assignment]
        self._engine_warning_label = None
        self._detection_mode_hint = None
        self._howto_canvas = None
        self._howto_chapter = None
        self._howto_headline = None
        self._howto_sub = None
        self._howto_script = None
        self._howto_progress = None
        self._howto_prev_btn = None
        self._howto_next_btn = None
        self._howto_chip_btns = []
    def _phase1_next_step(self) -> str:
        """Return the next Phase 1 action id: arm | fov | train | done."""
        if not self._laser_is_armed():
            return "arm"
        if self._fov_bounds is None:
            return "fov"
        if self.untrained or not self._training_summary:
            return "train"
        return "done"

    def _phase1_step_copy(self) -> tuple[str, str]:
        """(headline, checklist) for the Phase 1 recipe card."""
        nxt = self._phase1_next_step()
        checks = [
            ("1. ACTIVATE laser", nxt != "arm"),
            ("2. FOV detect", self._fov_bounds is not None),
            (
                f"3. Train MLP ({DEFAULT_TRAIN_STEPS}×{DEFAULT_TRAIN_STEPS})",
                not self.untrained and bool(self._training_summary),
            ),
        ]
        lines = [("✓ " if done else "○ ") + label for label, done in checks]
        headlines = {
            "arm": "NEXT → ACTIVATE laser (red button in banner)",
            "fov": "NEXT → FOV detect (green button below)",
            "train": "NEXT → Train MLP at this range (green button)",
            "done": "Phase 1 complete for this range — switch to Phase 2 when ready",
        }
        return headlines[nxt], "\n".join(lines)

    def _refresh_phase1_next_step(self) -> None:
        """Highlight the next Phase 1 CTA in green; keep recipe card in sync."""
        if self._app_phase != AppPhase.PHASE1:
            return
        nxt = self._phase1_next_step()
        headline, checklist = self._phase1_step_copy()
        if self._phase1_next_label is not None:
            try:
                self._phase1_next_label.config(text=headline)
            except tk.TclError:
                pass
        if self._phase1_steps_label is not None:
            try:
                self._phase1_steps_label.config(text=checklist)
            except tk.TclError:
                pass

        def style_for(step_id: str) -> str:
            return "Next.TButton" if nxt == step_id else "TButton"

        if self._fov_start_btn is not None:
            try:
                state = str(self._fov_start_btn.cget("state"))
                self._fov_start_btn.configure(style=style_for("fov"))
                if state == "disabled":
                    self._fov_start_btn.state(["disabled"])
            except tk.TclError:
                pass
        if self._train_start_btn is not None:
            try:
                state = str(self._train_start_btn.cget("state"))
                self._train_start_btn.configure(style=style_for("train"))
                if state == "disabled":
                    self._train_start_btn.state(["disabled"])
            except tk.TclError:
                pass

    def _build_disabled_region(self, parent: tk.Widget, region: str) -> None:
        if region in SLOT_EXCLUSIVE:
            candidates = [PANEL_BY_ID[pid] for pid in SLOT_EXCLUSIVE[region]]
            titles = " / ".join(spec.title for spec in candidates)
            hint = f"Enable {titles} from the Panels menu."
        else:
            candidates = [spec for spec in PANEL_SPECS if spec.region == region]
            if len(candidates) == 1:
                hint = f"Enable {candidates[0].title} from the Panels menu."
            else:
                hint = "Enable a panel from the Panels menu."

        panel = _panel(parent, "Empty slot", disabled=True)
        panel.pack(fill=tk.BOTH, expand=True)
        tk.Label(
            panel._content,
            text=hint,
            fg=UI.TEXT_DIM,
            bg=panel._content["bg"],
            font=UI.FONT,
            justify=tk.CENTER,
            wraplength=280,
        ).pack(expand=True, pady=(8, 12))

        options = tk.Frame(panel._content, bg=panel._content["bg"])
        options.pack()
        for spec in candidates:
            var = self._panel_vars.setdefault(
                spec.panel_id,
                tk.BooleanVar(value=self._panel_enabled.get(spec.panel_id, False)),
            )
            ttk.Checkbutton(
                options,
                text=f"Show {spec.title}",
                variable=var,
                command=lambda pid=spec.panel_id: self._set_panel_enabled(pid, self._panel_vars[pid].get()),
            ).pack(anchor="w", pady=1)

    def _build_mlp_panel(self, parent: tk.Widget) -> None:
        panel = _panel(parent, "MLP / Train")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        recipe = tk.Frame(content, bg=UI.ACCENT_SOFT, padx=10, pady=8)
        recipe.pack(fill=tk.X, pady=(0, 8))
        headline, checklist = self._phase1_step_copy()
        self._phase1_next_label = tk.Label(
            recipe,
            text=headline,
            fg=UI.TEXT,
            bg=UI.ACCENT_SOFT,
            font=UI.FONT_BOLD,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._phase1_next_label.pack(fill=tk.X)
        _bind_wraplength(self._phase1_next_label)
        self._phase1_steps_label = tk.Label(
            recipe,
            text=checklist,
            fg=UI.TEXT_MUTED,
            bg=UI.ACCENT_SOFT,
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._phase1_steps_label.pack(fill=tk.X, pady=(4, 0))
        _bind_wraplength(self._phase1_steps_label)
        multi_note = tk.Label(
            recipe,
            text=(
                "Train mode: Custom (type any cm) or Set distances (20/25/30 → Merge). "
                "FOV → Train tags range_XXcm either way."
            ),
            fg=UI.TEXT_DIM,
            bg=UI.ACCENT_SOFT,
            font=UI.FONT_XS,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        multi_note.pack(fill=tk.X, pady=(6, 0))
        _bind_wraplength(multi_note)

        if self.untrained:
            banner = tk.Frame(content, bg=UI.ACCENT_SOFT, padx=8, pady=6)
            banner.pack(fill=tk.X, pady=(0, 8))
            self._untrained_banner_host = banner
            self.untrained_banner = tk.Label(
                banner,
                text="No trained model — showing untrained output",
                fg=UI.WARNING,
                bg=UI.ACCENT_SOFT,
                font=UI.FONT_ITALIC,
                anchor="w",
            )
            self.untrained_banner.pack(fill=tk.X)
        else:
            self._untrained_banner_host = tk.Label(content)
            self.untrained_banner = self._untrained_banner_host

        summary_row = tk.Frame(content, bg=content["bg"])
        summary_row.pack(fill=tk.X, pady=(0, 6))
        self.training_summary_label = tk.Label(
            summary_row,
            text=self._format_training_summary(),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self.training_summary_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        _bind_wraplength(self.training_summary_label)
        ttk.Button(summary_row, text="Reload model", command=self._reload_model).pack(side=tk.RIGHT)

        _section_header(content, "Board distance", pady=(10, 4))
        range_hint = tk.Label(
            content,
            text=(
                "Custom: type the tape-measured cm, then FOV → Train (one model at that range). "
                "Set distances: run 20/25/30 each, then Merge & train one model."
            ),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            justify=tk.LEFT,
            wraplength=360,
            anchor="w",
        )
        range_hint.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(range_hint)

        mode_row = tk.Frame(content, bg=content["bg"])
        mode_row.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            mode_row,
            text="Mode:",
            fg=UI.TEXT,
            bg=content["bg"],
            font=UI.FONT_SM,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            mode_row,
            text="Custom distance",
            value=RANGE_MODE_CUSTOM,
            variable=self._range_mode,
            command=self._on_range_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            mode_row,
            text="Set distances (20/25/30)",
            value=RANGE_MODE_SET,
            variable=self._range_mode,
            command=self._on_range_mode_changed,
        ).pack(side=tk.LEFT)

        self._custom_range_frame = tk.Frame(content, bg=content["bg"])
        self._custom_range_frame.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            self._custom_range_frame,
            text="Distance (cm):",
            fg=UI.TEXT,
            bg=content["bg"],
            font=UI.FONT_SM,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._custom_range_entry = _styled_entry(self._custom_range_frame, width=8)
        self._custom_range_entry.insert(0, self._custom_range_cm.get())
        self._custom_range_entry.pack(side=tk.LEFT, padx=(0, 6))
        self._custom_range_entry.bind("<Return>", lambda _e: self._on_custom_range_commit())
        self._custom_range_entry.bind("<FocusOut>", lambda _e: self._on_custom_range_commit())
        ttk.Button(
            self._custom_range_frame,
            text="Apply",
            command=self._on_custom_range_commit,
        ).pack(side=tk.LEFT)

        self._set_range_frame = tk.Frame(content, bg=content["bg"])
        self._set_range_frame.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            self._set_range_frame,
            text="Board distance:",
            fg=UI.TEXT,
            bg=content["bg"],
            font=UI.FONT_SM,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._set_range_radios = []
        for cm in MULTI_RANGE_CM:
            rb = ttk.Radiobutton(
                self._set_range_frame,
                text=f"{cm} cm",
                value=str(cm),
                variable=self._range_cm,
                command=self._on_range_cm_changed,
            )
            rb.pack(side=tk.LEFT, padx=(0, 6))
            self._set_range_radios.append(rb)

        self._multi_range_status_label = tk.Label(
            content,
            textvariable=self._multi_range_status,
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._multi_range_status_label.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(self._multi_range_status_label)

        merge_row = tk.Frame(content, bg=content["bg"])
        merge_row.pack(fill=tk.X, pady=(0, 8))
        self._merge_range_btn = ttk.Button(
            merge_row,
            text="Merge & train 20/25/30",
            style="Accent.TButton",
            command=self._start_merge_multi_range,
        )
        self._merge_range_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(
            merge_row,
            text="Refresh status",
            command=self._refresh_multi_range_status,
        ).pack(side=tk.LEFT)

        self.root.after_idle(self._sync_range_mode_widgets)

        _section_header(content, "Train at range", pady=(10, 4))
        train_row = tk.Frame(content, bg=content["bg"])
        train_row.pack(fill=tk.X, pady=(0, 6))
        self._train_start_btn = ttk.Button(
            train_row,
            text=f"Train MLP at {self._selected_range_cm()} cm",
            command=self._start_train_at_range,
        )
        self._train_start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self._train_stop_btn = ttk.Button(
            train_row,
            text="Stop",
            style="Danger.TButton",
            command=self._stop_train_at_range,
            state=tk.DISABLED,
        )
        self._train_stop_btn.pack(side=tk.LEFT)

        train_eta = estimate_train_at_range_seconds()
        train_hint = tk.Label(
            content,
            text=(
                f"{DEFAULT_TRAIN_STEPS}×{DEFAULT_TRAIN_STEPS} FOV grid → 2×32 MappingMLP "
                f"(~1.3k params) + spatial holdout score. "
                f"Est. {self._format_eta(train_eta)} "
                f"(~{train_eta * 0.85:.0f}s sweep + ~{train_eta * 0.15:.0f}s train)."
            ),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            justify=tk.LEFT,
            wraplength=360,
            anchor="w",
        )
        train_hint.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(train_hint)

        train_status = tk.Label(
            content,
            textvariable=self._train_status,
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_ITALIC,
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        train_status.pack(fill=tk.X, pady=(0, 8))
        _bind_wraplength(train_status)
        self._train_status_label = train_status

        self.root.after_idle(self._refresh_phase1_next_step)
        self.root.after_idle(self._refresh_multi_range_status)

        _section_header(content, "Manual inference", pady=(10, 4))
        inputs_frame = tk.Frame(content, bg=content["bg"])
        inputs_frame.pack(fill=tk.X, pady=(0, 6))

        self.entries = {}
        defaults = {"x1": "0.5", "y1": "0.5", "x2": "0.5", "y2": "0.5"}
        for i, label in enumerate(("x1", "y1", "x2", "y2")):
            row_frame = tk.Frame(inputs_frame, bg=content["bg"])
            row_frame.grid(row=i // 2, column=i % 2, sticky="ew", padx=4, pady=2)
            tk.Label(
                row_frame,
                text=f"{label}:",
                width=4,
                anchor="e",
                bg=content["bg"],
                fg=UI.TEXT,
                font=UI.FONT_SM,
            ).pack(side=tk.LEFT)
            entry = _styled_entry(row_frame, width=10)
            entry.insert(0, defaults[label])
            entry.pack(side=tk.LEFT, padx=(4, 0))
            self.entries[label] = entry
        inputs_frame.columnconfigure(0, weight=1)
        inputs_frame.columnconfigure(1, weight=1)

        ttk.Button(content, text="Run Inference", style="Accent.TButton", command=self._run_inference).pack(
            pady=(0, 6)
        )

        output_outer = tk.Frame(content, bg=UI.BORDER, padx=1, pady=1)
        output_outer.pack(fill=tk.X)
        output_frame = tk.Frame(output_outer, bg=UI.SURFACE_MUTED, padx=10, pady=8)
        output_frame.pack(fill=tk.X)
        tk.Label(
            output_frame,
            text="MLP output",
            font=UI.FONT_TITLE,
            bg=UI.SURFACE_MUTED,
            fg=UI.TEXT,
        ).pack(anchor="w")
        self.output_label = tk.Label(
            output_frame,
            text="gx: —\ngy: —",
            font=UI.FONT_MONO,
            bg=UI.SURFACE_MUTED,
            fg=UI.TEXT,
            anchor="w",
            justify=tk.LEFT,
        )
        self.output_label.pack(fill=tk.X, pady=(4, 0))

        self.status_label = tk.Label(
            content, text="", fg=UI.DANGER, bg=content["bg"], font=UI.FONT_SM
        )
        self.status_label.pack(fill=tk.X)

    def _build_tracking_panel(self, parent: tk.Widget) -> None:
        panel = _panel(parent, "Tracking")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        recipe = tk.Frame(content, bg=UI.ACCENT_SOFT, padx=10, pady=8)
        recipe.pack(fill=tk.X, pady=(0, 8))
        headline, checklist = self._phase2_step_copy()
        self._phase2_next_label = tk.Label(
            recipe,
            text=headline,
            fg=UI.TEXT,
            bg=UI.ACCENT_SOFT,
            font=UI.FONT_BOLD,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._phase2_next_label.pack(fill=tk.X)
        _bind_wraplength(self._phase2_next_label)
        self._phase2_steps_label = tk.Label(
            recipe,
            text=checklist,
            fg=UI.TEXT_MUTED,
            bg=UI.ACCENT_SOFT,
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._phase2_steps_label.pack(fill=tk.X, pady=(4, 0))
        _bind_wraplength(self._phase2_steps_label)

        model_line = tk.StringVar()

        def set_model_line() -> None:
            if self.untrained:
                text = "Model: untrained — reload after Phase 1 train."
            else:
                text = "Model: loaded"
                summary = self._training_summary
                val_mae = summary.get("val_mae_total") if summary else None
                if isinstance(val_mae, (int, float)):
                    text += f" · val_mae={val_mae:.6f}"
            model_line.set(text)

        self._set_tracking_model_line = set_model_line  # type: ignore[method-assign]
        set_model_line()

        _section_header(content, "Model", pady=(10, 4))
        summary_row = tk.Frame(content, bg=content["bg"])
        summary_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            summary_row,
            textvariable=model_line,
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(summary_row, text="Reload model", command=self._reload_model).pack(side=tk.RIGHT)

        tk.Label(
            content,
            text="Trained on laser dots — YOLO person centers may miss.",
            fg=UI.WARNING,
            bg=content["bg"],
            font=UI.FONT_XS,
            justify=tk.LEFT,
            wraplength=360,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        _section_header(content, "Live track", pady=(10, 4))
        tk.Label(
            content,
            text="Center → P1 aim · Box → P1 follow",
            fg=UI.TEXT,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))
        track_hint = tk.Label(
            content,
            text=(
                "Center = matched person box centers → MLP (P1). "
                "Box = P1 outline; size follows YOLO. "
                "Red laser = handheld red pointer → MLP → green beam. "
                "Stop ends the run."
            ),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            justify=tk.LEFT,
            wraplength=360,
            anchor="w",
        )
        track_hint.pack(fill=tk.X, pady=(0, 6))
        _bind_wraplength(track_hint)

        aim_row = tk.Frame(content, bg=content["bg"])
        aim_row.pack(fill=tk.X, pady=(0, 4))
        self._aim_center_btn = ttk.Button(
            aim_row,
            text="Live track center",
            command=self._start_aim_yolo_center,
        )
        self._aim_center_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._aim_box_btn = ttk.Button(
            aim_row,
            text="Live track box",
            command=self._start_draw_yolo_box,
        )
        self._aim_box_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._aim_stop_btn = ttk.Button(
            aim_row,
            text="Stop",
            style="Danger.TButton",
            command=self._stop_aim_yolo,
            state=tk.DISABLED,
        )
        self._aim_stop_btn.pack(side=tk.LEFT)

        aim_row2 = tk.Frame(content, bg=content["bg"])
        aim_row2.pack(fill=tk.X, pady=(0, 6))
        self._aim_red_btn = ttk.Button(
            aim_row2,
            text="Live track red laser",
            command=self._start_aim_red_laser,
        )
        self._aim_red_btn.pack(side=tk.LEFT)

        track_status = tk.Label(
            content,
            textvariable=self._track_status,
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_ITALIC,
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        track_status.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(track_status)
        self._track_status_label = track_status

        self._engine_warning_label = tk.Label(
            content,
            text="",
            fg=UI.WARNING,
            bg=content["bg"],
            font=UI.FONT_XS,
            justify=tk.LEFT,
            wraplength=360,
            anchor="w",
        )
        self._engine_warning_label.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(self._engine_warning_label)
        self.root.after_idle(self._refresh_engine_warning_label)
        self.root.after_idle(self._refresh_phase2_next_step)

        # Keep aim status mirrored into train status var for shared helpers.
        if not self._track_status.get() and self._train_status.get():
            self._track_status.set(self._train_status.get())

    def _build_detection_controls(self, parent: tk.Widget, *, show_status: bool) -> None:
        mode_outer = tk.Frame(parent, bg=UI.BORDER_SOFT, padx=1, pady=1)
        mode_outer.pack(fill=tk.X, pady=(0, 6))
        mode_frame = tk.Frame(mode_outer, bg=UI.SURFACE_MUTED, padx=8, pady=4)
        mode_frame.pack(fill=tk.X)

        ttk.Radiobutton(
            mode_frame,
            text="Laser",
            value=DetectionMode.LASER.value,
            variable=self._detection_mode,
            command=self._on_detection_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            mode_frame,
            text="YOLO",
            value=DetectionMode.YOLO.value,
            variable=self._detection_mode,
            command=self._on_detection_mode_changed,
        ).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(
            mode_frame,
            text="Stereo",
            value=DetectionMode.STEREO.value,
            variable=self._detection_mode,
            command=self._on_detection_mode_changed,
        ).pack(side=tk.LEFT)

        # Match radiobutton chrome to the muted mode bar.
        style = ttk.Style(self.root)
        style.configure(
            "Mode.TRadiobutton",
            background=UI.SURFACE_MUTED,
            foreground=UI.TEXT_ON_PURPLE,
        )
        style.map("Mode.TRadiobutton", background=[("active", UI.SURFACE_MUTED)])
        for child in mode_frame.winfo_children():
            if isinstance(child, ttk.Radiobutton):
                child.configure(style="Mode.TRadiobutton")

        self._detection_mode_hint = tk.Label(
            parent,
            text="",
            fg=UI.TEXT_DIM,
            bg=parent["bg"],
            font=UI.FONT_XS,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._detection_mode_hint.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(self._detection_mode_hint)
        self.root.after_idle(self._refresh_detection_mode_hint)

        if show_status:
            self._detection_status_label = tk.Label(
                parent,
                textvariable=self._detection_status,
                fg=UI.TEXT_MUTED,
                bg=parent["bg"],
                font=UI.FONT_ITALIC,
                anchor="w",
                justify=tk.LEFT,
            )
            self._detection_status_label.pack(fill=tk.X, pady=(0, 4))

    def _build_galvo_panel(self, parent: tk.Widget) -> None:
        panel = _panel(parent, "Galvo Position")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        tk.Label(
            content,
            text=(
                "Helios live — soft |g|≤0.95, ramped moves"
                if self._galvo_live
                else "Mock galvo — Helios not connected"
            ),
            fg=UI.LIVE if self._galvo_live else UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        _section_header(content, "Position", pady=(10, 4))
        # Big readable gx / gy chips
        pos_row = tk.Frame(content, bg=content["bg"])
        pos_row.pack(fill=tk.X, pady=(0, 6))
        pos_row.columnconfigure(0, weight=1)
        pos_row.columnconfigure(1, weight=1)

        for col, (axis, var) in enumerate(
            (("gx", self._galvo_gx_display), ("gy", self._galvo_gy_display))
        ):
            chip_halo = tk.Frame(pos_row, bg=content["bg"], padx=4, pady=2)
            chip_halo.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
            chip = tk.Frame(chip_halo, bg=UI.SURFACE_MUTED, padx=14, pady=12)
            chip.pack(fill=tk.BOTH, expand=True)
            tk.Label(
                chip,
                text=axis.upper(),
                font=UI.FONT_SECTION,
                bg=UI.SURFACE_MUTED,
                fg=UI.TEXT_MUTED,
                anchor="w",
            ).pack(fill=tk.X)
            tk.Label(
                chip,
                textvariable=var,
                font=UI.FONT_MONO_LG,
                bg=UI.SURFACE_MUTED,
                fg=UI.TEXT,
                anchor="w",
            ).pack(fill=tk.X, pady=(4, 0))

        move_row = tk.Frame(content, bg=content["bg"])
        move_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(move_row, text="gx:", bg=content["bg"], fg=UI.TEXT, font=UI.FONT_SM).pack(side=tk.LEFT)
        self._galvo_gx_entry = _styled_entry(move_row, width=8)
        self._galvo_gx_entry.insert(0, "0.0")
        self._galvo_gx_entry.pack(side=tk.LEFT, padx=(4, 10))
        tk.Label(move_row, text="gy:", bg=content["bg"], fg=UI.TEXT, font=UI.FONT_SM).pack(side=tk.LEFT)
        self._galvo_gy_entry = _styled_entry(move_row, width=8)
        self._galvo_gy_entry.insert(0, "0.0")
        self._galvo_gy_entry.pack(side=tk.LEFT, padx=(4, 10))
        ttk.Button(move_row, text="Go", command=self._go_galvo_position).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(move_row, text="Center", command=self._center_galvo).pack(side=tk.LEFT)

        _section_header(content, "Patterns", pady=(10, 4))
        pattern_row = tk.Frame(content, bg=content["bg"])
        pattern_row.pack(fill=tk.X, pady=(0, 6))
        self._circle_start_btn = ttk.Button(
            pattern_row,
            text="Draw circle",
            command=self._start_circle,
        )
        self._circle_start_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._range_start_btn = ttk.Button(
            pattern_row,
            text="Show max range",
            command=self._start_max_range,
        )
        self._range_start_btn.pack(side=tk.LEFT, padx=(0, 4))
        self._circle_stop_btn = ttk.Button(
            pattern_row,
            text="Stop",
            style="Danger.TButton",
            command=self._stop_circle,
            state=tk.DISABLED,
        )
        self._circle_stop_btn.pack(side=tk.LEFT)

        hint = tk.Label(
            content,
            text=(
                f"Max range traces soft ±{SOFT_BOX_HALF:.2f} square (placement aid). "
                "Circle / max range ask to arm; Cancel still runs blanked. "
                "OFF hard-kills anytime. OD4+ required."
            ),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_XS,
            justify=tk.LEFT,
            wraplength=420,
            anchor="w",
        )
        hint.pack(fill=tk.X, pady=(0, 6))
        _bind_wraplength(hint)

        fov_eta = estimate_fov_probe_seconds()
        if self._app_phase == AppPhase.PHASE2:
            phase_note = tk.Label(
                content,
                text="FOV / train are Phase 1 tools.",
                fg=UI.TEXT_MUTED,
                bg=content["bg"],
                font=UI.FONT_XS,
                justify=tk.LEFT,
                wraplength=420,
                anchor="w",
            )
            phase_note.pack(fill=tk.X, pady=(0, 4))
            _bind_wraplength(phase_note)

        _section_header(content, "FOV detect", pady=(10, 4))
        fov_hint = tk.Label(
            content,
            text=(
                "FOV detect: expand ±X/±Y edges, then walk corners. "
                f"Est. {self._format_eta(fov_eta)}."
            ),
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_XS,
            justify=tk.LEFT,
            wraplength=420,
            anchor="w",
        )
        fov_hint.pack(fill=tk.X, pady=(0, 6))
        _bind_wraplength(fov_hint)

        fov_row = tk.Frame(content, bg=content["bg"])
        fov_row.pack(fill=tk.X, pady=(0, 6))
        self._fov_start_btn = ttk.Button(
            fov_row,
            text="FOV detect",
            command=self._start_fov_detect,
        )
        self._fov_start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self._fov_stop_btn = ttk.Button(
            fov_row,
            text="Stop",
            style="Danger.TButton",
            command=self._stop_fov_detect,
            state=tk.DISABLED,
        )
        self._fov_stop_btn.pack(side=tk.LEFT)
        self.root.after_idle(self._refresh_phase1_next_step)

        fov_status = tk.Label(
            content,
            textvariable=self._fov_status,
            fg=UI.LIVE if self._fov_bounds is not None else UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        fov_status.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(fov_status)

        sweep_status = tk.Label(
            content,
            textvariable=self._sweep_status,
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_ITALIC,
            anchor="w",
            justify=tk.LEFT,
            wraplength=420,
        )
        sweep_status.pack(fill=tk.X, pady=(0, 4))
        _bind_wraplength(sweep_status)
        self._sweep_status_label = sweep_status

    def _update_galvo_display(self, gx: float, gy: float) -> None:
        self._galvo_gx_display.set(f"{gx:+.4f}")
        self._galvo_gy_display.set(f"{gy:+.4f}")

    def _set_fov_bounds(self, bounds: FovBounds | None, *, message: str | None = None) -> None:
        self._fov_bounds = bounds
        if bounds is not None:
            try:
                bounds.save()
            except OSError:
                pass
            text = message or f"FOV: {bounds.format()}"
            self._fov_status.set(text)
        else:
            self._fov_status.set(message or "FOV: not set — run FOV detect at this range.")

    def _motion_busy(self) -> bool:
        return (
            (self._fov_thread is not None and self._fov_thread.is_alive())
            or (self._train_thread is not None and self._train_thread.is_alive())
            or (self._verify_thread is not None and self._verify_thread.is_alive())
            or (self._circle_thread is not None and self._circle_thread.is_alive())
            or (self._aim_thread is not None and self._aim_thread.is_alive())
        )

    def _laser_is_armed(self) -> bool:
        return bool(self._laser_armed)

    def _try_activate_laser(self, status_var: tk.StringVar | None = None) -> bool:
        """Arm laser hardware after user approval. Returns True if armed."""
        try:
            self._apply_laser_hardware(True)
        except Exception as exc:
            self._laser_enabled.set(False)
            try:
                self._apply_laser_hardware(False)
            except Exception:
                pass
            msg = f"Laser activate failed: {exc}"
            if status_var is not None:
                status_var.set(msg)
            else:
                self._sweep_status.set(msg)
            messagebox.showerror("Laser activate failed", msg, parent=self.root)
            self._apply_laser_chrome(False)
            return False

        self._laser_enabled.set(True)
        self._laser_status.set(
            "ARMED via Helios ILDA [green] — OD4+ on. SELF-DESTRUCT kills anytime."
        )
        self._sweep_status.set("Laser ON (armed).")
        self._apply_laser_chrome(True)
        if status_var is not None:
            status_var.set("Laser activated — continue.")
        return True

    def _require_laser_armed(self, status_var: tk.StringVar | None = None) -> bool:
        """FOV / train / aim need Laser ON — offer a popup to activate if off."""
        if self._laser_is_armed():
            return True

        if not self._galvo_live:
            msg = "Helios not connected — cannot activate laser."
            if status_var is not None:
                status_var.set(msg)
            else:
                self._sweep_status.set(msg)
            messagebox.showwarning("Laser unavailable", msg, parent=self.root)
            return False

        approved = messagebox.askokcancel(
            "Laser required",
            "This action needs the laser ON.\n\n"
            "Activate now?\n\n"
            "Class 3R 520 nm — OD4+ eyewear required.\n"
            "SELF-DESTRUCT hard-kills the beam anytime.",
            parent=self.root,
        )
        if not approved:
            msg = "Laser still OFF — activate to continue."
            if status_var is not None:
                status_var.set(msg)
            else:
                self._sweep_status.set(msg)
            return False

        return self._try_activate_laser(status_var)

    def _offer_laser_arm(self, status_var: tk.StringVar | None = None) -> None:
        """Ask to arm for optional-beam patterns; Cancel/failure still continues blanked."""
        if self._laser_is_armed() or not self._galvo_live:
            return

        approved = messagebox.askokcancel(
            "Activate laser?",
            "Draw circle / max range can show a visible beam with the laser ON.\n\n"
            "Activate now?\n\n"
            "Cancel = still run the pattern with the beam blanked.\n\n"
            "Class 3R 520 nm — OD4+ eyewear required.\n"
            "SELF-DESTRUCT hard-kills the beam anytime.",
            parent=self.root,
        )
        if not approved:
            if status_var is not None:
                status_var.set("Laser left OFF — pattern will run blanked.")
            return

        self._try_activate_laser(status_var)

    def _apply_laser_hardware(self, on: bool) -> None:
        """Hard apply laser state — wins over any in-progress motion."""
        want_on = bool(on)
        # Publish armed flag before USB so aim threads never re-arm after a kill.
        self._laser_armed = want_on
        setter = getattr(self._galvo, "set_laser", None)
        if setter is None:
            raise RuntimeError("Laser control not available.")
        if not want_on:
            # Stop live aim/patterns immediately so OFF cannot race with stream_rect.
            self._aim_stop.set()
            self._circle_stop.set()
            self._verify_stop.set()
            # Blank ILDA + close shutter FIRST. Clearing the pattern while still
            # armed rewrote a single lit hold (looked like "low power still on").
            setter(False)
            self._clear_aim_pattern()
            try:
                setter(False)
            except Exception:
                pass
        else:
            setter(True)

    def _toggle_laser_from_banner(self) -> None:
        """Doof self-destruct button — flips master arm state."""
        if not self._galvo_live:
            return
        self._laser_enabled.set(not self._laser_is_armed())
        self._on_laser_toggle()

    def _set_self_destruct_enabled(self, enabled: bool) -> None:
        canvas = getattr(self, "_laser_arm_canvas", None)
        if canvas is None:
            return
        canvas.configure(cursor="hand2" if enabled else "arrow")
        if not enabled:
            self._draw_self_destruct_button(armed=False, disabled=True)
        else:
            self._draw_self_destruct_button(armed=self._laser_is_armed(), disabled=False)

    def _draw_self_destruct_button(self, *, armed: bool, disabled: bool = False) -> None:
        """Big red circle: ACTIVATE (off) / SELF-DESTRUCT (on)."""
        canvas = self._laser_arm_canvas
        canvas.delete("all")
        size = self._laser_btn_size
        pad = 4
        fill = UI.SURFACE_DISABLED if disabled else UI.SELF_DESTRUCT_RED
        ring = UI.BORDER if disabled else UI.SELF_DESTRUCT_RING
        dark = UI.TEXT_DIM if disabled else UI.SELF_DESTRUCT_DARK
        canvas.create_oval(pad, pad, size - pad, size - pad, fill=dark, outline="")
        canvas.create_oval(
            pad + 3,
            pad + 3,
            size - pad - 3,
            size - pad - 3,
            fill=fill,
            outline=ring,
            width=3,
        )
        label = "SELF-\nDESTRUCT" if armed else "ACTIVATE"
        canvas.create_text(
            size // 2,
            size // 2,
            text=label,
            fill=UI.TEXT_WHITE,
            font=("DejaVu Sans", 11, "bold"),
            justify=tk.CENTER,
        )

    def _apply_laser_chrome(self, armed: bool) -> None:
        """Only the master-arm card turns red when armed — rest of UI stays put."""
        if armed:
            banner_bg = UI.WARN_BANNER_ON
            headline = "LASER ON — ARMED"
            status_fg = UI.TEXT_WHITE
        else:
            banner_bg = UI.WARN_BANNER_OFF
            headline = "LASER OFF"
            status_fg = UI.TEXT_WHITE

        self._laser_banner.configure(bg=banner_bg)
        self._laser_banner_inner.configure(bg=banner_bg)
        self._laser_text_col.configure(bg=banner_bg)
        self._laser_headline.set(headline)
        self._laser_headline_label.configure(bg=banner_bg, fg=UI.TEXT_WHITE)
        self._laser_status_label.configure(bg=banner_bg, fg=status_fg)
        self._laser_arm_canvas.configure(bg=banner_bg)
        self._draw_self_destruct_button(armed=armed, disabled=not self._galvo_live)
        self._refresh_phase1_next_step()

    def _on_laser_toggle(self) -> None:
        on = bool(self._laser_enabled.get())
        if on:
            approved = messagebox.askokcancel(
                "Activate laser?",
                "Confirm Laser ON.\n\n"
                "Class 3R 520 nm — OD4+ eyewear required.\n"
                "Never aim at eyes, reflective surfaces, aircraft, or vehicles.\n\n"
                "SELF-DESTRUCT hard-kills the beam anytime.",
                parent=self.root,
            )
            if not approved:
                self._laser_enabled.set(False)
                self._apply_laser_chrome(False)
                return

        try:
            self._apply_laser_hardware(on)
        except Exception as exc:
            self._laser_enabled.set(False)
            try:
                self._apply_laser_hardware(False)
            except Exception:
                pass
            self._laser_status.set(f"Laser toggle failed: {exc}")
            self._apply_laser_chrome(False)
            return

        if on:
            self._laser_status.set(
                "ARMED via Helios ILDA [green] — OD4+ on. SELF-DESTRUCT kills anytime."
            )
            self._sweep_status.set("Laser ON (armed).")
            self._apply_laser_chrome(True)
        else:
            self._laser_status.set("Laser OFF (self-destruct).")
            self._sweep_status.set("Laser OFF.")
            self._apply_laser_chrome(False)

    def _sweep_read_frames(self) -> list[tuple[int, np.ndarray]]:
        frames: list[tuple[int, np.ndarray]] = []
        for index, camera in enumerate(self._cameras):
            frame = self._latest_frames[index]
            if frame is not None and camera.is_open:
                frames.append((camera.sensor_id, frame.copy()))
        return frames

    def _clamp_target(self, gx: float, gy: float) -> tuple[float, float]:
        gx, gy = clamp_soft(gx, gy, soft_max=SOFT_MAX)
        if self._fov_bounds is not None:
            gx, gy = self._fov_bounds.clamp(gx, gy)
        return gx, gy

    def _go_galvo_position(self) -> None:
        if self._motion_busy():
            self._sweep_status.set("Stop FOV / train / circle first.")
            return
        if self._galvo_gx_entry is None or self._galvo_gy_entry is None:
            return
        try:
            gx = float(self._galvo_gx_entry.get().strip())
            gy = float(self._galvo_gy_entry.get().strip())
        except ValueError:
            self._sweep_status.set("gx/gy must be numbers.")
            return

        gx, gy = self._clamp_target(gx, gy)
        self._galvo_gx_entry.delete(0, tk.END)
        self._galvo_gx_entry.insert(0, f"{gx:.3f}")
        self._galvo_gy_entry.delete(0, tk.END)
        self._galvo_gy_entry.insert(0, f"{gy:.3f}")

        def on_pos(px: float, py: float) -> None:
            self.root.after(0, lambda: self._update_galvo_display(px, py))

        def run() -> None:
            try:
                slew = getattr(self._galvo, "slew_to")
                slew(gx, gy, on_position=on_pos)
            except Exception as exc:
                err = f"Move failed: {exc}"
                self.root.after(0, lambda m=err: self._sweep_status.set(m))
            else:
                self.root.after(
                    0,
                    lambda: self._sweep_status.set(f"Moved to gx={gx:+.3f} gy={gy:+.3f}"),
                )

        threading.Thread(target=run, name="galvo-slew", daemon=True).start()

    def _center_galvo(self) -> None:
        if self._galvo_gx_entry is not None:
            self._galvo_gx_entry.delete(0, tk.END)
            self._galvo_gx_entry.insert(0, "0.0")
        if self._galvo_gy_entry is not None:
            self._galvo_gy_entry.delete(0, tk.END)
            self._galvo_gy_entry.insert(0, "0.0")
        self._go_galvo_position()

    def _set_pattern_buttons(self, *, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        if self._circle_start_btn is not None:
            self._circle_start_btn.config(state=state)
        if self._range_start_btn is not None:
            self._range_start_btn.config(state=state)
        if self._aim_center_btn is not None:
            self._aim_center_btn.config(state=state)
        if self._aim_box_btn is not None:
            self._aim_box_btn.config(state=state)
        if self._aim_red_btn is not None:
            self._aim_red_btn.config(state=state)
        if enabled and self._verify_start_btn is not None:
            if not (
                self._verify_thread is not None and self._verify_thread.is_alive()
            ):
                self._verify_start_btn.config(state=tk.NORMAL)
        elif not enabled and self._verify_start_btn is not None:
            self._verify_start_btn.config(state=tk.DISABLED)

    def _on_fov_progress(self, progress: FovProbeProgress) -> None:
        def update() -> None:
            self._update_galvo_display(progress.gx, progress.gy)
            flag = "both" if progress.both_visible else "miss"
            phase = progress.phase or "probe"
            eta = "—"
            if progress.index > 0 and progress.elapsed_s > 0.25:
                rate = progress.index / progress.elapsed_s
                remain = max(0.0, (progress.total - progress.index) / rate) if rate > 0 else None
                eta = self._format_eta(remain)
            self._sweep_status.set(
                f"FOV {progress.index}/{progress.total} [{phase}] ETA {eta} — "
                f"gx={progress.gx:+.3f} gy={progress.gy:+.3f} — {flag}"
            )

        self.root.after(0, update)

    def _ensure_range_cm_ready(self, status_var: tk.StringVar) -> bool:
        """Commit custom cm if needed; False when custom entry is invalid."""
        if self._range_mode.get() != RANGE_MODE_CUSTOM:
            return True
        parsed = self._parse_custom_range_cm()
        if parsed is None:
            status_var.set(
                f"Enter a distance between {CUSTOM_RANGE_CM_MIN} and "
                f"{CUSTOM_RANGE_CM_MAX} cm (Custom mode)."
            )
            return False
        self._custom_range_cm.set(str(parsed))
        if self._custom_range_entry is not None:
            try:
                self._custom_range_entry.delete(0, tk.END)
                self._custom_range_entry.insert(0, str(parsed))
            except tk.TclError:
                pass
        self._save_prefs()
        self._update_train_button_label()
        return True

    def _start_fov_detect(self) -> None:
        if self._fov_thread is not None and self._fov_thread.is_alive():
            return
        if self._motion_busy():
            self._sweep_status.set("Stop train / circle / probe first.")
            return
        if not self._ensure_range_cm_ready(self._sweep_status):
            return
        if not self._require_laser_armed(self._sweep_status):
            return

        self._fov_stop.clear()
        self._fov_t0 = time.monotonic()
        est = estimate_fov_probe_seconds()
        self._sweep_status.set(
            f"FOV detect @ {self._selected_range_cm()} cm starting "
            f"(laser armed)… est. {self._format_eta(est)}"
        )
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.DISABLED)
        if self._fov_stop_btn is not None:
            self._fov_stop_btn.config(state=tk.NORMAL)
        self._set_pattern_buttons(enabled=False)
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.DISABLED)

        def run() -> None:
            try:
                bounds = probe_fov(
                    self._galvo,
                    self._sweep_read_frames,
                    stop_event=self._fov_stop,
                    on_progress=self._on_fov_progress,
                )
            except Exception as exc:
                err = f"FOV detect failed: {exc}"
                self.root.after(0, lambda m=err: self._sweep_status.set(m))
                self.root.after(
                    0,
                    lambda: self._set_fov_bounds(
                        self._fov_bounds, message="FOV detect failed."
                    ),
                )
            else:

                def done() -> None:
                    gx, gy = self._galvo.position()
                    self._update_galvo_display(gx, gy)
                    if self._fov_stop.is_set() and bounds is None:
                        self._sweep_status.set("FOV detect stopped.")
                        return
                    if bounds is None:
                        self._set_fov_bounds(
                            None,
                            message=(
                                "FOV: none found — center must be visible to both cameras, "
                                "then expand edges / corners. Switch to Laser mode."
                            ),
                        )
                        self._sweep_status.set(
                            "FOV detect failed — need both Cam 1 and Cam 2 on center, then edges."
                        )
                    else:
                        self._set_fov_bounds(bounds)
                        self._archive_fov_for_selected_range(bounds)
                        self._sweep_status.set(
                            f"FOV detect done @ {self._selected_range_cm()} cm — "
                            f"{bounds.format()} (saved {self._range_fov_path().name})"
                        )
                        self._refresh_multi_range_status()

                self.root.after(0, done)
            finally:
                self.root.after(0, self._fov_finished)

        self._fov_thread = threading.Thread(target=run, name="fov-detect", daemon=True)
        self._fov_thread.start()

    def _stop_fov_detect(self) -> None:
        self._fov_stop.set()
        self._sweep_status.set("Stopping FOV detect…")

    def _fov_finished(self) -> None:
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.NORMAL)
        if self._fov_stop_btn is not None:
            self._fov_stop_btn.config(state=tk.DISABLED)
        if not self._motion_busy():
            self._set_pattern_buttons(enabled=True)
        if self._train_start_btn is not None and not (
            self._train_thread is not None and self._train_thread.is_alive()
        ):
            self._train_start_btn.config(state=tk.NORMAL)
        if self._verify_start_btn is not None and not (
            self._verify_thread is not None and self._verify_thread.is_alive()
        ):
            self._verify_start_btn.config(state=tk.NORMAL)
        self._fov_thread = None
        self._fov_t0 = None
        self._refresh_phase1_next_step()

    def _parse_custom_range_cm(self) -> int | None:
        """Parse custom entry; None if invalid."""
        raw = ""
        if self._custom_range_entry is not None:
            try:
                raw = self._custom_range_entry.get().strip()
            except tk.TclError:
                raw = ""
        if not raw:
            raw = self._custom_range_cm.get().strip()
        try:
            cm = int(float(raw))
        except (TypeError, ValueError):
            return None
        if not (CUSTOM_RANGE_CM_MIN <= cm <= CUSTOM_RANGE_CM_MAX):
            return None
        return cm

    def _selected_range_cm(self) -> int:
        mode = RANGE_MODE_SET
        if getattr(self, "_range_mode", None) is not None:
            try:
                mode = self._range_mode.get()
            except tk.TclError:
                mode = RANGE_MODE_SET
        if mode == RANGE_MODE_CUSTOM:
            parsed = self._parse_custom_range_cm()
            if parsed is not None:
                return parsed
            try:
                fallback = int(float(self._custom_range_cm.get()))
                if CUSTOM_RANGE_CM_MIN <= fallback <= CUSTOM_RANGE_CM_MAX:
                    return fallback
            except (TypeError, ValueError, tk.TclError):
                pass
            return CUSTOM_RANGE_CM_DEFAULT
        try:
            cm = int(self._range_cm.get())
        except (AttributeError, TypeError, ValueError, tk.TclError):
            return MULTI_RANGE_CM[0]
        return cm if cm in MULTI_RANGE_CM else MULTI_RANGE_CM[0]

    def _range_tag(self, cm: int | None = None) -> str:
        return f"{self._selected_range_cm() if cm is None else cm}cm"

    def _range_sweep_dir(self, cm: int | None = None) -> Path:
        return SWEEP_ROOT / f"range_{self._range_tag(cm)}"

    def _range_model_path(self, cm: int | None = None) -> Path:
        return MODELS_DIR / f"range_{self._range_tag(cm)}.pt"

    def _range_fov_path(self, cm: int | None = None) -> Path:
        return DATA_ROOT / f"fov_bounds_{self._range_tag(cm)}.json"

    def _range_has_samples(self, cm: int) -> bool:
        return (self._range_sweep_dir(cm) / "samples.csv").is_file()

    def _update_train_button_label(self) -> None:
        if self._train_start_btn is None:
            return
        try:
            self._train_start_btn.config(
                text=f"Train MLP at {self._selected_range_cm()} cm"
            )
        except tk.TclError:
            pass

    def _on_custom_range_commit(self) -> None:
        if self._range_mode.get() != RANGE_MODE_CUSTOM:
            return
        parsed = self._parse_custom_range_cm()
        if parsed is None:
            self._train_status.set(
                f"Enter a distance between {CUSTOM_RANGE_CM_MIN} and "
                f"{CUSTOM_RANGE_CM_MAX} cm."
            )
            return
        self._custom_range_cm.set(str(parsed))
        if self._custom_range_entry is not None:
            try:
                self._custom_range_entry.delete(0, tk.END)
                self._custom_range_entry.insert(0, str(parsed))
            except tk.TclError:
                pass
        self._save_prefs()
        self._update_train_button_label()
        self._refresh_multi_range_status()
        self._train_status.set(
            f"Custom {parsed} cm — FOV detect, then Train MLP "
            f"(auto-saves range_{parsed}cm)."
        )

    def _on_range_mode_changed(self) -> None:
        self._sync_range_mode_widgets()
        self._save_prefs()
        self._update_train_button_label()
        self._refresh_multi_range_status()
        if self._range_mode.get() == RANGE_MODE_CUSTOM:
            self._on_custom_range_commit()
        else:
            self._on_range_cm_changed()

    def _sync_range_mode_widgets(self) -> None:
        custom = self._range_mode.get() == RANGE_MODE_CUSTOM
        entry_state = tk.NORMAL if custom else tk.DISABLED
        if self._custom_range_entry is not None:
            try:
                self._custom_range_entry.config(state=entry_state)
            except tk.TclError:
                pass
        for rb in self._set_range_radios:
            try:
                rb.config(state=tk.DISABLED if custom else tk.NORMAL)
            except tk.TclError:
                pass

    def _on_range_cm_changed(self) -> None:
        self._save_prefs()
        self._update_train_button_label()
        self._refresh_multi_range_status()
        self._train_status.set(
            f"Selected {self._selected_range_cm()} cm — "
            "FOV detect, then Train MLP (auto-saves range_XXcm)."
        )

    def _refresh_multi_range_status(self) -> None:
        mode = (
            self._range_mode.get()
            if getattr(self, "_range_mode", None) is not None
            else RANGE_MODE_SET
        )
        if mode == RANGE_MODE_CUSTOM:
            cm = self._selected_range_cm()
            tagged = self._range_has_samples(cm)
            mark = "✓" if tagged else "○"
            self._multi_range_status.set(
                f"Custom mode: {mark} {cm} cm tagged "
                f"(range_{cm}cm)  |  Merge is for set 20/25/30 only"
            )
            if self._merge_range_btn is not None:
                try:
                    self._merge_range_btn.config(state=tk.DISABLED)
                except tk.TclError:
                    pass
            return

        parts: list[str] = []
        ready = 0
        for cm in MULTI_RANGE_CM:
            ok = self._range_has_samples(cm)
            if ok:
                ready += 1
            mark = "✓" if ok else "○"
            parts.append(f"{mark} {cm} cm")
        merged = "✓ merged model" if MERGED_MODEL_PATH.is_file() else "○ not merged yet"
        self._multi_range_status.set(
            f"Saved: {' · '.join(parts)}  ({ready}/{len(MULTI_RANGE_CM)})  |  {merged}"
        )
        if self._merge_range_btn is not None:
            try:
                state = tk.NORMAL if ready == len(MULTI_RANGE_CM) else tk.DISABLED
                if self._motion_busy():
                    state = tk.DISABLED
                self._merge_range_btn.config(state=state)
            except tk.TclError:
                pass

    def _archive_fov_for_selected_range(self, bounds: FovBounds) -> None:
        """Copy FOV bounds to fov_bounds_XXcm.json for the selected distance."""
        try:
            bounds.save(self._range_fov_path())
        except OSError as exc:
            self._sweep_status.set(f"FOV saved, but tagged copy failed: {exc}")

    def _archive_train_for_selected_range(self, csv_path: Path) -> str:
        """Copy sweep + model into range_XXcm artifacts. Returns status suffix."""
        cm = self._selected_range_cm()
        dest = self._range_sweep_dir(cm)
        try:
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(csv_path.parent, dest)
            if MODEL_PATH.is_file():
                shutil.copy2(MODEL_PATH, self._range_model_path(cm))
            if TRAINING_SUMMARY_PATH.is_file():
                shutil.copy2(
                    TRAINING_SUMMARY_PATH,
                    MODELS_DIR / f"range_{self._range_tag(cm)}_summary.json",
                )
        except OSError as exc:
            return f" (tag archive failed: {exc})"
        return f" — archived {dest.name}/ + range_{self._range_tag(cm)}.pt"

    def _start_merge_multi_range(self) -> None:
        """Merge tagged 20/25/30 CSVs and train one 4→2 MLP."""
        if self._motion_busy():
            self._train_status.set("Stop FOV / train / verify / aim first.")
            return
        missing = [cm for cm in MULTI_RANGE_CM if not self._range_has_samples(cm)]
        if missing:
            self._train_status.set(
                "Need FOV→Train at every distance first. Missing: "
                + ", ".join(f"{cm} cm" for cm in missing)
            )
            self._refresh_multi_range_status()
            return

        csv_paths = [self._range_sweep_dir(cm) / "samples.csv" for cm in MULTI_RANGE_CM]
        tags = [self._range_tag(cm) for cm in MULTI_RANGE_CM]
        self._train_status.set("Merging 20/25/30 cm sweeps and training MLP…")
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.DISABLED)
        if self._merge_range_btn is not None:
            self._merge_range_btn.config(state=tk.DISABLED)
        if self._verify_start_btn is not None:
            self._verify_start_btn.config(state=tk.DISABLED)
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.DISABLED)
        self._set_pattern_buttons(enabled=False)

        def run() -> None:
            try:
                out_csv, meta = merge_csvs(
                    csv_paths, MERGED_RANGE_DIR, tags=tags
                )
                dataset = load_training_csv(out_csv)
                train_summary = train_model(
                    dataset,
                    config=TrainConfig(),
                    source="dashboard_merged_20_25_30",
                )
                if MODEL_PATH.is_file():
                    shutil.copy2(MODEL_PATH, MERGED_MODEL_PATH)

                def done() -> None:
                    self._reload_model()
                    self._verify_done_session = False
                    mae = train_summary.get("val_mae_total")
                    mae_txt = (
                        f", spatial_mae={mae:.6f}"
                        if isinstance(mae, (int, float))
                        else ""
                    )
                    self._train_status.set(
                        f"Merged 20/25/30 trained — "
                        f"usable={train_summary['usable_count']} "
                        f"val_loss={train_summary['final_val_loss']:.6f}{mae_txt}\n"
                        f"Model: {MERGED_MODEL_PATH.name}  CSV: {out_csv}"
                    )
                    self._refresh_multi_range_status()
                    self._refresh_phase1_next_step()

                self.root.after(0, done)
            except Exception as exc:
                err = f"Merge & train failed: {exc}"
                self.root.after(0, lambda m=err: self._train_status.set(m))
            finally:
                self.root.after(0, self._train_finished)

        self._train_thread = threading.Thread(
            target=run, name="merge-multi-range", daemon=True
        )
        self._train_thread.start()

    def _on_sweep_progress(self, progress: SweepProgress) -> None:
        def update() -> None:
            self._update_galvo_display(progress.gx, progress.gy)
            det = (
                "both cams"
                if progress.detected_cam0 and progress.detected_cam1
                else "partial/none"
            )
            eta = "—"
            t0 = self._train_t0
            if t0 is not None and progress.index > 0:
                elapsed = time.monotonic() - t0
                if elapsed > 0.25:
                    rate = progress.index / elapsed
                    remain_grid = (
                        max(0.0, (progress.total - progress.index) / rate) if rate > 0 else 0.0
                    )
                    # Remaining includes MLP train after the sweep.
                    train_tail = max(8.0, self._train_eta_s * 0.3)
                    eta = self._format_eta(remain_grid + train_tail)
            self._train_status.set(
                f"Grid {progress.index}/{progress.total} ETA {eta} — "
                f"gx={progress.gx:+.3f} gy={progress.gy:+.3f} — {det}"
            )

        self.root.after(0, update)

    def _start_train_at_range(self) -> None:
        if self._train_thread is not None and self._train_thread.is_alive():
            return
        if self._fov_bounds is None:
            self._train_status.set("Run FOV detect first so we know the training grid.")
            return
        if self._motion_busy():
            self._train_status.set("Stop FOV / circle / probe first.")
            return
        if not self._ensure_range_cm_ready(self._train_status):
            return
        if not self._require_laser_armed(self._train_status):
            return

        bounds = self._fov_bounds
        self._train_stop.clear()

        self._train_t0 = time.monotonic()
        self._train_eta_s = estimate_train_at_range_seconds()
        cm = self._selected_range_cm()
        self._train_status.set(
            f"Training @ {cm} cm grid sweep starting… "
            f"est. {self._format_eta(self._train_eta_s)}"
        )
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.DISABLED)
        if self._train_stop_btn is not None:
            self._train_stop_btn.config(state=tk.NORMAL)
        if self._verify_start_btn is not None:
            self._verify_start_btn.config(state=tk.DISABLED)
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.DISABLED)
        self._set_pattern_buttons(enabled=False)

        config = bounds.to_sweep_config(
            steps_x=DEFAULT_TRAIN_STEPS,
            steps_y=DEFAULT_TRAIN_STEPS,
        )
        galvo_mode = "helios" if self._galvo_live else "mock"

        def run() -> None:
            try:
                runner = SweepRunner(
                    config,
                    self._galvo,
                    self._sweep_read_frames,
                    session_tag="train_range",
                    galvo_mode=galvo_mode,
                    on_progress=self._on_sweep_progress,
                    stop_event=self._train_stop,
                )
                summary = runner.run()
                if self._train_stop.is_set():
                    self.root.after(
                        0,
                        lambda: self._train_status.set(
                            f"Stopped — {summary.get('fully_detected_count', 0)} "
                            f"fully detected. CSV: {summary.get('csv', '')}"
                        ),
                    )
                    return

                csv_path = Path(summary["csv"])
                usable = int(summary.get("fully_detected_count", 0))
                if usable < 4:
                    self.root.after(
                        0,
                        lambda: self._train_status.set(
                            f"Not enough fully-detected samples ({usable}). "
                            f"CSV: {csv_path}"
                        ),
                    )
                    return

                train_tail = max(8.0, self._train_eta_s * 0.3)
                self.root.after(
                    0,
                    lambda: self._train_status.set(
                        f"Sweep done ({usable} samples) — training MLP… "
                        f"ETA {self._format_eta(train_tail)}"
                    ),
                )
                dataset = load_training_csv(csv_path)
                train_summary = train_model(
                    dataset,
                    config=TrainConfig(),
                    source="dashboard_fov",
                )

                def done() -> None:
                    self._reload_model()
                    self._verify_done_session = False
                    archive_msg = self._archive_train_for_selected_range(csv_path)
                    mae = train_summary.get("val_mae_total")
                    mae_txt = (
                        f", spatial_mae={mae:.6f}"
                        if isinstance(mae, (int, float))
                        else ""
                    )
                    mode = train_summary.get("val_mode_used", "?")
                    arch = train_summary.get("architecture") or {}
                    arch_txt = (
                        f" MLP {arch.get('num_hidden')}×{arch.get('hidden_size')}"
                        if arch
                        else ""
                    )
                    self._train_status.set(
                        f"Trained @ {self._selected_range_cm()} cm{arch_txt} — "
                        f"val_loss={train_summary['final_val_loss']:.6f}"
                        f"{mae_txt} ({mode}), usable={train_summary['usable_count']}"
                        f"{archive_msg}\n"
                        f"CSV: {csv_path}"
                    )
                    self._refresh_multi_range_status()
                    self._refresh_phase1_next_step()

                self.root.after(0, done)
            except Exception as exc:
                err = f"Train failed: {exc}"
                self.root.after(0, lambda m=err: self._train_status.set(m))
            finally:
                self.root.after(0, self._train_finished)

        self._train_thread = threading.Thread(
            target=run, name="train-at-range", daemon=True
        )
        self._train_thread.start()

    def _stop_train_at_range(self) -> None:
        self._train_stop.set()
        self._train_status.set("Stopping after current grid point…")

    def _train_finished(self) -> None:
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.NORMAL)
        if self._train_stop_btn is not None:
            self._train_stop_btn.config(state=tk.DISABLED)
        if self._verify_start_btn is not None and not (
            self._verify_thread is not None and self._verify_thread.is_alive()
        ):
            self._verify_start_btn.config(state=tk.NORMAL)
        if self._fov_start_btn is not None and not (
            self._fov_thread is not None and self._fov_thread.is_alive()
        ):
            self._fov_start_btn.config(state=tk.NORMAL)
        if not self._motion_busy():
            self._set_pattern_buttons(enabled=True)
        gx, gy = self._galvo.position()
        self._update_galvo_display(gx, gy)
        self._train_thread = None
        self._train_t0 = None
        self._refresh_phase1_next_step()
        self._refresh_multi_range_status()

    def _resolve_verify_csv(self) -> Path | None:
        """Prefer training_summary csv_path; else newest non-synthetic samples.csv."""
        summary = self._training_summary or self._load_training_summary()
        if summary:
            csv_raw = summary.get("csv_path")
            if isinstance(csv_raw, str) and csv_raw.strip():
                candidate = Path(csv_raw)
                if candidate.is_file():
                    return candidate
        if not SWEEP_ROOT.is_dir():
            return None
        candidates = [
            path
            for path in SWEEP_ROOT.glob("**/samples.csv")
            if "_synthetic" not in path.parts
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def _verify_read_frames(self) -> dict[int, np.ndarray]:
        """Fresh parallel capture for closed-loop verify (same cameras as train UI)."""
        open_cams = [cam for cam in self._cameras if cam.is_open]
        if not open_cams:
            # Fall back to latest UI frames (same as SweepRunner path).
            frames: dict[int, np.ndarray] = {}
            for index, camera in enumerate(self._cameras):
                frame = self._latest_frames[index]
                if frame is not None:
                    frames[camera.sensor_id] = frame.copy()
            return frames
        results = read_frames_parallel(open_cams)
        frames = {}
        for camera, (ok, frame, _captured_at) in zip(open_cams, results):
            if ok and frame is not None:
                frames[camera.sensor_id] = frame
                # Keep UI cache warm.
                if camera.sensor_id in (0, 1):
                    self._latest_frames[camera.sensor_id] = frame
        return frames

    def _start_verify_laser_samples(self) -> None:
        if self._verify_thread is not None and self._verify_thread.is_alive():
            return
        if self._motion_busy():
            self._set_runtime_status("Stop FOV / train / circle / aim first.")
            return
        if not self._require_laser_armed(self._train_status):
            self._track_status.set(self._train_status.get())
            return

        csv_path = self._resolve_verify_csv()
        if csv_path is None:
            self._set_runtime_status("No samples.csv found (train FOV first).")
            return

        try:
            dataset = load_training_csv(csv_path)
        except Exception as exc:
            self._set_runtime_status(f"Verify CSV load failed: {exc}")
            return

        if dataset.usable_count < 1:
            self._set_runtime_status("CSV has no fully-detected rows.")
            return

        sample_n = min(5, dataset.usable_count)
        rng = random.Random(42)
        pick = rng.sample(range(dataset.usable_count), sample_n)

        self._verify_stop.clear()
        self._set_runtime_status(
            f"Verify laser samples — {sample_n} of {dataset.usable_count} "
            f"from {csv_path.name}…"
        )
        if self._verify_start_btn is not None:
            self._verify_start_btn.config(state=tk.DISABLED)
        if self._verify_stop_btn is not None:
            self._verify_stop_btn.config(state=tk.NORMAL)
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.DISABLED)
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.DISABLED)
        self._set_pattern_buttons(enabled=False)

        settle_s = 0.08
        capture_delay_s = 0.10

        def run() -> None:
            err0_list: list[float] = []
            err1_list: list[float] = []
            errg_list: list[float] = []
            try:
                slew = getattr(self._galvo, "slew_to", None)
                for step, row_i in enumerate(pick, start=1):
                    if self._verify_stop.is_set():
                        break
                    x1, y1, x2, y2 = (float(v) for v in dataset.features[row_i])
                    gx_true, gy_true = (float(v) for v in dataset.targets[row_i])
                    stereo_xy = (x1, y1, x2, y2)
                    gx_pred, gy_pred = self._mlp_map_point(stereo_xy)

                    self.root.after(
                        0,
                        lambda s=step, n=sample_n, gx=gx_pred, gy=gy_pred: self._set_runtime_status(
                            f"Verify {s}/{n} — slewing to gx={gx:+.3f} gy={gy:+.3f}…"
                        ),
                    )

                    if callable(slew):
                        slew(gx_pred, gy_pred, stop_event=self._verify_stop)
                    else:
                        self._galvo.set_position(gx_pred, gy_pred)
                    if self._verify_stop.is_set():
                        break

                    time.sleep(settle_s)
                    frames = self._verify_read_frames()
                    if capture_delay_s > 0:
                        time.sleep(capture_delay_s)
                        frames = self._verify_read_frames()

                    frame0 = frames.get(0)
                    frame1 = frames.get(1)
                    if frame0 is None or frame1 is None:
                        self.root.after(
                            0,
                            lambda s=step, n=sample_n: self._set_runtime_status(
                                f"Verify {s}/{n} — missing camera frames"
                            ),
                        )
                        continue

                    dot0 = detect_laser(frame0)
                    dot1 = detect_laser(frame1)
                    if dot0 is None or dot1 is None:
                        miss = []
                        if dot0 is None:
                            miss.append("Cam 1")
                        if dot1 is None:
                            miss.append("Cam 2")
                        self.root.after(
                            0,
                            lambda s=step, n=sample_n, m=",".join(miss): self._set_runtime_status(
                                f"Verify {s}/{n} — no laser on {m}"
                            ),
                        )
                        continue

                    h0, w0 = frame0.shape[:2]
                    h1, w1 = frame1.shape[:2]
                    # Match phase1/sweep._normalize (divide by width-1 / height-1).
                    nx0 = dot0.cx / float(max(w0 - 1, 1))
                    ny0 = dot0.cy / float(max(h0 - 1, 1))
                    nx1 = dot1.cx / float(max(w1 - 1, 1))
                    ny1 = dot1.cy / float(max(h1 - 1, 1))
                    d0 = math.hypot(nx0 - x1, ny0 - y1)
                    d1 = math.hypot(nx1 - x2, ny1 - y2)
                    dg = 0.5 * (abs(gx_pred - gx_true) + abs(gy_pred - gy_true))
                    err0_list.append(d0)
                    err1_list.append(d1)
                    errg_list.append(dg)

                    self.root.after(
                        0,
                        lambda s=step, n=sample_n, a=d0, b=d1, g=dg: self._set_runtime_status(
                            f"Verify {s}/{n} — pixel error Cam 1={a:.4f} Cam 2={b:.4f} | galvo={g:.4f}"
                        ),
                    )
                    self.root.after(0, lambda gx=gx_pred, gy=gy_pred: self._update_galvo_display(gx, gy))

                if self._verify_stop.is_set():
                    msg = "Verify laser samples stopped."
                    if err0_list:
                        msg += (
                            f" Partial mean pixel error Cam 1={sum(err0_list)/len(err0_list):.4f} "
                            f"Cam 2={sum(err1_list)/len(err1_list):.4f} | "
                            f"mean galvo={sum(errg_list)/len(errg_list):.4f}"
                        )
                    self.root.after(0, lambda m=msg: self._set_runtime_status(m))
                elif not err0_list:
                    self.root.after(
                        0,
                        lambda: self._set_runtime_status(
                            "Verify done — no successful re-detections."
                        ),
                    )
                else:
                    mean0 = sum(err0_list) / len(err0_list)
                    mean1 = sum(err1_list) / len(err1_list)
                    meang = sum(errg_list) / len(errg_list)
                    self._verify_done_session = True
                    self.root.after(
                        0,
                        lambda: self._set_runtime_status(
                            f"Verify done ({len(err0_list)}/{sample_n}) — "
                            f"mean pixel error Cam 1={mean0:.4f} Cam 2={mean1:.4f} | "
                            f"mean galvo={meang:.4f}"
                        ),
                    )
            except Exception as exc:
                err = f"Verify failed: {exc}"
                self.root.after(0, lambda m=err: self._set_runtime_status(m))
            finally:
                self.root.after(0, self._verify_finished)

        self._verify_thread = threading.Thread(
            target=run, name="verify-laser-samples", daemon=True
        )
        self._verify_thread.start()

    def _stop_verify_laser_samples(self) -> None:
        self._verify_stop.set()
        self._set_runtime_status("Stopping verify after current point…")

    def _verify_finished(self) -> None:
        if self._verify_start_btn is not None:
            self._verify_start_btn.config(state=tk.NORMAL)
        if self._verify_stop_btn is not None:
            self._verify_stop_btn.config(state=tk.DISABLED)
        if self._train_start_btn is not None and not (
            self._train_thread is not None and self._train_thread.is_alive()
        ):
            self._train_start_btn.config(state=tk.NORMAL)
        if self._fov_start_btn is not None and not (
            self._fov_thread is not None and self._fov_thread.is_alive()
        ):
            self._fov_start_btn.config(state=tk.NORMAL)
        if not self._motion_busy():
            self._set_pattern_buttons(enabled=True)
        gx, gy = self._galvo.position()
        self._update_galvo_display(gx, gy)
        self._verify_thread = None
        self._refresh_phase1_next_step()

    def _start_circle(self) -> None:
        self._start_pattern("circle")

    def _start_max_range(self) -> None:
        self._start_pattern("soft_box")

    def _start_pattern(self, kind: str) -> None:
        if self._circle_thread is not None and self._circle_thread.is_alive():
            return
        if self._motion_busy():
            self._sweep_status.set("Stop FOV / train / probe first.")
            return

        # Offer arm for a visible beam; Cancel / failure still runs blanked.
        self._offer_laser_arm(self._sweep_status)

        self._circle_stop.clear()
        laser_on = self._laser_is_armed()
        if kind == "soft_box":
            self._sweep_status.set(
                f"Tracing max range ±{SOFT_BOX_HALF:.2f} "
                + ("(laser armed; OFF kills beam)…" if laser_on else "(laser blanked)…")
            )
        else:
            self._sweep_status.set(
                "Drawing circle (laser armed; OFF kills beam)…"
                if laser_on
                else "Drawing circle (laser blanked)…"
            )
        self._set_pattern_buttons(enabled=False)
        if self._circle_stop_btn is not None:
            self._circle_stop_btn.config(state=tk.NORMAL)
        if self._fov_start_btn is not None:
            self._fov_start_btn.config(state=tk.DISABLED)
        if self._train_start_btn is not None:
            self._train_start_btn.config(state=tk.DISABLED)

        def on_pos(gx: float, gy: float) -> None:
            self.root.after(0, lambda: self._update_galvo_display(gx, gy))

        def run() -> None:
            try:
                if kind == "soft_box":
                    draw = getattr(self._galvo, "draw_soft_box")
                    draw(
                        half=SOFT_BOX_HALF,
                        duration_s=10.0,
                        loops=2,
                        stop_event=self._circle_stop,
                        on_position=on_pos,
                    )
                else:
                    draw = getattr(self._galvo, "draw_circle")
                    draw(
                        radius=0.85,
                        duration_s=8.0,
                        stop_event=self._circle_stop,
                        on_position=on_pos,
                    )
            except Exception as exc:
                label = "Max range" if kind == "soft_box" else "Circle"
                err = f"{label} failed: {exc}"
                self.root.after(0, lambda m=err: self._sweep_status.set(m))
            else:
                stopped = self._circle_stop.is_set()
                if kind == "soft_box":
                    msg = (
                        "Max range stopped — centered."
                        if stopped
                        else "Max range done — centered. Nudge the rig so the square fills the scene."
                    )
                else:
                    msg = "Circle stopped — centered." if stopped else "Circle done — centered."
                self.root.after(0, lambda: self._sweep_status.set(msg))
            finally:
                self.root.after(0, self._circle_finished)

        name = "dashboard-soft-box" if kind == "soft_box" else "dashboard-circle"
        self._circle_thread = threading.Thread(target=run, name=name, daemon=True)
        self._circle_thread.start()

    def _stop_circle(self) -> None:
        self._circle_stop.set()
        self._sweep_status.set("Stopping pattern…")

    def _circle_finished(self) -> None:
        self._set_pattern_buttons(enabled=True)
        if self._circle_stop_btn is not None:
            self._circle_stop_btn.config(state=tk.DISABLED)
        if self._fov_start_btn is not None and not (
            self._fov_thread is not None and self._fov_thread.is_alive()
        ):
            self._fov_start_btn.config(state=tk.NORMAL)
        if self._train_start_btn is not None and not (
            self._train_thread is not None and self._train_thread.is_alive()
        ):
            self._train_start_btn.config(state=tk.NORMAL)
        gx, gy = self._galvo.position()
        self._update_galvo_display(gx, gy)
        self._circle_thread = None

    def _build_capture_panel(self, parent: tk.Widget) -> None:
        panel = _panel(parent, "Capture")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        form = tk.Frame(content, bg=content["bg"])
        form.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            form, text="Distance (cm):", bg=content["bg"], fg=UI.TEXT, font=UI.FONT_SM, anchor="w"
        ).grid(row=0, column=0, sticky="w", pady=2)
        self._distance_entry = _styled_entry(form, width=10)
        self._distance_entry.insert(0, "180")
        self._distance_entry.grid(row=0, column=1, sticky="w", padx=(6, 0), pady=2)

        tk.Label(
            form, text="Notes:", bg=content["bg"], fg=UI.TEXT, font=UI.FONT_SM, anchor="w"
        ).grid(row=1, column=0, sticky="nw", pady=2)
        self._notes_entry = _styled_entry(form, width=28)
        self._notes_entry.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=2)
        form.columnconfigure(1, weight=1)

        tk.Label(
            content,
            text="Red cross = your mark. Yellow box = detector.\n"
            "Click a camera feed to mark where the laser actually is.",
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(0, 8))

        button_row = tk.Frame(content, bg=content["bg"])
        button_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(button_row, text="Capture", command=self._capture_frames).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(button_row, text="Clear marks", command=self._clear_marks).pack(side=tk.LEFT)

        tk.Label(
            content,
            textvariable=self._capture_status,
            fg=UI.SUCCESS,
            bg=content["bg"],
            font=UI.FONT_SM,
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        ).pack(fill=tk.X)

    def _build_latency_panel(self, parent: tk.Widget) -> None:
        panel = _panel(parent, "Latency")
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        intro = tk.Label(
            content,
            text="Smoothed stage timings (EMA α=0.25). Cam latency chips show capture→display on each feed.",
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_ITALIC,
            justify=tk.LEFT,
            wraplength=180,
            anchor="w",
        )
        intro.pack(fill=tk.X, pady=(0, 10))
        _bind_wraplength(intro, pad=20)

        for stage_key, title, hint in LATENCY_STAGES:
            chip = tk.Frame(content, bg=UI.SURFACE_MUTED, padx=12, pady=10)
            chip.pack(fill=tk.X, pady=(0, 8))
            top = tk.Frame(chip, bg=UI.SURFACE_MUTED)
            top.pack(fill=tk.X)
            tk.Label(
                top,
                text=title,
                bg=UI.SURFACE_MUTED,
                fg=UI.TEXT,
                font=UI.FONT_TITLE,
                anchor="w",
            ).pack(side=tk.LEFT)
            value = tk.Label(
                top,
                text="—",
                fg=UI.TEXT_MUTED,
                bg=UI.SURFACE_MUTED,
                font=UI.FONT_MONO,
                anchor="e",
            )
            value.pack(side=tk.RIGHT)
            self._stage_latency_labels[stage_key] = value
            hint_lbl = tk.Label(
                chip,
                text=hint,
                fg=UI.TEXT_DIM,
                bg=UI.SURFACE_MUTED,
                font=UI.FONT_XS,
                anchor="w",
                justify=tk.LEFT,
                wraplength=160,
            )
            hint_lbl.pack(fill=tk.X, pady=(6, 0))
            _bind_wraplength(hint_lbl, pad=16)

        for stage_key, ema in self._stage_latency_ema.items():
            if ema is not None:
                self._refresh_stage_latency_label(stage_key, ema)

    def _refresh_stage_latency_label(self, stage_key: str, ema_ms: float) -> None:
        label = self._stage_latency_labels.get(stage_key)
        if label is None:
            return
        try:
            label.config(text=f"{ema_ms:.1f} ms", fg=self._latency_color(ema_ms))
        except tk.TclError:
            pass

    def _record_stage_latency(self, stage_key: str, ms: float) -> None:
        prev = self._stage_latency_ema[stage_key]
        ema = ms if prev is None else prev * (1 - LATENCY_EMA_ALPHA) + ms * LATENCY_EMA_ALPHA
        self._stage_latency_ema[stage_key] = ema
        # Aim / detect threads must not touch Tk widgets directly (deadlocks).
        if threading.current_thread() is threading.main_thread():
            self._refresh_stage_latency_label(stage_key, ema)
        else:
            self.root.after(
                0, lambda k=stage_key, e=ema: self._refresh_stage_latency_label(k, e)
            )

    def _set_stage_latency_idle(self, stage_key: str, *, reason: str = "") -> None:
        label = self._stage_latency_labels.get(stage_key)
        if label is None:
            return
        ema = self._stage_latency_ema[stage_key]
        if ema is not None:
            self._refresh_stage_latency_label(stage_key, ema)
            return
        suffix = f" ({reason})" if reason else ""
        label.config(text=f"—{suffix}", fg=UI.TEXT_MUTED)

    def _display_to_frame_coords(self, index: int, display_x: int, display_y: int) -> tuple[int, int]:
        frame = self._latest_frames[index]
        if frame is None:
            return display_x, display_y
        frame_h, frame_w = frame.shape[:2]
        display_w, display_h = CAMERA_DISPLAY_SIZE
        x = int(display_x * frame_w / display_w)
        y = int(display_y * frame_h / display_h)
        x = max(0, min(x, frame_w - 1))
        y = max(0, min(y, frame_h - 1))
        return x, y

    def _on_camera_click(self, index: int, event: tk.Event) -> None:
        if self._latest_frames[index] is None:
            return
        x, y = self._display_to_frame_coords(index, event.x, event.y)
        self._manual_marks[index] = ManualMark(x=x, y=y)
        self._capture_status.set(f"Marked Cam {index + 1} at ({x}, {y}) — ready to capture.")

    def _clear_marks(self) -> None:
        self._manual_marks = [None, None]
        self._capture_status.set("Marks cleared.")

    def _capture_frames(self) -> None:
        frames_to_save: list[tuple[int, np.ndarray]] = []
        for index, camera in enumerate(self._cameras):
            frame = self._latest_frames[index]
            if frame is None or not camera.is_open:
                continue
            frames_to_save.append((camera.sensor_id, frame.copy()))

        if not frames_to_save:
            self._capture_status.set("No camera frames available to capture.")
            return

        raw_distance = self._distance_entry.get().strip()
        distance_cm: float | None
        try:
            distance_cm = float(raw_distance) if raw_distance else None
        except ValueError:
            self._capture_status.set("Distance must be a number in centimeters.")
            return

        notes = self._notes_entry.get().strip()
        marks = {camera.sensor_id: self._manual_marks[index] for index, camera in enumerate(self._cameras)}

        try:
            out_dir = save_capture(
                frames=frames_to_save,
                distance_cm=distance_cm,
                notes=notes,
                detection_mode=self._detection_mode.get(),
                manual_marks=marks,
            )
        except OSError as exc:
            self._capture_status.set(f"Capture failed: {exc}")
            return

        self._capture_status.set(f"Saved to {out_dir}")

    def _set_detection_status_style(self, fg: str) -> None:
        if self._detection_status_label is not None:
            self._detection_status_label.config(fg=fg)

    def _on_detection_mode_changed(self) -> None:
        mode = self._detection_mode.get()
        self._detect_mode_snap = mode
        self._refresh_detection_mode_hint()
        if mode == DetectionMode.LASER.value:
            self._yolo = None
            self._yolo_error = None
            self._yolo_seq_fallback_noted = False
            self._detection_status.set("Laser — no model load")
            self._set_detection_status_style(UI.SUCCESS)
            self._refresh_engine_warning_label()
            self._publish_stereo_track(None)
            with self._detect_result_lock:
                self._detect_annotated = [None, None]
                self._detect_yolo_ms = None
            self._detect_wake.set()
            self._refresh_phase2_next_step()
            return

        if mode != DetectionMode.STEREO.value:
            self._publish_stereo_track(None)

        if mode == DetectionMode.STEREO.value:
            self._detection_status.set("Stereo — loading YOLO…")
            self._set_detection_status_style(UI.WARNING)

        self._ensure_yolo()
        self._detect_wake.set()
        self._refresh_phase2_next_step()

    def _ensure_yolo(self) -> bool:
        if self._yolo is not None:
            return True
        if self._yolo_error is not None:
            return False
        try:
            self._detection_status.set("Loading YOLO engine…")
            self._set_detection_status_style(UI.WARNING)
            self.root.update_idletasks()
            self._yolo = YoloDetector()
            self._yolo_seq_fallback_noted = False
            engine_warning = self._yolo.engine_warning
            # First TensorRT infer is slow — warm the engine before live aim.
            try:
                blank = np.zeros((720, 1280, 3), dtype=np.uint8)
                self._yolo.detect_frames([blank, blank])
            except Exception:
                pass
            self._yolo_error = None
            if engine_warning:
                self._detection_status.set(engine_warning)
                self._set_detection_status_style(UI.WARNING)
            else:
                self._detection_status.set("YOLO engine ready")
                self._set_detection_status_style(UI.SUCCESS)
            self._refresh_engine_warning_label()
            return True
        except Exception as exc:
            self._yolo = None
            self._yolo_error = str(exc)
            self._detection_status.set(f"YOLO load failed: {exc}")
            self._set_detection_status_style(UI.DANGER)
            return False

    def _blank_feed_photo(self) -> ImageTk.PhotoImage:
        if not hasattr(self, "_blank_feed_photo_ref"):
            image = Image.new("RGB", CAMERA_DISPLAY_SIZE, color=UI.FEED_BG)
            self._blank_feed_photo_ref = ImageTk.PhotoImage(image=image)
        return self._blank_feed_photo_ref

    def _live_aim_active(self) -> bool:
        return self._aim_thread is not None and self._aim_thread.is_alive()

    def _display_camera_frame(self, index: int, frame: np.ndarray) -> None:
        feed = self._camera_feeds[index]
        if feed is None:
            return

        mark = self._manual_marks[index]
        aim_pt = self._aim_mlp_pixels[index]
        if mark is not None or aim_pt is not None:
            frame = frame.copy()
        if mark is not None:
            cv2.drawMarker(frame, (mark.x, mark.y), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.circle(frame, (mark.x, mark.y), 20, (0, 0, 255), 1)
        if aim_pt is not None:
            ax, ay = aim_pt
            # Magenta = exact stereo box center last sent to the MLP.
            color = (255, 0, 255)
            cv2.drawMarker(frame, (ax, ay), color, cv2.MARKER_CROSS, 28, 2)
            cv2.circle(frame, (ax, ay), 14, color, 2)
            if index == 0:
                fields = "x1,y1"
                norm = (
                    f"{self._aim_mlp_norm[0]:.3f},{self._aim_mlp_norm[1]:.3f}"
                    if self._aim_mlp_norm is not None
                    else ""
                )
            else:
                fields = "x2,y2"
                norm = (
                    f"{self._aim_mlp_norm[2]:.3f},{self._aim_mlp_norm[3]:.3f}"
                    if self._aim_mlp_norm is not None
                    else ""
                )
            label = f"MLP {fields} {norm}".strip()
            tx, ty = ax + 12, max(24, ay - 12)
            cv2.putText(
                frame,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                1,
                cv2.LINE_AA,
            )

        # Live aim: cheap cv2 resize keeps the Tk thread free for stereo publishes.
        if self._live_aim_active():
            small = cv2.resize(frame, CAMERA_DISPLAY_SIZE, interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image = image.resize(CAMERA_DISPLAY_SIZE, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image=image)
        self._camera_photos[index] = photo

        feed.config(image=photo, text="", fg=UI.FEED_FG)
        feed.image = photo  # prevent GC

    def _on_camera_visibility_changed(self, index: int) -> None:
        self._camera_visible_snap[index] = bool(self._camera_visible[index].get())
        feed = self._camera_feeds[index]
        if feed is None:
            return
        if not self._camera_visible[index].get():
            blank = self._blank_feed_photo()
            feed.config(image=blank, text="Feed hidden", fg=UI.FEED_HIDDEN)
            feed.image = blank
            self._camera_photos[index] = None
            return

        feed.config(text="", fg=UI.FEED_FG)
        with self._detect_result_lock:
            annotated = self._detect_annotated[index]
        frame = annotated if annotated is not None else self._latest_frames[index]
        if frame is None:
            feed.config(image=self._blank_feed_photo(), text="Waiting for frame…", fg=UI.FEED_FG)
            return
        self._display_camera_frame(index, frame)

    def _build_cameras_panel(self, parent: tk.Widget) -> None:
        """Camera rail: both CSI feeds at fixed size (parent may scroll)."""
        panel = _panel(parent, "Camera Feeds")
        panel.pack(fill=tk.X, expand=False)
        content = panel._content

        self._build_detection_controls(content, show_status=True)

        feed_w, feed_h = CAMERA_DISPLAY_SIZE
        for index, title in ((0, "Cam 1"), (1, "Cam 2")):
            block = tk.Frame(content, bg=content["bg"])
            block.pack(fill=tk.X, expand=False, pady=(0 if index == 0 else 10, 0))

            controls = tk.Frame(block, bg=content["bg"])
            controls.pack(fill=tk.X, pady=(0, 4))
            tk.Label(
                controls,
                text=title,
                font=UI.FONT_SECTION,
                bg=content["bg"],
                fg=UI.TEXT,
                anchor="w",
            ).pack(side=tk.LEFT)
            ttk.Checkbutton(
                controls,
                text="Show",
                variable=self._camera_visible[index],
                command=lambda i=index: self._on_camera_visibility_changed(i),
            ).pack(side=tk.LEFT, padx=(10, 0))
            latency = tk.Label(
                controls,
                text="—",
                fg=UI.TEXT_MUTED,
                bg=content["bg"],
                font=UI.FONT_SM,
            )
            latency.pack(side=tk.RIGHT)

            # Fixed pixel box so feeds aren't compressed/clipped by layout.
            feed_halo = tk.Frame(block, bg=UI.BORDER, width=feed_w + 4, height=feed_h + 4)
            feed_halo.pack(anchor="w")
            feed_halo.pack_propagate(False)
            feed = tk.Label(
                feed_halo,
                bg=UI.FEED_BG,
                text="Opening camera…",
                fg=UI.FEED_FG,
                cursor="crosshair",
                font=UI.FONT_SM,
            )
            feed.pack(fill=tk.BOTH, expand=True)
            feed.bind("<Button-1>", lambda event, i=index: self._on_camera_click(i, event))

            status = tk.Label(block, text="", fg=UI.DANGER, bg=content["bg"], font=UI.FONT_XS)
            status.pack(fill=tk.X, pady=(4, 0))

            self._camera_feeds[index] = feed
            self._camera_statuses[index] = status
            self._camera_latency_labels[index] = latency

    def _build_camera_panel(
        self,
        parent: tk.Widget,
        *,
        index: int,
        title: str,
        sensor_id: int,
    ) -> None:
        """Legacy single-camera builder kept for compatibility; prefer combined rail."""
        del sensor_id
        panel = _panel(parent, title)
        panel.pack(fill=tk.BOTH, expand=True)
        content = panel._content

        controls = tk.Frame(content, bg=content["bg"])
        controls.pack(fill=tk.X, pady=(0, 6))

        ttk.Checkbutton(
            controls,
            text="Show feed",
            variable=self._camera_visible[index],
            command=lambda i=index: self._on_camera_visibility_changed(i),
        ).pack(side=tk.LEFT)

        latency = tk.Label(
            controls,
            text="Latency: —",
            fg=UI.TEXT_MUTED,
            bg=content["bg"],
            font=UI.FONT_SM,
        )
        latency.pack(side=tk.RIGHT)

        self._build_detection_controls(content, show_status=(index == 0))

        feed_frame = tk.Frame(content, bg=UI.BORDER, padx=2, pady=2)
        feed_frame.pack(fill=tk.BOTH, expand=True)
        feed = tk.Label(
            feed_frame,
            bg=UI.FEED_BG,
            text="Opening camera…",
            fg=UI.FEED_FG,
            cursor="crosshair",
            font=UI.FONT_SM,
        )
        feed.pack(fill=tk.BOTH, expand=True)
        feed.bind("<Button-1>", lambda event, i=index: self._on_camera_click(i, event))

        status = tk.Label(content, text="", fg=UI.DANGER, bg=content["bg"], font=UI.FONT_SM)
        status.pack(fill=tk.X, pady=(8, 0))

        self._camera_feeds[index] = feed
        self._camera_statuses[index] = status
        self._camera_latency_labels[index] = latency

    def _latency_color(self, latency_ms: float) -> str:
        if latency_ms < 100:
            return UI.SUCCESS
        if latency_ms < 250:
            return UI.WARNING
        if latency_ms < 750:
            return UI.ORANGE
        return UI.DANGER

    def _update_camera_latency_label(self, index: int, captured_at: float) -> None:
        label = self._camera_latency_labels[index]
        if label is None:
            return

        latency_ms = (time.monotonic() - captured_at) * 1000
        prev = self._camera_latency_ema[index]
        ema = latency_ms if prev is None else prev * (1 - LATENCY_EMA_ALPHA) + latency_ms * LATENCY_EMA_ALPHA
        self._camera_latency_ema[index] = ema
        label.config(text=f"Latency: {ema:.0f} ms", fg=self._latency_color(ema))

    def _clear_camera_latency_label(self, index: int) -> None:
        label = self._camera_latency_labels[index]
        if label is not None:
            label.config(text="Latency: —", fg=UI.TEXT_MUTED)
        self._camera_latency_ema[index] = None

    def _init_cameras(self) -> None:
        for index, camera in enumerate(self._cameras):
            feed = self._camera_feeds[index]
            status = self._camera_statuses[index]
            if feed is None or status is None:
                continue
            if camera.open():
                status.config(text=f"Cam {index + 1} open (sensor {camera.sensor_id})", fg=UI.SUCCESS)
            else:
                feed.config(
                    text=f"Cam {index + 1} unavailable\nCheck CSI cable",
                    fg=UI.TEXT_DIM,
                    image="",
                    compound=tk.CENTER,
                    justify=tk.CENTER,
                )
                status.config(text=camera.error or "Camera unavailable", fg=UI.DANGER)

        if any(camera.is_open for camera in self._cameras):
            self._start_detect_worker()
            self._schedule_frame_update()
        self._refresh_phase2_next_step()

    def _start_detect_worker(self) -> None:
        if self._detect_thread is not None and self._detect_thread.is_alive():
            return
        self._detect_stop.clear()
        self._detect_wake.set()
        self._detect_thread = threading.Thread(
            target=self._detect_worker_loop,
            name="yolo-detect-worker",
            daemon=True,
        )
        self._detect_thread.start()

    def _ensure_detect_worker(self) -> None:
        """Restart the detect worker if it exited (e.g. uncaught infer error)."""
        if self._detect_stop.is_set():
            return
        if self._detect_thread is not None and self._detect_thread.is_alive():
            return
        self._start_detect_worker()

    def _stop_detect_worker(self) -> None:
        self._detect_stop.set()
        self._detect_wake.set()
        thread = self._detect_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._detect_thread = None

    def _note_yolo_sequential_fallback(self) -> None:
        """Print sticky batch→sequential fallback once (status stays normal stereo text)."""
        if self._yolo_seq_fallback_noted:
            return
        self._yolo_seq_fallback_noted = True
        print(
            "YOLO batch=2 failed — using slower sequential infer. "
            "Re-export: python phase2/export_yolo_engine.py",
            flush=True,
        )

    def _detect_worker_loop(self) -> None:
        """Capture + YOLO/stereo off the Tk thread; publish track for live aim.

        Camera read and inference run on this worker's own cadence so live track
        is not gated by the UI paint timer. Tk only displays the latest result.
        """
        while not self._detect_stop.is_set():
            try:
                if self._detect_worker_idle:
                    self._detect_wake.wait(0.05)
                    self._detect_wake.clear()
                    continue

                mode_value = self._detect_mode_snap
                if mode_value == DetectionMode.LASER.value:
                    # Laser annotate stays on the Tk thread (captures there).
                    self._detect_wake.wait(0.05)
                    self._detect_wake.clear()
                    continue

                open_indices = [
                    index for index, camera in enumerate(self._cameras) if camera.is_open
                ]
                if not open_indices:
                    if self._detect_stop.wait(DETECT_IDLE_POLL_S):
                        break
                    continue

                t0 = time.perf_counter()
                results = read_frames_parallel(
                    [self._cameras[index] for index in open_indices]
                )
                self._record_stage_latency(
                    STAGE_CAMERA_READ, (time.perf_counter() - t0) * 1000
                )

                frames: list[np.ndarray | None] = [None, None]
                frame_times: list[float | None] = [None, None]
                for index, (ok, frame, captured_at) in zip(open_indices, results):
                    if not ok or frame is None:
                        continue
                    frames[index] = frame
                    frame_times[index] = captured_at

                with self._frames_lock:
                    for index, frame in enumerate(frames):
                        if frame is not None:
                            self._latest_frames[index] = frame
                            self._latest_frame_times[index] = frame_times[index]
                    self._frame_seq += 1
                    visible = list(self._camera_visible_snap)

                try:
                    mode = DetectionMode(mode_value)
                except ValueError:
                    continue

                # Skip box drawing while live aim runs — publish track ASAP.
                draw = not self._live_aim_active()
                annotated, yolo_ms, status_text, status_fg = self._infer_yolo_frames(
                    frames, mode, visible, frame_times, draw=draw
                )
                if self._yolo is not None and not self._yolo.batch_ok:
                    self._note_yolo_sequential_fallback()
                    if status_text and "sequential" not in status_text:
                        status_text = f"{status_text} | sequential YOLO"

                with self._detect_result_lock:
                    if draw:
                        self._detect_annotated = annotated
                    self._detect_yolo_ms = yolo_ms
                    if status_text:
                        self._detect_status_text = status_text
                        self._detect_status_fg = status_fg
                    self._detect_result_seq += 1
            except Exception as exc:
                # Keep publishing so live aim does not freeze on a one-shot failure.
                with self._detect_result_lock:
                    self._detect_status_text = f"Detect worker error: {exc}"
                    self._detect_status_fg = UI.DANGER
                    self._detect_result_seq += 1
                if self._detect_stop.wait(0.05):
                    break

    def _schedule_frame_update(self) -> None:
        generation = self._frame_update_generation

        def tick() -> None:
            if generation != self._frame_update_generation:
                return
            self._update_camera_frames()
            self.root.after(CAMERA_REFRESH_MS, tick)

        tick()

    def _update_camera_frames(self) -> None:
        """Tk display tick — YOLO/stereo capture lives on the detect worker."""
        open_indices = [index for index, camera in enumerate(self._cameras) if camera.is_open]
        if not open_indices:
            return

        self._ensure_detect_worker()

        mode = DetectionMode(self._detection_mode.get())
        self._camera_visible_snap = [
            bool(self._camera_visible[0].get()),
            bool(self._camera_visible[1].get()),
        ]
        self._detect_mode_snap = self._detection_mode.get()

        if self._detect_worker_idle:
            # Red-laser aim owns capture; show latest (+ red-lock overlay if any).
            with self._frames_lock:
                frames = list(self._latest_frames)
                frame_times = list(self._latest_frame_times)
            with self._detect_result_lock:
                annotated = list(self._detect_annotated)
            display_frames = [
                annotated[i] if annotated[i] is not None else frames[i] for i in range(2)
            ]
            capture_times = {
                i: t for i, t in enumerate(frame_times) if t is not None
            }
            self._set_stage_latency_idle(STAGE_YOLO_BATCH, reason="Red laser aim")
        elif mode in (DetectionMode.YOLO, DetectionMode.STEREO):
            # Display-only: worker owns capture + infer + stereo publish.
            self._detect_wake.set()
            with self._frames_lock:
                frames = list(self._latest_frames)
                frame_times = list(self._latest_frame_times)
            with self._detect_result_lock:
                annotated = list(self._detect_annotated)
                yolo_ms = self._detect_yolo_ms
                status_text = self._detect_status_text
                status_fg = self._detect_status_fg
                result_seq = self._detect_result_seq
            if result_seq != self._detect_applied_seq:
                self._detect_applied_seq = result_seq
                if status_text:
                    self._detection_status.set(status_text)
                    self._set_detection_status_style(status_fg)
                if yolo_ms is not None:
                    self._record_stage_latency(STAGE_YOLO_BATCH, yolo_ms)
            display_frames = [
                annotated[i] if annotated[i] is not None else frames[i] for i in range(2)
            ]
            capture_times = {
                i: t for i, t in enumerate(frame_times) if t is not None
            }
        else:
            frames = [None, None]
            capture_times: dict[int, float] = {}
            t0 = time.perf_counter()
            results = read_frames_parallel(
                [self._cameras[index] for index in open_indices]
            )
            self._record_stage_latency(
                STAGE_CAMERA_READ, (time.perf_counter() - t0) * 1000
            )
            for index, (ok, frame, captured_at) in zip(open_indices, results):
                if not ok or frame is None or captured_at is None:
                    status = self._camera_statuses[index]
                    if status is not None:
                        status.config(text="Frame read failed", fg=UI.DANGER)
                    self._clear_camera_latency_label(index)
                    continue
                frames[index] = frame
                capture_times[index] = captured_at
            with self._frames_lock:
                for index, frame in enumerate(frames):
                    if frame is not None:
                        self._latest_frames[index] = frame
                        self._latest_frame_times[index] = capture_times.get(index)
                self._frame_seq += 1
            annotated, _yolo_ms = self._annotate_frames(frames, mode)
            display_frames = annotated
            self._set_stage_latency_idle(STAGE_YOLO_BATCH, reason="Laser mode")

        for index, frame in enumerate(display_frames):
            if frame is None or not self._camera_visible[index].get():
                continue
            feed = self._camera_feeds[index]
            if feed is None:
                continue
            self._display_camera_frame(index, frame)

        for index, captured_at in capture_times.items():
            self._update_camera_latency_label(index, captured_at)

    def _infer_yolo_frames(
        self,
        frames: list[np.ndarray | None],
        mode: DetectionMode,
        visible: list[bool],
        frame_times: list[float | None] | None = None,
        *,
        draw: bool = True,
    ) -> tuple[list[np.ndarray | None], float | None, str, str]:
        """YOLO/stereo inference + optional draw. Safe for the detect worker (no Tk)."""
        out = list(frames)
        yolo = self._yolo
        if yolo is None:
            if mode == DetectionMode.STEREO:
                self._publish_stereo_track(None)
            return out, None, self._yolo_error or "YOLO engine not ready", UI.DANGER

        if mode == DetectionMode.STEREO:
            if frames[0] is None or frames[1] is None:
                self._publish_stereo_track(None)
                return out, None, "Stereo — need both Cam 1 and Cam 2 feeds", UI.WARNING

            stereo_frames = [frames[0], frames[1]]
            t0 = time.perf_counter()
            all_detections = yolo.detect_frames(stereo_frames)
            yolo_ms = (time.perf_counter() - t0) * 1000
            frame_h, frame_w = stereo_frames[0].shape[:2]
            result = match_stereo(
                all_detections[0],
                all_detections[1],
                frame_height=frame_h,
                frame_width=frame_w,
            )
            skew_bad = False
            skew_suffix = ""
            if frame_times is not None:
                cam_t0, cam_t1 = frame_times[0], frame_times[1]
                if cam_t0 is not None and cam_t1 is not None:
                    skew_ms = abs(cam_t0 - cam_t1) * 1000
                    if skew_ms > LIVE_MAX_STEREO_SKEW_MS:
                        skew_bad = True
                        skew_suffix = f" | capture skew {skew_ms:.0f} ms (cameras out of sync)"
            if result.matches and not skew_bad:
                people = [
                    (
                        all_detections[0][m.left_index],
                        all_detections[1][m.right_index],
                        frame_w,
                        frame_h,
                    )
                    for m in result.matches[:LIVE_STEREO_MAX_PAIRS]
                ]
                self._publish_stereo_track(people)
            else:
                self._publish_stereo_track(None)

            if draw:
                if visible[0] and frames[0] is not None:
                    out[0] = draw_stereo_frame(
                        frames[0], all_detections[0], result, is_left=True
                    )
                if visible[1] and frames[1] is not None:
                    out[1] = draw_stereo_frame(
                        frames[1], all_detections[1], result, is_left=False
                    )

            status = format_stereo_status(result)
            if skew_bad:
                status += skew_suffix
                fg = UI.WARNING
            elif result.matched_count:
                fg = UI.SUCCESS
            elif result.unmatched_left or result.unmatched_right:
                fg = UI.WARNING
            else:
                fg = UI.SUCCESS
            return out, yolo_ms, status, fg

        # Single-cam / dual YOLO mode (no stereo publish).
        valid_indices = [
            i for i, frame in enumerate(frames) if frame is not None and visible[i]
        ]
        if not valid_indices:
            return out, None, "", UI.SUCCESS

        valid_frames = [frames[i] for i in valid_indices]
        t0 = time.perf_counter()
        all_detections = yolo.detect_frames(valid_frames)
        yolo_ms = (time.perf_counter() - t0) * 1000
        count_by_cam = {0: 0, 1: 0}
        for idx, detections in zip(valid_indices, all_detections):
            count_by_cam[idx] = len(detections)
            if draw:
                out[idx] = draw_detections(frames[idx], detections)  # type: ignore[arg-type]
        status = (
            f"YOLO — Cam 1: {count_by_cam[0]} "
            f"{'person' if count_by_cam[0] == 1 else 'people'}, "
            f"Cam 2: {count_by_cam[1]} "
            f"{'person' if count_by_cam[1] == 1 else 'people'}"
        )
        return out, yolo_ms, status, UI.SUCCESS

    def _annotate_frames(
        self,
        frames: list[np.ndarray | None],
        mode: DetectionMode,
    ) -> tuple[list[np.ndarray | None], float | None]:
        """Laser-mode annotate on the Tk thread (YOLO/stereo use the detect worker)."""
        if mode in (DetectionMode.YOLO, DetectionMode.STEREO):
            visible = [
                bool(self._camera_visible[0].get()),
                bool(self._camera_visible[1].get()),
            ]
            if not self._ensure_yolo():
                if mode == DetectionMode.STEREO:
                    self._publish_stereo_track(None)
                return frames, None
            annotated, yolo_ms, status_text, status_fg = self._infer_yolo_frames(
                frames, mode, visible
            )
            if status_text:
                self._detection_status.set(status_text)
                self._set_detection_status_style(status_fg)
            return annotated, yolo_ms

        valid_indices = [
            i for i, frame in enumerate(frames) if frame is not None and self._camera_visible[i].get()
        ]
        if not valid_indices:
            return frames, None

        laser_counts = [0, 0]
        out = list(frames)
        for index in valid_indices:
            dot = detect_laser(frames[index])  # type: ignore[arg-type]
            if dot is not None:
                out[index] = draw_laser_dot(frames[index], dot)  # type: ignore[arg-type]
                laser_counts[index] = 1

        found = sum(laser_counts)
        if found:
            cams = [f"Cam {i + 1}" for i, n in enumerate(laser_counts) if n]
            self._detection_status.set(f"Laser — dot on {', '.join(cams)}")
            self._set_detection_status_style(UI.SUCCESS)
        else:
            self._detection_status.set("Laser — no dot found")
            self._set_detection_status_style(UI.WARNING)
        return out, None

    def _on_close(self) -> None:
        self._frame_update_generation += 1
        self._stop_detect_worker()
        self._fov_stop.set()
        self._train_stop.set()
        self._verify_stop.set()
        self._circle_stop.set()
        self._aim_stop.set()
        try:
            setter = getattr(self._galvo, "set_laser", None)
            if setter is not None:
                setter(False)
        except Exception:
            pass
        if self._fov_thread is not None and self._fov_thread.is_alive():
            self._fov_thread.join(timeout=5.0)
        if self._train_thread is not None and self._train_thread.is_alive():
            self._train_thread.join(timeout=30.0)
        if self._verify_thread is not None and self._verify_thread.is_alive():
            self._verify_thread.join(timeout=30.0)
        if self._circle_thread is not None and self._circle_thread.is_alive():
            self._circle_thread.join(timeout=5.0)
        if self._aim_thread is not None and self._aim_thread.is_alive():
            self._aim_thread.join(timeout=5.0)
        self._galvo.close()
        for camera in self._cameras:
            camera.release()
        self._yolo = None
        self.root.destroy()

    def _fill_mlp_entries(self, values: tuple[float, float, float, float]) -> None:
        if not getattr(self, "entries", None):
            return
        for label, value in zip(("x1", "y1", "x2", "y2"), values):
            entry = self.entries.get(label)
            if entry is None:
                continue
            entry.delete(0, tk.END)
            entry.insert(0, f"{value:.4f}")

    def _set_aim_mlp_overlay(
        self,
        cam0_det: Detection,
        cam1_det: Detection,
        stereo_xy: tuple[float, float, float, float],
    ) -> None:
        """Remember the exact box centers fed into the MLP for camera overlays."""
        cx0 = int(round((cam0_det.x1 + cam0_det.x2) / 2.0))
        cy0 = int(round((cam0_det.y1 + cam0_det.y2) / 2.0))
        cx1 = int(round((cam1_det.x1 + cam1_det.x2) / 2.0))
        cy1 = int(round((cam1_det.y1 + cam1_det.y2) / 2.0))
        self._aim_mlp_pixels = [(cx0, cy0), (cx1, cy1)]
        self._aim_mlp_norm = stereo_xy

    def _mlp_map_raw(
        self, stereo_xy: tuple[float, float, float, float]
    ) -> tuple[float, float]:
        """MLP only — no soft/FOV clamp (needed before building a flat box)."""
        with torch.no_grad():
            tensor = torch.tensor([list(stereo_xy)], dtype=torch.float32)
            t0 = time.perf_counter()
            gx, gy = self.model(tensor).squeeze().tolist()
            self._record_stage_latency(STAGE_MLP_INFERENCE, (time.perf_counter() - t0) * 1000)
        return float(gx), float(gy)

    def _mlp_map_point(
        self, stereo_xy: tuple[float, float, float, float]
    ) -> tuple[float, float]:
        return self._clamp_target(*self._mlp_map_raw(stereo_xy))

    def _point_in_aim_bounds(self, gx: float, gy: float) -> bool:
        sx, sy = clamp_soft(gx, gy, soft_max=SOFT_MAX)
        if abs(sx - gx) > 1e-9 or abs(sy - gy) > 1e-9:
            return False
        if self._fov_bounds is not None:
            cx, cy = self._fov_bounds.clamp(gx, gy)
            if abs(cx - gx) > 1e-9 or abs(cy - gy) > 1e-9:
                return False
        return True

    def _galvo_fov_span(self) -> tuple[float, float]:
        """Galvo X/Y span used to turn normalized YOLO size into galvo half-size."""
        if self._fov_bounds is not None:
            return (
                max(0.1, self._fov_bounds.x_max - self._fov_bounds.x_min),
                max(0.1, self._fov_bounds.y_max - self._fov_bounds.y_min),
            )
        return (2.0 * SOFT_MAX, 2.0 * SOFT_MAX)

    def _galvo_fov_center(self) -> tuple[float, float]:
        if self._fov_bounds is not None:
            return (
                0.5 * (self._fov_bounds.x_min + self._fov_bounds.x_max),
                0.5 * (self._fov_bounds.y_min + self._fov_bounds.y_max),
            )
        return (0.0, 0.0)

    def _aim_bounds_limits(self) -> tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) for live-box placement."""
        if self._fov_bounds is not None:
            return (
                self._fov_bounds.x_min,
                self._fov_bounds.x_max,
                self._fov_bounds.y_min,
                self._fov_bounds.y_max,
            )
        return (-SOFT_MAX, SOFT_MAX, -SOFT_MAX, SOFT_MAX)

    def _yolo_half_extents_fov(
        self,
        cam0_det: Detection,
        cam1_det: Detection,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float]:
        """Fallback size: YOLO pixel fraction × FOV span × scale."""
        fw = max(frame_w, 1)
        fh = max(frame_h, 1)
        hx = 0.25 * (
            (cam0_det.x2 - cam0_det.x1) / fw + (cam1_det.x2 - cam1_det.x1) / fw
        )
        hy = 0.25 * (
            (cam0_det.y2 - cam0_det.y1) / fh + (cam1_det.y2 - cam1_det.y1) / fh
        )
        span_x, span_y = self._galvo_fov_span()
        half_x = min(
            LIVE_BOX_MAX_HALF,
            max(LIVE_BOX_MIN_HALF, hx * span_x * LIVE_BOX_SIZE_SCALE),
        )
        half_y = min(
            LIVE_BOX_MAX_HALF,
            max(LIVE_BOX_MIN_HALF, hy * span_y * LIVE_BOX_SIZE_SCALE),
        )
        return half_x, half_y

    def _yolo_half_extents(
        self,
        cam0_det: Detection,
        cam1_det: Detection,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float]:
        """Galvo half-size that scales with the stereo YOLO box.

        Local MLP Jacobian at the box center × normalized YOLO half-extents.
        When the on-screen box grows/shrinks, the laser box does too.
        """
        fw = max(frame_w, 1)
        fh = max(frame_h, 1)
        hx = 0.25 * (
            (cam0_det.x2 - cam0_det.x1) / fw + (cam1_det.x2 - cam1_det.x1) / fw
        )
        hy = 0.25 * (
            (cam0_det.y2 - cam0_det.y1) / fh + (cam1_det.y2 - cam1_det.y1) / fh
        )
        x0, y0, x1, y1 = normalized_stereo_centers(
            cam0_det, cam1_det, frame_width=frame_w, frame_height=frame_h
        )
        eps = LIVE_BOX_JACOBIAN_EPS
        gc = self._mlp_map_raw((x0, y0, x1, y1))
        gx = self._mlp_map_raw(
            (min(1.0, x0 + eps), y0, min(1.0, x1 + eps), y1)
        )
        gy = self._mlp_map_raw(
            (x0, min(1.0, y0 + eps), x1, min(1.0, y1 + eps))
        )
        sx = abs(gx[0] - gc[0]) / eps
        sy = abs(gy[1] - gc[1]) / eps
        if sx < 1e-3 or sy < 1e-3:
            return self._yolo_half_extents_fov(
                cam0_det, cam1_det, frame_w, frame_h
            )
        half_x = min(LIVE_BOX_MAX_HALF, max(LIVE_BOX_MIN_HALF, hx * sx))
        half_y = min(LIVE_BOX_MAX_HALF, max(LIVE_BOX_MIN_HALF, hy * sy))
        return half_x, half_y

    def _place_box_in_bounds(
        self,
        center: tuple[float, float],
        half_x: float,
        half_y: float,
    ) -> tuple[list[tuple[float, float]], tuple[float, float], tuple[float, float]]:
        """Clip the YOLO-sized rect to FOV — do not shrink it toward a point."""
        cx, cy = self._clamp_target(*center)
        half_x = min(LIVE_BOX_MAX_HALF, max(LIVE_BOX_MIN_HALF, half_x))
        half_y = min(LIVE_BOX_MAX_HALF, max(LIVE_BOX_MIN_HALF, half_y))
        bx0, bx1, by0, by1 = self._aim_bounds_limits()

        x0 = max(bx0, cx - half_x)
        x1 = min(bx1, cx + half_x)
        y0 = max(by0, cy - half_y)
        y1 = min(by1, cy + half_y)

        if x1 - x0 < 2.0 * LIVE_BOX_MIN_HALF:
            mid = 0.5 * (x0 + x1)
            x0 = max(bx0, mid - LIVE_BOX_MIN_HALF)
            x1 = min(bx1, mid + LIVE_BOX_MIN_HALF)
        if y1 - y0 < 2.0 * LIVE_BOX_MIN_HALF:
            mid = 0.5 * (y0 + y1)
            y0 = max(by0, mid - LIVE_BOX_MIN_HALF)
            y1 = min(by1, mid + LIVE_BOX_MIN_HALF)

        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        half_x = max(LIVE_BOX_MIN_HALF, 0.5 * (x1 - x0))
        half_y = max(LIVE_BOX_MIN_HALF, 0.5 * (y1 - y0))
        corners = list(
            galvo_rect_from_center((cx, cy), half_x=half_x, half_y=half_y)
        )
        return corners, (cx, cy), (half_x, half_y)

    def _fit_rect_in_bounds(
        self, corners: list[tuple[float, float]]
    ) -> list[tuple[float, float]]:
        """Legacy helper — prefer ``_place_box_in_bounds`` for live track box."""
        if len(corners) < 4:
            return [self._clamp_target(x, y) for x, y in corners]
        cx = sum(p[0] for p in corners) / len(corners)
        cy = sum(p[1] for p in corners) / len(corners)
        half_x = max(abs(p[0] - cx) for p in corners)
        half_y = max(abs(p[1] - cy) for p in corners)
        placed, _, _ = self._place_box_in_bounds((cx, cy), half_x, half_y)
        return placed

    def _aim_center_from_person(
        self,
        cam0_det: Detection,
        cam1_det: Detection,
        frame_w: int,
        frame_h: int,
    ) -> tuple[float, float, tuple[float, float, float, float]]:
        """Option A: stereo bbox centers → MLP → galvo aim."""
        stereo_xy = normalized_stereo_centers(
            cam0_det, cam1_det, frame_width=frame_w, frame_height=frame_h
        )
        gx, gy = self._mlp_map_point(stereo_xy)
        return gx, gy, stereo_xy

    def _aim_box_from_person(
        self,
        cam0_det: Detection,
        cam1_det: Detection,
        frame_w: int,
        frame_h: int,
        *,
        prev_center: tuple[float, float] | None = None,
        prev_half: tuple[float, float] | None = None,
    ) -> tuple[
        list[tuple[float, float]],
        tuple[float, float, float, float],
        tuple[float, float],
        tuple[float, float],
    ]:
        """P1 center + YOLO-scaled size → one axis-aligned galvo box.

        Size always follows the current stereo YOLO box (Jacobian × half).
        Optional EMA toward previous center/size cuts frame-to-frame jitter.
        """
        gx, gy, stereo_xy = self._aim_center_from_person(
            cam0_det, cam1_det, frame_w, frame_h
        )
        half_x, half_y = self._yolo_half_extents(
            cam0_det, cam1_det, frame_w, frame_h
        )
        if prev_center is not None and prev_half is not None:
            a = LIVE_BOX_SMOOTH
            gx = a * gx + (1.0 - a) * prev_center[0]
            gy = a * gy + (1.0 - a) * prev_center[1]
            half_x = a * half_x + (1.0 - a) * prev_half[0]
            half_y = a * half_y + (1.0 - a) * prev_half[1]
        corners, center, half = self._place_box_in_bounds((gx, gy), half_x, half_y)
        return corners, stereo_xy, center, half

    def _pick_tracked_person(
        self,
        payload: list[tuple[Detection, Detection, int, int]],
        prev_stereo_xy: tuple[float, float, float, float] | None,
    ) -> tuple[Detection, Detection, int, int]:
        if prev_stereo_xy is None:
            return payload[0]
        best = payload[0]
        best_dist = float("inf")
        for cam0_det, cam1_det, frame_w, frame_h in payload:
            stereo_xy = normalized_stereo_centers(
                cam0_det, cam1_det, frame_width=frame_w, frame_height=frame_h
            )
            dist = sum((a - b) ** 2 for a, b in zip(stereo_xy, prev_stereo_xy))
            if dist < best_dist:
                best_dist = dist
                best = (cam0_det, cam1_det, frame_w, frame_h)
        return best

    def _publish_stereo_track(
        self,
        matches: list[tuple[Detection, Detection, int, int]] | None,
    ) -> None:
        with self._stereo_track_lock:
            self._stereo_track_matches = list(matches) if matches else []
            self._stereo_track_seq += 1

    def _read_stereo_track(
        self,
    ) -> tuple[int, list[tuple[Detection, Detection, int, int]]]:
        with self._stereo_track_lock:
            return self._stereo_track_seq, list(self._stereo_track_matches)

    def _ensure_stereo_detection_mode(self) -> None:
        """Live aim rides the detect-worker stereo YOLO path — force that mode on."""
        if self._detection_mode.get() == DetectionMode.STEREO.value:
            return
        self._detection_mode.set(DetectionMode.STEREO.value)
        self._on_detection_mode_changed()

    def _wait_stereo_track(
        self,
        last_seq: int,
        *,
        timeout_s: float,
    ) -> tuple[int, list[tuple[Detection, Detection, int, int]] | str]:
        """Block until detect worker publishes a newer stereo result, or timeout/stop.

        Returns (seq, matches | error-string). Empty matches = no pair this frame.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while not self._aim_stop.is_set():
            seq, matches = self._read_stereo_track()
            if seq != last_seq:
                return seq, matches
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return last_seq, "stale"
            if self._aim_stop.wait(min(LIVE_TRACK_POLL_S, remaining)):
                break
        return last_seq, "stopped"

    def _warm_stereo_track(self) -> int:
        """Kick the detect worker and return the current track sequence.

        Does not block on a person — live aim waits inside its own loop.
        """
        if not self._ensure_yolo() or self._yolo is None:
            return self._read_stereo_track()[0]
        self._detect_mode_snap = DetectionMode.STEREO.value
        self._ensure_detect_worker()
        self._detect_wake.set()
        return self._read_stereo_track()[0]

    def _snapshot_stereo_matches(
        self,
    ) -> list[tuple[Detection, Detection, int, int]] | str:
        """Freeze latest frames, YOLO + stereo match, return all matches."""
        frame0 = self._latest_frames[0]
        frame1 = self._latest_frames[1]
        if frame0 is None or frame1 is None:
            return "Need both camera frames — open Cam 1 and Cam 2."
        if not self._ensure_yolo() or self._yolo is None:
            return self._yolo_error or "YOLO engine not ready."

        frames = [frame0.copy(), frame1.copy()]
        all_detections = self._yolo.detect_frames(frames)
        frame_h, frame_w = frames[0].shape[:2]
        result = match_stereo(
            all_detections[0],
            all_detections[1],
            frame_height=frame_h,
            frame_width=frame_w,
        )
        self._detection_status.set(format_stereo_status(result))
        if not result.matches:
            self._publish_stereo_track(None)
            return []

        people = [
            (
                all_detections[0][m.left_index],
                all_detections[1][m.right_index],
                frame_w,
                frame_h,
            )
            for m in result.matches[:LIVE_STEREO_MAX_PAIRS]
        ]
        self._publish_stereo_track(people)
        return people

    def _set_aim_buttons(self, *, running: bool) -> None:
        if running:
            self._set_pattern_buttons(enabled=False)
            if self._aim_stop_btn is not None:
                self._aim_stop_btn.config(state=tk.NORMAL)
            if self._fov_start_btn is not None:
                self._fov_start_btn.config(state=tk.DISABLED)
            if self._train_start_btn is not None:
                self._train_start_btn.config(state=tk.DISABLED)
            if self._verify_start_btn is not None:
                self._verify_start_btn.config(state=tk.DISABLED)
        else:
            if self._aim_stop_btn is not None:
                self._aim_stop_btn.config(state=tk.DISABLED)
            if not self._motion_busy():
                self._set_pattern_buttons(enabled=True)
                if self._fov_start_btn is not None:
                    self._fov_start_btn.config(state=tk.NORMAL)
                if self._train_start_btn is not None:
                    self._train_start_btn.config(state=tk.NORMAL)
                if self._verify_start_btn is not None:
                    self._verify_start_btn.config(state=tk.NORMAL)

        self._refresh_phase2_next_step()

    def _enable_laser_for_aim(self) -> bool:
        """Aim uses the master arm only — never auto-enables the laser."""
        ok = self._require_laser_armed(self._train_status)
        if self._train_status.get():
            self._track_status.set(self._train_status.get())
            self._apply_runtime_status_style(self._train_status.get())
        return ok

    def _set_runtime_status(self, msg: str) -> None:
        self._train_status.set(msg)
        self._track_status.set(msg)
        self._apply_runtime_status_style(msg)

    def _ui_aim_status(self, msg: str) -> None:
        self.root.after(0, lambda: self._set_runtime_status(msg))

    def _ui_aim_mlp(
        self,
        stereo_xy: tuple[float, float, float, float],
        *,
        output_text: str,
        cam0_det: Detection,
        cam1_det: Detection,
    ) -> None:
        def apply() -> None:
            self._set_aim_mlp_overlay(cam0_det, cam1_det, stereo_xy)
            self._fill_mlp_entries(stereo_xy)
            if self.output_label is not None:
                try:
                    self.output_label.config(text=output_text)
                except tk.TclError:
                    pass
            if self.status_label is not None:
                try:
                    self.status_label.config(text="")
                except tk.TclError:
                    pass

        self.root.after(0, apply)

    def _clear_aim_pattern(self, *, blank: bool = True) -> None:
        """Drop the living box pattern. blank=True parks dark (no lit hold dot)."""
        clearer = getattr(self._galvo, "clear_stream_pattern", None)
        if clearer is not None:
            try:
                clearer(blank_hold=blank)
            except TypeError:
                try:
                    clearer()
                except Exception:
                    pass
            except Exception:
                pass

    def _start_aim_yolo_center(self) -> None:
        if self._aim_thread is not None and self._aim_thread.is_alive():
            return
        if self._motion_busy():
            self._set_runtime_status("Stop FOV / train / circle / aim first.")
            return
        if not self._enable_laser_for_aim():
            return
        if not self._ensure_yolo():
            self._set_runtime_status(self._yolo_error or "YOLO engine not ready.")
            return

        self._ensure_stereo_detection_mode()
        self._aim_stop.clear()
        track_seq = self._warm_stereo_track()
        self._set_runtime_status(
            "Live track center — waiting for a matched person (laser armed)…"
        )
        self._set_aim_buttons(running=True)

        def on_pos(px: float, py: float) -> None:
            self.root.after(0, lambda x=px, y=py: self._update_galvo_display(x, y))

        def run() -> None:
            miss_streak = 0
            last_ui = 0.0
            seq = track_seq
            prev_stereo_xy: tuple[float, float, float, float] | None = None
            try:
                set_pos = getattr(self._galvo, "set_position")
                # Use detect-worker stereo only — never a 2nd aim-thread YOLO
                # (TensorRT engine is not safe for concurrent infer).
                seq, people = self._read_stereo_track()
                if people:
                    cam0_det, cam1_det, frame_w, frame_h = self._pick_tracked_person(
                        people, prev_stereo_xy
                    )
                    gx, gy, stereo_xy = self._aim_center_from_person(
                        cam0_det, cam1_det, frame_w, frame_h
                    )
                    prev_stereo_xy = stereo_xy
                    set_pos(gx, gy)
                    on_pos(gx, gy)
                    self._ui_aim_mlp(
                        stereo_xy,
                        output_text=f"gx: {gx:.6f}\ngy: {gy:.6f}",
                        cam0_det=cam0_det,
                        cam1_det=cam1_det,
                    )
                    self._ui_aim_status(
                        f"Live track center → gx={gx:+.3f} gy={gy:+.3f}"
                    )
                else:
                    self._ui_aim_status("Live track center — waiting for a matched person")

                while not self._aim_stop.is_set():
                    if not self._laser_is_armed():
                        self._ui_aim_status("Live track center stopped — laser disarmed.")
                        break
                    seq, payload = self._wait_stereo_track(seq, timeout_s=0.08)
                    if payload == "stopped":
                        break
                    if payload == "stale":
                        # Detect worker hasn't published — keep holding last aim.
                        continue
                    if not payload:
                        miss_streak += 1
                        self._ui_aim_status("Live track center — waiting for a matched person")
                        continue
                    miss_streak = 0
                    cam0_det, cam1_det, frame_w, frame_h = self._pick_tracked_person(
                        payload, prev_stereo_xy
                    )
                    gx, gy, stereo_xy = self._aim_center_from_person(
                        cam0_det, cam1_det, frame_w, frame_h
                    )
                    prev_stereo_xy = stereo_xy
                    set_pos(gx, gy)
                    on_pos(gx, gy)
                    now = time.monotonic()
                    if now - last_ui >= LIVE_AIM_UI_INTERVAL_S:
                        last_ui = now
                        self._ui_aim_mlp(
                            stereo_xy,
                            output_text=f"gx: {gx:.6f}\ngy: {gy:.6f}",
                            cam0_det=cam0_det,
                            cam1_det=cam1_det,
                        )
                        self._ui_aim_status(
                            f"Live track center → gx={gx:+.3f} gy={gy:+.3f}"
                            + (
                                f" ({len(payload)} people matched)"
                                if len(payload) > 1
                                else ""
                            )
                        )
                if self._aim_stop.is_set() and miss_streak == 0:
                    self._ui_aim_status("Live track center stopped.")
            except Exception as exc:
                traceback.print_exc()
                err = f"Live track center failed: {exc}"
                self.root.after(0, lambda m=err: self._set_runtime_status(m))
            finally:
                self.root.after(0, self._aim_finished)

        self._aim_thread = threading.Thread(target=run, name="aim-yolo-center-live", daemon=True)
        self._aim_thread.start()

    def _start_aim_red_laser(self) -> None:
        """Aim green galvo beam at a handheld red pointer (stereo red centroids → MLP)."""
        if self._aim_thread is not None and self._aim_thread.is_alive():
            return
        if self._motion_busy():
            self._set_runtime_status("Stop FOV / train / circle / aim first.")
            return
        if not self._enable_laser_for_aim():
            return
        if not self._both_cameras_open():
            self._set_runtime_status("Open both cameras first.")
            return

        self._aim_stop.clear()
        self._detect_worker_idle = True
        self._detect_wake.set()
        self._set_runtime_status(
            "Live track red laser — beam off until pointer in both cams…"
        )
        self._set_aim_buttons(running=True)

        def on_pos(px: float, py: float) -> None:
            self.root.after(0, lambda x=px, y=py: self._update_galvo_display(x, y))

        def ui_overlay(
            stereo_xy: tuple[float, float, float, float],
            pixels: list[tuple[int, int] | None],
            output_text: str,
        ) -> None:
            def apply() -> None:
                self._aim_mlp_pixels = list(pixels)
                self._aim_mlp_norm = stereo_xy
                self._fill_mlp_entries(stereo_xy)
                if self.output_label is not None:
                    try:
                        self.output_label.config(text=output_text)
                    except tk.TclError:
                        pass

            self.root.after(0, apply)

        def run() -> None:
            last_ui = 0.0
            last_gx: float | None = None
            last_gy: float | None = None
            beam_lit = False
            hit_streak = 0
            miss_streak = 0
            applied = 0
            loops = 0
            debug_path = Path("/tmp/red_aim_debug.log")
            try:
                debug_path.write_text("red-aim start\n", encoding="utf-8")
            except OSError:
                pass
            print("[red-aim] thread start", flush=True)
            try:
                set_pos = getattr(self._galvo, "set_position")
                # Stay dark until both cams see a real red pointer — never aim
                # at leftover park / false white blooms while waiting.
                self._clear_aim_pattern(blank=True)
                slots: list[list[np.ndarray | None]] = [[None, None], [None, None]]
                slot_i = 0
                while not self._aim_stop.is_set():
                    if not self._laser_is_armed():
                        self._ui_aim_status("Live track red laser stopped — laser disarmed.")
                        break

                    cams = self._cameras
                    if not cams[0].is_open or not cams[1].is_open:
                        self._ui_aim_status("Live track red laser — need both cameras")
                        if beam_lit:
                            self._clear_aim_pattern(blank=True)
                            beam_lit = False
                            last_gx = last_gy = None
                            hit_streak = 0
                            miss_streak = 0
                        if self._aim_stop.wait(0.05):
                            break
                        continue

                    work = slots[slot_i]
                    for index, cam in enumerate(cams):
                        buf = work[index]
                        if (
                            buf is None
                            or buf.shape[0] != cam.height
                            or buf.shape[1] != cam.width
                        ):
                            work[index] = np.empty(
                                (cam.height, cam.width, 3), dtype=np.uint8
                            )

                    t0 = time.perf_counter()
                    ok0, t_cap0, _seq0 = cams[0].read_into(work[0])  # type: ignore[arg-type]
                    ok1, t_cap1, _seq1 = cams[1].read_into(work[1])  # type: ignore[arg-type]
                    self._record_stage_latency(
                        STAGE_CAMERA_READ, (time.perf_counter() - t0) * 1000
                    )
                    if not ok0 or not ok1 or work[0] is None or work[1] is None:
                        self._ui_aim_status("Live track red laser — frame read failed")
                        if self._aim_stop.wait(0.01):
                            break
                        continue

                    frame0 = work[0]
                    frame1 = work[1]
                    with self._frames_lock:
                        self._latest_frames[0] = frame0
                        self._latest_frames[1] = frame1
                        if t_cap0 is not None:
                            self._latest_frame_times[0] = t_cap0
                        if t_cap1 is not None:
                            self._latest_frame_times[1] = t_cap1
                        self._frame_seq += 1
                    slot_i ^= 1

                    t_det = time.perf_counter()
                    probe0 = probe_red_laser(
                        frame0, max_side=LIVE_RED_DETECT_MAX_SIDE
                    )
                    probe1 = probe_red_laser(
                        frame1, max_side=LIVE_RED_DETECT_MAX_SIDE
                    )
                    det_ms = (time.perf_counter() - t_det) * 1000
                    loops += 1
                    dot0 = probe0.dot
                    dot1 = probe1.dot
                    stereo_hit = dot0 is not None and dot1 is not None

                    if loops <= 3 or loops % 15 == 0 or (
                        (not stereo_hit) and loops % 5 == 0
                    ):
                        line = (
                            f"[red-aim] loop={loops} det={det_ms:.0f}ms "
                            f"beam={'on' if beam_lit else 'off'} "
                            f"hit={hit_streak} miss={miss_streak}\n"
                            f"  cam0 {probe0.summary()}\n"
                            f"  cam1 {probe1.summary()}"
                        )
                        print(line, flush=True)
                        try:
                            with debug_path.open("a", encoding="utf-8") as fh:
                                fh.write(line + "\n")
                            if not stereo_hit:
                                cv2.imwrite("/tmp/red_aim_cam0.png", frame0)
                                cv2.imwrite("/tmp/red_aim_cam1.png", frame1)
                        except OSError:
                            pass

                    def _annotate(frame: np.ndarray, probe) -> np.ndarray:
                        if probe.dot is not None:
                            return draw_laser_dot(
                                frame, probe.dot, label="red", color=(0, 128, 255)
                            )
                        # Ghost best peak so a near-miss is visible on the feed.
                        if probe.peak_xy is None:
                            return frame
                        out = frame.copy()
                        px, py = probe.peak_xy
                        cv2.drawMarker(
                            out,
                            (px, py),
                            (0, 0, 255),
                            cv2.MARKER_TILTED_CROSS,
                            18,
                            2,
                        )
                        cv2.putText(
                            out,
                            probe.reason,
                            (max(px - 40, 0), max(py - 12, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 0, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        return out

                    ann0 = _annotate(frame0, probe0)
                    ann1 = _annotate(frame1, probe1)
                    with self._detect_result_lock:
                        self._detect_annotated = [ann0, ann1]
                        self._detect_result_seq += 1

                    if not stereo_hit:
                        hit_streak = 0
                        miss_streak += 1
                        # Brief dropouts: keep last aim. Sustained miss: blank.
                        if beam_lit and miss_streak > LIVE_RED_MISS_GRACE:
                            self._clear_aim_pattern(blank=True)
                            beam_lit = False
                            last_gx = last_gy = None
                        self._ui_aim_status(
                            (
                                "Live track red laser — holding "
                                if beam_lit
                                else "Live track red laser — beam off "
                            )
                            + f"Cam1[{probe0.reason} score={probe0.peak_score:.0f} "
                            f"rex={probe0.peak_red_excess} maxrex={probe0.max_red_excess}]  "
                            f"Cam2[{probe1.reason} score={probe1.peak_score:.0f} "
                            f"rex={probe1.peak_red_excess} maxrex={probe1.max_red_excess}]  "
                            f"miss={miss_streak}/{LIVE_RED_MISS_GRACE} ({det_ms:.0f} ms)"
                        )
                        if self._aim_stop.wait(0.005):
                            break
                        continue

                    miss_streak = 0
                    hit_streak += 1
                    if not beam_lit and hit_streak < LIVE_RED_HIT_CONFIRM:
                        self._ui_aim_status(
                            f"Live track red laser — confirming "
                            f"{hit_streak}/{LIVE_RED_HIT_CONFIRM}  "
                            f"({det_ms:.0f} ms)"
                        )
                        if self._aim_stop.wait(0.001):
                            break
                        continue

                    h0, w0 = frame0.shape[:2]
                    h1, w1 = frame1.shape[:2]
                    stereo_xy = (
                        float(dot0.cx) / max(w0, 1),
                        float(dot0.cy) / max(h0, 1),
                        float(dot1.cx) / max(w1, 1),
                        float(dot1.cy) / max(h1, 1),
                    )
                    raw_gx, raw_gy = self._mlp_map_point(stereo_xy)

                    # EMA + per-frame step clamp — kills peak-detect jitter /
                    # brief bloom swaps without making the follow feel sticky.
                    if last_gx is None or last_gy is None:
                        gx, gy = raw_gx, raw_gy
                    else:
                        a = LIVE_RED_SMOOTH
                        gx = a * raw_gx + (1.0 - a) * last_gx
                        gy = a * raw_gy + (1.0 - a) * last_gy
                        dx = gx - last_gx
                        dy = gy - last_gy
                        step = math.hypot(dx, dy)
                        if step > LIVE_RED_MAX_STEP:
                            scale = LIVE_RED_MAX_STEP / step
                            gx = last_gx + dx * scale
                            gy = last_gy + dy * scale

                    moved = (
                        not beam_lit
                        or last_gx is None
                        or last_gy is None
                        or abs(gx - last_gx) >= LIVE_RED_AIM_EPS
                        or abs(gy - last_gy) >= LIVE_RED_AIM_EPS
                    )
                    if moved:
                        set_pos(gx, gy)
                        on_pos(gx, gy)
                        last_gx, last_gy = gx, gy
                    beam_lit = True
                    applied += 1

                    now = time.monotonic()
                    if now - last_ui >= LIVE_AIM_UI_INTERVAL_S:
                        last_ui = now
                        ui_overlay(
                            stereo_xy,
                            [
                                (int(round(dot0.cx)), int(round(dot0.cy))),
                                (int(round(dot1.cx)), int(round(dot1.cy))),
                            ],
                            f"gx: {gx:.6f}\ngy: {gy:.6f}",
                        )
                        self._ui_aim_status(
                            f"Live track red laser → gx={gx:+.3f} gy={gy:+.3f}"
                            f"  [{probe0.reason}/{probe1.reason}"
                            f" score={probe0.peak_score:.0f}/{probe1.peak_score:.0f}]"
                            f"  (detect {det_ms:.0f} ms, apply {applied})"
                        )
                if self._aim_stop.is_set():
                    self._ui_aim_status("Live track red laser stopped.")
            except Exception as exc:
                traceback.print_exc()
                err = f"Live track red laser failed: {exc}"
                self.root.after(0, lambda m=err: self._set_runtime_status(m))
            finally:
                print(f"[red-aim] thread end applied={applied} loops={loops}", flush=True)
                self._clear_aim_pattern(blank=True)
                with self._detect_result_lock:
                    self._detect_annotated = [None, None]
                self.root.after(0, self._aim_finished)

        self._aim_thread = threading.Thread(
            target=run, name="aim-red-laser-live", daemon=True
        )
        self._aim_thread.start()

    def _start_draw_yolo_box(self) -> None:
        if self._aim_thread is not None and self._aim_thread.is_alive():
            return
        if self._motion_busy():
            self._set_runtime_status("Stop FOV / train / circle / aim first.")
            return
        if not self._enable_laser_for_aim():
            return
        if not self._ensure_yolo():
            self._set_runtime_status(self._yolo_error or "YOLO engine not ready.")
            return

        self._ensure_stereo_detection_mode()
        self._aim_stop.clear()
        # Blank the armed park point so live box isn't "dot, then box".
        self._clear_aim_pattern(blank=True)
        track_seq = self._warm_stereo_track()
        self._set_runtime_status(
            "Live track box — P1 follow (laser armed)…"
        )
        self._set_aim_buttons(running=True)

        def on_pos(px: float, py: float) -> None:
            self.root.after(0, lambda x=px, y=py: self._update_galvo_display(x, y))

        def person_key(
            cam0_det: Detection, cam1_det: Detection, frame_w: int, frame_h: int
        ) -> tuple[float, float, float, float]:
            """Normalized stereo bbox center + size — tracks person motion in pixels."""
            fw = max(frame_w, 1)
            fh = max(frame_h, 1)
            cx = 0.5 * (
                (cam0_det.x1 + cam0_det.x2) / fw + (cam1_det.x1 + cam1_det.x2) / fw
            )
            cy = 0.5 * (
                (cam0_det.y1 + cam0_det.y2) / fh + (cam1_det.y1 + cam1_det.y2) / fh
            )
            bw = 0.5 * (
                (cam0_det.x2 - cam0_det.x1) / fw + (cam1_det.x2 - cam1_det.x1) / fw
            )
            bh = 0.5 * (
                (cam0_det.y2 - cam0_det.y1) / fh + (cam1_det.y2 - cam1_det.y1) / fh
            )
            return cx, cy, bw, bh

        def run() -> None:
            stream_rects = getattr(self._galvo, "stream_rects", None)
            if stream_rects is None:
                self.root.after(
                    0, lambda: self._set_runtime_status("Live track box unavailable on this galvo.")
                )
                self.root.after(0, self._aim_finished)
                return
            last_rect: list[tuple[float, float]] | None = None
            last_key: tuple[float, float, float, float] | None = None
            last_center: tuple[float, float] | None = None
            last_half: tuple[float, float] | None = None
            last_rewrite = 0.0
            last_ui = 0.0
            pending_rect: list[tuple[float, float]] | None = None
            pending_key: tuple[float, float, float, float] | None = None
            seq = track_seq
            prev_stereo_xy: tuple[float, float, float, float] | None = None

            def flush_pending(now: float) -> bool:
                nonlocal last_rect, last_key, last_rewrite
                nonlocal pending_rect, pending_key
                if (
                    pending_rect is None
                    or pending_key is None
                    or now - last_rewrite < LIVE_BOX_MIN_REWRITE_S
                ):
                    return False
                try:
                    stream_rects(
                        [pending_rect],
                        samples_per_edge=LIVE_BOX_SAMPLES_PER_EDGE,
                        blank_samples=LIVE_BOX_BLANK_SAMPLES,
                        pps=LIVE_BOX_PPS,
                        on_position=on_pos,
                    )
                except Exception as exc:
                    self._ui_aim_status(f"Live track box rewrite retry: {exc}")
                    return False
                last_rect = pending_rect
                last_key = pending_key
                last_rewrite = now
                pending_rect = None
                pending_key = None
                return True

            def apply_p1(
                cam0_det: Detection,
                cam1_det: Detection,
                frame_w: int,
                frame_h: int,
                *,
                force_rewrite: bool = False,
            ) -> bool:
                """Update P1 center+size from current YOLO box (both track)."""
                nonlocal last_rect, last_key, last_rewrite
                nonlocal pending_rect, pending_key, last_ui
                nonlocal last_center, last_half, prev_stereo_xy
                key = person_key(cam0_det, cam1_det, frame_w, frame_h)
                if (
                    not force_rewrite
                    and last_rect is not None
                    and last_key is not None
                    and all(
                        abs(a - b) <= LIVE_BOX_PIXEL_EPS for a, b in zip(last_key, key)
                    )
                ):
                    return False
                corners, stereo_xy, center_g, half_xy = self._aim_box_from_person(
                    cam0_det,
                    cam1_det,
                    frame_w,
                    frame_h,
                    prev_center=last_center,
                    prev_half=last_half,
                )
                prev_stereo_xy = stereo_xy
                now = time.monotonic()
                pending_rect = corners
                pending_key = key
                last_center = center_g
                last_half = half_xy
                if last_rect is None or force_rewrite:
                    last_rewrite = 0.0
                did_rewrite = flush_pending(now)
                if now - last_ui >= LIVE_AIM_UI_INTERVAL_S or force_rewrite:
                    last_ui = now
                    self._ui_aim_mlp(
                        stereo_xy,
                        output_text=(
                            f"P1 box follow\n"
                            f"center→ ({center_g[0]:+.4f},{center_g[1]:+.4f})\n"
                            f"half→ ({half_xy[0]:.4f},{half_xy[1]:.4f})"
                        ),
                        cam0_det=cam0_det,
                        cam1_det=cam1_det,
                    )
                    self._ui_aim_status(
                        "Live track box → P1"
                        + (" · updated" if did_rewrite else "")
                    )
                return did_rewrite

            try:
                seq, people = self._read_stereo_track()
                if people:
                    c0, c1, fw, fh = self._pick_tracked_person(people, prev_stereo_xy)
                    apply_p1(c0, c1, fw, fh, force_rewrite=True)
                else:
                    self._ui_aim_status("Live track box — waiting for a matched person")

                while not self._aim_stop.is_set():
                    if not self._laser_is_armed():
                        self._ui_aim_status("Live track box stopped — laser disarmed.")
                        break
                    seq, payload = self._wait_stereo_track(seq, timeout_s=0.08)
                    if payload == "stopped":
                        break
                    if payload == "stale":
                        flush_pending(time.monotonic())
                        continue
                    if not payload:
                        # Keep laser on last path — do not blank/clear.
                        if last_rect is None:
                            self._ui_aim_status(
                                "Live track box — waiting for a matched person"
                            )
                        continue
                    c0, c1, fw, fh = self._pick_tracked_person(payload, prev_stereo_xy)
                    apply_p1(c0, c1, fw, fh)
                if self._aim_stop.is_set():
                    self._ui_aim_status("Live track box stopped.")
            except Exception as exc:
                traceback.print_exc()
                err = f"Live track box failed: {exc}"
                self.root.after(0, lambda m=err: self._set_runtime_status(m))
            finally:
                self._clear_aim_pattern()
                if not self._laser_armed:
                    try:
                        getattr(self._galvo, "set_laser")(False)
                    except Exception:
                        pass
                self.root.after(0, self._aim_finished)

        self._aim_thread = threading.Thread(target=run, name="aim-yolo-box-live", daemon=True)
        self._aim_thread.start()

    def _stop_aim_yolo(self) -> None:
        self._aim_stop.set()
        self._clear_aim_pattern()
        self._set_runtime_status("Stopping live track…")

    def _aim_finished(self) -> None:
        self._detect_worker_idle = False
        self._detect_wake.set()
        self._clear_aim_pattern()
        if not self._laser_armed:
            try:
                setter = getattr(self._galvo, "set_laser", None)
                if setter is not None:
                    setter(False)
            except Exception:
                pass
        self._set_aim_buttons(running=False)
        gx, gy = self._galvo.position()
        self._update_galvo_display(gx, gy)
        self._aim_thread = None
        self._refresh_phase2_next_step()

    def _run_inference(self) -> None:
        if self.status_label is not None:
            try:
                self.status_label.config(text="")
            except tk.TclError:
                pass
        if not self.entries:
            self._set_runtime_status("MLP entries unavailable in this phase.")
            return
        values: list[float] = []
        for label, entry in self.entries.items():
            raw = entry.get().strip()
            try:
                val = float(raw)
            except ValueError:
                msg = f"{label}: enter a number between 0.0 and 1.0"
                if self.status_label is not None:
                    self.status_label.config(text=msg)
                return
            if not 0.0 <= val <= 1.0:
                msg = f"{label}: value must be between 0.0 and 1.0"
                if self.status_label is not None:
                    self.status_label.config(text=msg)
                return
            values.append(val)

        with torch.no_grad():
            tensor = torch.tensor([values], dtype=torch.float32)
            t0 = time.perf_counter()
            gx, gy = self.model(tensor).squeeze().tolist()
            self._record_stage_latency(STAGE_MLP_INFERENCE, (time.perf_counter() - t0) * 1000)

        if self.output_label is not None:
            try:
                self.output_label.config(text=f"gx: {gx:.6f}\ngy: {gy:.6f}")
            except tk.TclError:
                pass


def main() -> None:
    root = tk.Tk()
    DashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()