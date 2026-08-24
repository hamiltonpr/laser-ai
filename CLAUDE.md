# Claude Guidelines for AI Stereo Laser Targeting System

## Behavioral Guidelines

### 1. Think Before Coding
Don't assume. Don't hide confusion. Surface tradeoffs.

Before implementing:
- State assumptions explicitly. If uncertain about an assumption, ask.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First
Minimum code that solves the problem. Nothing speculative.

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" that wasn't requested.
- If you write 200 lines and it could be 50, rewrite it.
- Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes
Touch only what you must.

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.
- Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution
Define success criteria. Loop until verified.

Transform tasks into verifiable goals:
- "Write MLP skeleton" → "Write model, run on dummy input, confirm output shape is correct"
- "Fix the bug" → "Reproduce it, then make it go away"
- For multi-step tasks, state a brief plan with verification steps before starting.

### 5. Change Logging (Mandatory)
Every code change must be logged. No exceptions.

After every change:
1. Append an entry to `CHANGELOG.md` using the format below.
2. Update `PROJECT_STATUS.md` to reflect current state of the system.

**CHANGELOG.md entry format:**
```
## [DATE] — [Short title]
**Files changed:** list of files
**What changed:** 1-3 sentences describing what was added/modified/removed
**Why:** 1 sentence on the reason
**Verified by:** how correctness was confirmed (e.g. "ran on dummy input, output shape correct")
```

---

## Project Layout

```
/mnt/ssd/
├── venv/                         # Python 3.10 — auto-activates on login
├── models/
│   ├── mapping_model.pt          # Active MLP weights (Phase 1 output)
│   ├── range_XXcm.pt             # Per-distance archived weights
│   ├── merged_20_25_30.pt        # Multi-range merged model (when trained)
│   ├── training_summary.json     # Last train metrics + architecture metadata
│   ├── yolov8n.pt / .onnx        # YOLO source weights
│   └── yolov8n.engine            # TensorRT FP16 engine (+ .meta.json sidecar)
├── data/
│   ├── fov_bounds.json           # Active FOV rectangle (from FOV detect)
│   ├── fov_bounds_XXcm.json      # Per-distance FOV archives
│   ├── captures/                 # Manual stereo captures
│   └── sweeps/                   # Phase 1 sweep sessions (CSV + metadata)
└── laser-ai/                     # GitHub repo (this project)
    ├── CLAUDE.md                 # Agent guidelines (this file)
    ├── CHANGELOG.md              # Mandatory change log
    ├── PROJECT_STATUS.md         # Session status snapshot
    ├── TROUBLESHOOTING.md        # Jetson bring-up fixes
    ├── assets/Lasers/            # Research docs, wiki, HTML walkthroughs, art ref
    ├── dashboard/                # Tkinter debug dashboard (main entry point)
    │   ├── dashboard.py          # UI + Phase 1/2 orchestration (~6k lines)
    │   ├── camera.py             # CSI GStreamer capture
    │   └── capture.py            # Manual mark / save helpers
    ├── phase1/                   # Training pipeline (run once per rig lock)
    │   ├── sweep.py / run_sweep.py   # Grid sweep runner
    │   ├── train.py                  # MLP training + summary JSON
    │   ├── fov_probe.py              # FOV boundary detection
    │   ├── laser_detector.py         # Green/red laser dot centroid
    │   ├── galvo.py / helios_usb.py  # Helios DAC + safe slew
    │   ├── merge_sweeps.py           # Multi-range CSV merge CLI
    │   └── log.py                    # Sweep session paths
    └── phase2/                   # Runtime pipeline (live targeting)
        ├── yolo_detector.py      # YOLOv8n TensorRT batch inference
        ├── stereo_matcher.py     # Stereo pair matching + live track box
        ├── mlp_model.py          # MappingMLP (4→2, default 2×32)
        └── export_yolo_engine.py # TRT export helper
```

**Entry points:** `python dashboard/dashboard.py` (primary), `phase1/run_sweep.py`, `phase2/export_yolo_engine.py`.

**Agent skill:** `.cursor/skills/insights/SKILL.md` — run via `/insights` for behavioral analysis of Cursor chat history.

---

## Insights Snapshot

*Generated: 2026-08-24*

### Architecture & current state

- **Phase 1 (train):** Known `(gx,gy)` → laser fires → stereo dot detect → log `(x1,y1,x2,y2,gx,gy)` → train `MappingMLP` → save `mapping_model.pt`.
- **Phase 2 (runtime):** Dual CSI → YOLO person detect → stereo match → box centers → MLP → galvo → Helios DAC.
- **Domain gap:** MLP learns on laser dot centroids; Phase 2 feeds YOLO box centers. Red-pointer live track is the domain-matched E2E check.
- **Last train** (`training_summary.json`): dashboard FOV, 625 rows / 604 usable, spatial holdout, 2×32 (1282 params), val MAE gx=0.032 / gy=0.008 / total=0.020, finished 2026-08-24.
- **Active FOV** (`fov_bounds.json`): x ∈ [−0.76, 0.76], y ∈ [−0.76, 0.52].
- **YOLO engine** meta: Orin, TensorRT 10.3.0, ultralytics 8.4.75, batch=2, exported 2026-08-05.
- **Doc drift:** `PROJECT_STATUS.md` last updated 2026-08-12 — refresh after substantive sessions.

### Health / open gaps

- Cameras not hardware-synced (50 ms skew gate in live track).
- Person-aim accuracy blocked on domain-gap mitigation.
- Physical baseplate / long-term mounting (Step 5) not formalized.
- `pip install pyhelios` is unrelated — galvo uses `pyusb` + `phase1/helios_usb.py`.

---

## Connected Tools & Environment

| Tool / resource | Role | Notes |
|---|---|---|
| **Jetson Orin Nano** | Compute | JP6 / R36.4.7, aarch64, CUDA 12.6 |
| **NVMe SSD** `/mnt/ssd` | Storage + venv | 256GB; all heavy paths live here |
| **Python venv** `/mnt/ssd/venv` | Runtime | torch 2.8.0, cv2 4.13.0, ultralytics 8.4.75, pandas 2.3.3, numpy 1.26.4, pyusb 1.3.1 |
| **CSI cameras** `/dev/video0`, `/dev/video1` | Stereo input | IMX219; GStreamer in `dashboard/camera.py` |
| **Helios Laser DAC** (USB `1209:e500`) | Galvo + TTL laser | `phase1/helios_usb.py`; detected on bus |
| **TensorRT** 10.3.0 | YOLO inference | System package via `jetpack.pth` |
| **GitHub** `hamiltonpr/laser-ai` | Source control | Branch `main` |
| **Cursor IDE** | Dev workflow | Remote on `prfhamil-desktop`; tkinter needs `DISPLAY=:0` (see `TROUBLESHOOTING.md`) |
| **Cursor skill: insights** | `/insights` | `.cursor/skills/insights/` — behavioral analysis of Cursor agent chats |
| **Slack MCP** (optional) | Messaging | `plugin-slack-slack` namespace when authenticated |

**Shell bootstrap (always):**
```bash
source /mnt/ssd/venv/bin/activate
cd /mnt/ssd/laser-ai
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority   # tkinter on Jetson desktop
```

**Critical pip rules:** Never `pip install torch` from generic pip; install ultralytics with `--no-deps`; keep numpy `<2`.

---

## Project-Specific Preferences

### Visual theme — Doofenshmirtz / “Retina-Burn-Inator”

The dashboard (`dashboard/dashboard.py`, class `UI`) is styled after Dr. Doofenshmirtz evil-science aesthetic. Reference art: `assets/artworks-rB6CyTzty0kyIIwp-hQkWEg-t1080x1080.jpg`.

| Token | Hex | Use |
|---|---|---|
| Sky background | `#5EC8F0` / `#3BB0DC` | Window / canvas backdrop |
| Tower purple | `#8E8EB8`, `#6F6F9C`, `#4A4A72` | Panels, borders, muted surfaces |
| Neon green accent | `#45BF8C`, `#7AF8A8`, `#B6FFD4` | Primary buttons, sign glow, success CTAs |
| Dark purple text | `#2A2248`, `#3D355B` | Body on light surfaces |
| White on neon | `#FFFFFF` | Text on green sign buttons |
| Danger / laser armed | `#C41E3A`, `#8B0000` | Master arm card, self-destruct circle |
| Feed wells | `#2A2248` | Camera preview backgrounds |

**Typography:** Brand titles use chunky serif (`DejaVu Serif` 22 bold); UI body uses `DejaVu Sans`. Prefer high contrast on neon green — white text, not dark purple, on accent buttons.

**UX patterns to preserve:**
- Recipe cards with green **Next** CTAs for Phase 1 and Phase 2 checklists
- Laser master-arm turns **only** the arm card red (no full-UI red wash)
- Big red **self-destruct** circle styling for destructive confirmations
- “Draw circle / Show max range” offers “Activate laser?” — Cancel still runs pattern blanked
- Status copy should stay plain-language (see Phase 2 tracking UI clarity notes in `PROJECT_STATUS.md`)

**Naming:** Dashboard branding references “Retina-Burn-Inator”; keep playful evil-scientist tone in user-facing strings, not in code comments unless explaining the theme.

### Code & workflow preferences

- **Surgical diffs** — match existing style; log every change in `CHANGELOG.md` + `PROJECT_STATUS.md`.
- **No speculative features** — dashboard panels should stay toggleable by performance cost (see `assets/Lasers/wiki/Dashboard.md`).
- **Absolute paths** on Jetson — prefer `/mnt/ssd/...` over relative paths for models and data.
- **Safety first** — OD4+ eyewear at 520 nm always; never bypass laser-arm interlocks in UI copy or code.

### Ideas you may want to add later

- **Sound design** — optional “inator powering up” SFX on laser arm (muted by default).
- **Easter eggs** — `-inator` suffix on internal codenames; Perry-style “self-destruct” countdown on long sweeps.
- **Export theme** — share `UI` palette as a small `theme.json` for HTML assets (`how-it-works.html`, `laser.html`).
- **Agent rule file** — `.cursor/rules/doof-theme.mdc` scoped to `dashboard/**` so UI edits auto-inherit palette rules.
- **Changelog voice** — keep titles dry/technical; save Doofenshmirtz flair for dashboard strings only.

---

## Project Overview

This is a two-phase AI-driven stereo vision laser targeting system running on an NVIDIA Jetson Orin Nano.

**The core idea:** Instead of using traditional geometric camera calibration, the system trains a small neural network (MLP) to learn the mapping from stereo camera pixel coordinates to galvanometer aiming angles directly from real observed data.

**Input:** Two synchronized camera views of the same scene
**Output:** Galvanometer X/Y angles that point a laser at the detected target

---

## Two-Phase Architecture

### Phase 1 — Training (runs once)
Sweeps the laser across a grid of known galvo positions. At each position, both cameras capture the laser dot. The dot's pixel coordinates in each camera, paired with the known galvo position, form one training sample. After collecting hundreds of samples (default 25×25 FOV grid), a small MLP (2×32) is trained on this data and saved as `mapping_model.pt`.

**Data flow:**
```
Known galvo position → laser fires → cameras see dot →
extract pixel coords → log (x1,y1,x2,y2) + (gx,gy) → train MLP → save weights
```

### Phase 2 — Runtime (runs live)
YOLOv8n (TensorRT FP16) detects objects in both camera feeds. Matched stereo coordinates are passed to the trained MLP, which outputs galvo angles. The Helios DAC converts those angles to analog voltages that physically steer the mirrors.

**Data flow:**
```
Cameras → YOLO detection → stereo match → MLP inference →
galvo command → Helios DAC → mirror movement → laser on target
```

---

## Hardware

| Component | Details |
|---|---|
| Compute | NVIDIA Jetson Orin Nano Dev Kit 8GB |
| Storage | 256GB NVMe SSD (Fikwot FN501 Pro) at `/mnt/ssd` |
| Cameras | 2× IMX219 fixed-focus CSI cameras |
| DAC | Helios Laser DAC (USB → ILDA/DB-25) |
| Galvo | 20kpps galvanometer scanner set with ±15V PSU |
| Laser | Quarton VLM-520-62T (Class 3R, 5mW, 520nm, TTL) |
| Safety | OD4+ protective eyewear at 520nm — always required |

**Physical constraint:** All components must remain fixed relative to each other after MLP training. Any movement invalidates the trained model and requires retraining.

---

## Software Stack

### Python Environment
- **Location:** `/mnt/ssd/venv` (auto-activates on login)
- **Python:** 3.10.12

### Key Packages
| Package | Version | Notes |
|---|---|---|
| torch | 2.8.0 | From `pypi.jetson-ai-lab.io/jp6/cu126` — never reinstall from generic pip |
| torchvision | 0.23.0 | From `pypi.jetson-ai-lab.io/jp6/cu126` |
| ultralytics | 8.4.75 | Installed with `--no-deps` to protect torch |
| opencv (cv2) | 4.13.0 | |
| pandas | 2.3.3 | |
| pyusb | 1.3.1 | Helios Laser DAC USB access (`phase1/helios_usb.py`) |
| numpy | 1.26.4 | Pinned to `<2` — required by torch |
| onnx | 1.22.0 | |
| tensorrt | 10.3.0 | JetPack system package, linked via `jetpack.pth` |

### Models
- `/mnt/ssd/models/yolov8n.pt` — YOLOv8n PyTorch weights (6.2MB)
- `/mnt/ssd/models/yolov8n.engine` — TensorRT FP16 engine (8.8MB), compiled for this Jetson

### Critical Install Rules
- **Never** run `pip install torch` from generic pip — it will install a CPU-only version and break CUDA
- **Always** install ultralytics with `--no-deps` — it tries to pull in a generic torch
- `onnxruntime-gpu` is unavailable for aarch64 — ignore warnings about it, it's not needed
- TensorRT lives at `/usr/lib/python3.10/dist-packages/tensorrt` and is linked into the venv via `/mnt/ssd/venv/lib/python3.10/site-packages/jetpack.pth`

---

## File Structure

See **Project Layout** above for the full tree. Quick reference:

| Path | Purpose |
|---|---|
| `/mnt/ssd/venv/` | Python environment |
| `/mnt/ssd/models/` | YOLO + MLP weights, training summaries |
| `/mnt/ssd/data/` | FOV bounds, sweep CSVs, captures |
| `laser-ai/phase1/` | Training pipeline |
| `laser-ai/phase2/` | Runtime pipeline |
| `laser-ai/dashboard/` | Tkinter debug UI |
| `laser-ai/.cursor/skills/insights/` | `/insights` Cursor chat behavioral analysis |

---

## Phase 1 vs Phase 2 (what trains what)

**Phase 1 — laser grid → MLP.** Sweep known `(gx,gy)`, fire the laser, detect the green **dot** centroid in both cameras (`detect_laser`), log `(x1,y1,x2,y2)` + `(gx,gy)`, train `MappingMLP` (default **2×32**, ~1.3k params). Default train grid is **25×25** inside FOV bounds; scoring uses a **spatial (checkerboard) holdout**. Default settle is `settle_ms=50` plus `capture_delay_ms=100` (re-read after settle). Dashboard “avg latency” is Phase 2 inference timing — it is **not** the sweep settle budget.

**Phase 2 — YOLO → MLP → galvo.** Person boxes → stereo match (P1) → **box centers** (or outline corners) → same MLP → galvo. This is a different image point than a laser spot.

**Run validation (dashboard):** Only meaningful after `--synthetic` training. It replays fixed fake `(x1..y2)` cases from `training_summary.json` against the synthetic mapping. After a real FOV train it does **nothing useful** — use **Verify laser samples** (closed-loop laser replay) instead.

---

## Known Risks & Open Questions

- **Domain gap:** MLP trains on laser dot centroids (Phase 1) but Phase 2 feeds YOLO bounding-box centers. A good laser val MAE can still miss on people. Near-term check: Verify laser samples. Later: denser grid, body-proxied labels, click-to-aim, or an offset model.
- **Camera sync:** Assumed but not yet engineered. Flagged as a gap.
- **Pixel normalization:** Phase 1 already logs coords in 0–1; keep that contract at runtime.
- **Physical rigidity:** Any movement of cameras, galvo, or laser after training invalidates the model completely.

---

## Laser Safety
- Class 3R, 520nm, ~5mW
- NOHD is approximately 32 meters — "safe up to 5m" marketing claims are inaccurate
- OD4+ eyewear at 520nm is **always required**, even at short distances
- Never point at reflective surfaces — specular reflections are as dangerous as the direct beam
- Pointing at aircraft or vehicles is a federal crime

---

## Build Sequence (Checklist)
- [x] Step 1 — Jetson setup, SSH, dev workflow
- [x] Step 2 — Python stack installed and verified
- [x] Step 3 — YOLOv8n TensorRT FP16 engine exported and smoke-tested
- [x] Step 4 — MLP skeleton (architecture + dummy input test)
- [ ] Step 5 — Physical hardware mounting and baseplate layout (rig locked for current train)
- [x] Step 6 — Camera bring-up (CSI ribbon cables, GStreamer pipeline)
- [x] Step 7 — Galvo bring-up (Helios USB driver, dashboard circle test)
- [x] Step 8 — Laser bring-up (TTL via Helios green channel, dashboard toggle)
- [x] Step 9 — Phase 1 training pipeline (sweep, capture, detect, log + FOV / train-at-range UI)
- [x] Step 10 — MLP training and validation (real FOV train + synthetic Run validation; laser verify for real data)
- [ ] Step 11 — Phase 2 runtime pipeline (full integration)
- [ ] Step 12 — Accuracy and latency measurement
