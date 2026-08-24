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
```
/mnt/ssd/
├── venv/                  # Python virtual environment
├── models/
│   ├── yolov8n.pt          # YOLO weights
│   ├── yolov8n.engine      # TensorRT compiled engine
│   └── mapping_model.pt    # Trained MLP (created in Phase 1)
├── data/                  # Phase 1 training data (CSV)
└── laser-ai/              # Project code (GitHub repo)
    ├── CLAUDE.md           # This file
    ├── CHANGELOG.md        # Auto-updated after every change
    ├── PROJECT_STATUS.md   # Current state of the system
    ├── phase1/             # Training pipeline scripts
    └── phase2/             # Runtime pipeline scripts
```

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
