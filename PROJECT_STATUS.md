# Project Status

*Updated after every session.*

**Last updated:** 2026-08-12

---

## Current Phase
**Phase 1 distance modes** — Custom (any cm you type) or Set distances (20/25/30 → Merge). Live track detect cadence no longer gated by UI paint.

## What's Working
- **How it works screen** — header toggle; 6 manual Phase-2 slides (cameras → MLP → galvo → impact → apps) with on-screen recording script
- **Live track red laser** — handheld red pointer → MLP → green aim; pauses YOLO; sat-core+halo detect; confirm/miss-grace lock; blanks when pointer gone; probe diagnostics on status/feeds; downscaled detect

- **Board distance modes** — Custom cm entry or Set 20/25/30; FOV/Train auto-tag `range_XXcm`; Merge only in set mode
- **Draw circle / Show max range** — offer Activate laser?; Cancel still runs pattern blanked
- **Live track center** — stereo YOLO box centers → 1× MLP; sticky target; detect-worker track only
- **Live track box** — P1 follow, laser stays on; size tracks YOLO×local MLP scale; hold last path if cameras wash out
- **Live track latency** — detect worker owns capture+YOLO (Tk display-only); skip annotate while aiming; no aim-thread YOLO
- **Stereo skew gate** — aim track withheld when cam capture times differ by >50 ms
- **YOLO engine provenance** — export writes `.meta.json`; dashboard warns on device/TRT mismatch
- **YOLO batch fallback** — sticky sequential after first batch failure; status shows `| sequential YOLO`
- **merge_sweeps.py** — concat per-range `samples.csv` → merged session for one MLP train
- **MappingMLP 2×32 (~1.3k params)** — sized for dense FOV grids; checkpoints store architecture metadata
- **25×25 FOV train grid** — ~625 points / ~1.5–2 min sweep; spatial (checkerboard) holdout MAE in training summary
- **Phase 1 next-step UI** — recipe card + green Next CTA: ACTIVATE → FOV detect → Train MLP → Verify
- **Laser core centroids** — sub-pixel intensity-weighted center of the bright core (not bloom halo)
- **FOV detect** — expands ±X/±Y then walks corners; bounds in `/mnt/ssd/data/fov_bounds.json`
- **Verify laser samples** — closed-loop MLP check on held-out laser CSV rows (Phase 1)
- **Phase 2 next-step recipe card** — checklist + green Next CTA: trained MLP → both cams → Stereo → Live track
- **Phase 2 tracking UI clarity** — flow hint, Cam 1/Cam 2 naming, detection mode descriptions, persistent engine warning, plain latency labels
- Helios galvo, laser arm, safe slew, cameras, YOLO TensorRT batch=2

## What's In Progress
- Physical FOV→Train→Verify (custom single range and/or 20/25/30 merge)
- Phase 2 aim quality (domain gap: laser dots vs YOLO person centers) — red-pointer track is the domain-matched E2E check
- Step 5 formal baseplate / long-term mounting

## What's Blocked
- Acceptable person-aim accuracy until domain gap is mitigated
- True any-range MLP until 20/25/30 merge results (and wider spans if that passes)

## Known Open Issues
- Domain gap Phase 1 laser centroids ↔ Phase 2 YOLO box centers / outline corners
- Cameras are not hardware-synced (skew gate mitigates stale pairs; re-export engine for provenance sidecar)
- Power subsystem components not yet ordered
- Pip `pyhelios` is unrelated — galvo uses `pyusb` + `phase1/helios_usb.py`

## Distance modes runbook (Phase 1 → MLP / Train)

### Custom distance (one range)
1. Select **Custom distance**.
2. Type the tape-measured cm (e.g. `50`) → **Apply**.
3. Set the board at that distance (OD4+ on).
4. **FOV detect** → tags `fov_bounds_XXcm.json`.
5. **Train MLP at XX cm** → `sweeps/range_XXcm/` + `models/range_XXcm.pt` + active `mapping_model.pt`.
6. **Verify laser samples** (optional).

### Set distances (20 / 25 / 30 → Merge)
1. Select **Set distances (20/25/30)**.
2. Set the board at the tape-measured distance (OD4+ on).
3. Select **20 cm** / **25 cm** / **30 cm**.
4. **FOV detect** — auto-saves `fov_bounds_XXcm.json`.
5. **Train MLP at XX cm** — auto-archives `sweeps/range_XXcm/` + `models/range_XXcm.pt`.
6. **Verify laser samples** at that distance (optional but recommended).
7. Repeat for the other two distances until the checklist shows ✓ 20 · ✓ 25 · ✓ 30.
8. Click **Merge & train 20/25/30** — builds one 4→2 model (`merged_20_25_30.pt` + active `mapping_model.pt`).

CLI still available via `phase1/merge_sweeps.py` if needed. Pass = merged Verify acceptable at all three distances without swapping weights.

## File Inventory
| File | Location | Status |
|---|---|---|
| CLAUDE.md | repo root | ✅ Updated |
| CHANGELOG.md | repo root | ✅ Updated |
| PROJECT_STATUS.md | repo root | ✅ Updated |
| how-it-works.html | `assets/Lasers/` | ✅ Visual ~45s pipeline walkthrough |
| merge_sweeps.py | `phase1/` | ✅ Multi-range CSV merge |
| mapping_model.pt | `/mnt/ssd/models/` | ⚠️ Re-train / merge after sweeps |
| training_summary.json | `/mnt/ssd/models/` | ⚠️ From last train / smoke test |
| fov_bounds.json | `/mnt/ssd/data/` | ✅ Written by FOV detect |
| dashboard/dashboard.py | repo | ✅ Custom + set distance modes |
