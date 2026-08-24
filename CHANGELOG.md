# Changelog

All code changes to this project are logged here automatically after every session.

---

## [2026-08-12] — How it works: Phase-2 slide deck + script
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Replaced the autoplay “video” howto with 6 manual slides (Prev/Next, chips, ←/→). Focus is live Phase 2: cameras → MLP → galvo/laser → why it matters → applications. Each slide shows on-screen speaker script for recording.
**Why:** User wants slides + a talk track for their video, not a built-in video, and wants Phase 2 emphasis over Phase 1 training.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-12] — How it works as dashboard screen
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added a third header mode **How it works** (`AppPhase.HOWTO`) that replaces the ops layout with a full-width ~45s looping visual walkthrough (play/pause, scrub, chapter chips). Cameras stay closed on that screen; Phase 1/2 restore the normal rails.
**Why:** User wants the end-to-end explainer as a dashboard screen, not a separate HTML page.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-12] — How-it-works visual walkthrough page
**Files changed:** `assets/Lasers/how-it-works.html`, `assets/Lasers/laser.html`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added a visuals-first How it works page that autoplays a ~45s chaptered pipeline explainer (train → learn → detect → aim), with play/pause, scrub, and chapter chips. Linked it from `laser.html`.
**Why:** Explain the end-to-end process as a short video instead of a text wall.
**Verified by:** opened HTML structure; manual review of chapter timing and scene switches

---

## [2026-08-12] — Red track: sat-halo detect + miss grace + debug probe
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Red detect now has a saturated-core path (bright white core + red halo) for IMX219 washout, softer gates (rex≥18, score≥220, max_side 640), and `probe_red_laser` diagnostics in status/logs/ghost markers. Aim confirms 2 hits before lighting and holds ~5 miss frames before blanking.
**Why:** Pointer only locked occasionally — core often saturates to near-white so hard excess gates flickered; immediate blank on one miss dropped lock.
**Verified by:** wash/green miss; red + sat+halo hit; `py_compile`

---

## [2026-08-12] — Red track blanks when pointer missing
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** `detect_red_laser` requires red excess ≥70 and min score 350 (rejects white/skin blooms that previously scored as hits). Red aim blanks the green beam on start and whenever either cam loses the pointer, and only re-lights on a stereo lock; status shows “beam off”.
**Why:** Without a real red pointer the peak detector locked onto bright white spots and kept aiming — buggy false tracking.
**Verified by:** synthetic white/skin/green → miss, red → hit; `py_compile` on touched modules

---

## [2026-08-12] — Custom distance + set-distance train modes
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Phase 1 MLP panel adds **Custom distance** (type any cm) vs **Set distances (20/25/30)**. FOV/Train still auto-tag `range_XXcm`; Merge & train stays set-mode only. Prefs store `range_mode` + `range_cm`.
**Why:** User wants either a single unknown/custom range train or the multi-range merge experiment.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-12] — Red track snappier follow (smooth 0.60)
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Raised `LIVE_RED_SMOOTH` 0.35→0.60 and `LIVE_RED_MAX_STEP` 0.08→0.15 so red aim catches real motion faster while still damping tiny jitter.
**Why:** Prior smoothing made the green beam lag the pointer.
**Verified by:** constants-only change

---
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Live track red laser now EMA-smooths gx/gy (`LIVE_RED_SMOOTH=0.35`), clamps one-frame jumps (`LIVE_RED_MAX_STEP=0.08`), and raises rewrite eps — cuts jitter from peak-detect noise / brief bloom swaps.
**Why:** Lock worked but the green beam twitched off-target.
**Verified by:** `py_compile` on dashboard.py

---
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Replaced contour red detect with peak red-score (R + red excess + contrast; zeros green-dominant pixels). Aim loop logs `[red-aim]` hits/misses to the terminal and `/tmp/red_aim_debug.log`, and dumps `/tmp/red_aim_cam*.png` on misses.
**Why:** Contour/`max_area` path still failed on real pointer appearance; need live evidence of hit/miss per camera.
**Verified by:** synthetic bloom + green distractor; real capture PNGs lock; green-only rejected

---
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Red detector `max_area` raised to 8000 (pointer blooms were >400 px and always missed). Downscale no longer crushes max_area. Aim loop simplified (no freshness livelock); orange lock boxes drawn on both feeds while tracking.
**Why:** Live track red laser never locked — detector rejected real blooms as “too big.”
**Verified by:** synthetic bloom detected at full res and max_side=480; `py_compile`

---

## [2026-08-12] — Fix red track livelock from freshness gates
**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Removed “drop forever if seq advanced during detect” (at 30 FPS that discarded almost every pair). Always-newest now means: grab latest, optionally refresh once if frames moved / aged, then always apply that snap.
**Why:** Post-detect seq rejects caused apply=0 / no green tracking.
**Verified by:** `compile()` on dashboard.py

---

## [2026-08-12] — Red track always-newest freshness gates
**Files changed:** `dashboard/camera.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Cameras expose `frame_seq` + `read_into` (reuse buffers). Red aim double-buffers captures, drops pairs older than 80 ms, and aborts MLP/USB if either cam got a newer frame during detect. Detect downsample max_side 480. Status shows `apply` / `drop` counts.
**Why:** Operate only on the newest stereo pair — throw away superseded work instead of steering late.
**Verified by:** `py_compile`; CSICamera API smoke; both-cam detect@480 bench

---

## [2026-08-12] — Live track red laser: cut aim lag
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Red aim now pauses the YOLO detect worker (was contending for CPU/GPU), detects on a downscaled frame (`max_side=640`), skips tiny galvo rewrites, and holds last aim on brief miss/washout. Status shows per-loop detect ms.
**Why:** Intermittent ~0.5 s snaps came from TensorRT still running in Stereo/YOLO mode plus ~77 ms full-res dual-cam red detect.
**Verified by:** both-cam `max_side=640` detect ~ms on 1280×720 synthetic; green still rejected; `py_compile`

---

## [2026-08-12] — Live track red laser button
**Files changed:** `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added `detect_red_laser` (red-channel core centroid; rejects green-dominant blooms) and a Phase 2 **Live track red laser** button that captures both cams, maps stereo red centroids through the MLP, and steers the green galvo beam. No new detection mode — existing Laser/YOLO/Stereo radios unchanged.
**Why:** End-to-end proof with a handheld red pointer without rewriting the tracking pipeline or hitting the YOLO domain gap.
**Verified by:** synthetic red blob detected / green blob rejected by `detect_red_laser`; `py_compile` on touched modules

---

## [2026-08-05] — Multi-range UI: pick cm + Merge & train button

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Phase 1 MLP panel adds 20/25/30 cm radio, saved-range checklist, and **Merge & train 20/25/30**. FOV/Train auto-archive `fov_bounds_XXcm.json`, `sweeps/range_XXcm/`, and `models/range_XXcm.pt`. Merge button runs `merge_csvs` + train when all three are present.
**Why:** User shouldn’t need a CLI runbook to run the multi-range probe.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live detect cadence + multi-range merge tool

**Files changed:** `dashboard/dashboard.py`, `phase2/yolo_detector.py`, `phase1/merge_sweeps.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** YOLO/stereo capture+infer now runs on the detect worker’s own loop (Tk is display-only); skips stereo/YOLO drawing while live aim is active; surfaces sticky batch→sequential YOLO fallback in status. Added `phase1/merge_sweeps.py` to concat per-range `samples.csv` files for a merged 4→2 train. Documented 20/25/30 cm multi-range runbook in `PROJECT_STATUS.md`.
**Why:** Live track was paced by the UI paint timer; multi-range experiment needs a simple CSV merge without a distance MLP input yet.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase2/yolo_detector.py phase1/merge_sweeps.py`; merge_sweeps smoke test (2 tiny CSVs → 2 usable rows)

---

## [2026-08-05] — Live track center: no concurrent YOLO snapshot

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track center starts from the detect-worker stereo track (same as live box) instead of `_snapshot_stereo_matches()` on the aim thread. Aim exceptions now `traceback.print_exc()` to the terminal.
**Why:** Concurrent TensorRT infer on aim + detect worker made Live track center fail; box already avoided this.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Phase 2 next-step recipe card + UI polish

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Phase 2 Tracking panel mirrors Phase 1's recipe card (`_phase2_next_step`, checklist, green Next button highlight); Danger.TButton on Stop actions; stronger phase toggle contrast; section headers/spacing in MLP/Galvo/Tracking panels; consistent italic status labels; camera-unavailable placeholder hint.
**Why:** User wanted a clearer "what to click next" in Phase 2 and overall visual polish without changing behavior.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Dashboard UI clarity pass

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Standardized user-facing camera names to Cam 1/Cam 2; added Phase 2 flow hint and persistent TensorRT engine warning on the Tracking panel; clearer detection mode labels with per-mode descriptions; plain-language latency stage hints; humanized live-track and verify status strings.
**Why:** The dashboard mixed jargon (cam0/cam1, stale pair, obj) and lacked Phase 2 guidance — harder to follow without changing behavior.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Phase 2 runtime speed/accuracy fixes

**Files changed:** `phase2/yolo_detector.py`, `phase2/export_yolo_engine.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Sticky YOLO batch fallback after first failure; engine export sidecar + dashboard provenance warning; stereo capture-time skew gating (50 ms) suppresses stale aim tracks; live aim picks nearest prior stereo target instead of always payload[0].
**Why:** Avoid repeated batch-infer failures, surface non-portable TensorRT engines, reject unsynced frame pairs on moving targets, and stop laser jumping between people.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase2/yolo_detector.py phase2/export_yolo_engine.py`

---

## [2026-08-05] — Max range square = soft ±0.95

**Files changed:** `dashboard/dashboard.py`, `phase1/galvo.py`, `CHANGELOG.md`
**What changed:** Show max range now traces ±0.95 (`SOFT_MAX`) instead of ±0.90.
**Why:** Align placement outline with the real soft galvo limit.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase1/galvo.py`

---

## [2026-08-05] — Live box stays lit (no draw/sense blink)


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Removed the blank-sense duty cycle. Laser box stays on continuously; still updates center/size when stereo matches, holds last path when YOLO drops.
**Why:** Draw/sense made the laser visibly flash on and off.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live box follows YOLO size + blank-sense reacquire


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Box size is YOLO half × local MLP Jacobian (grows/shrinks with the on-screen box) and updates every match — no more frozen lock size. Draw/sense duty cycle (~0.5s lit / ~0.22s blank) lets cameras re-detect so the box can follow when you move.
**Why:** Frozen size ignored bigger YOLO boxes; continuous laser blinded YOLO so the box stayed put after you walked.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live box size fits stereo YOLO via MLP edges


**Files changed:** `dashboard/dashboard.py`, `phase2/stereo_matcher.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Lock-time box size is the MLP distance from stereo YOLO L/R/T/B edge midpoints to the box center (fits the on-screen match rect). FOV×scale is fallback only if MLP span collapses. Placement clips to FOV instead of shrinking toward a point.
**Why:** User wants the laser box to match the YOLO/stereo box size, not a full-frame×FOV guess.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase2/stereo_matcher.py`; `python -m phase2.stereo_matcher`

---

## [2026-08-05] — Live box: P1 only, frozen size, tuned scale


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track box draws only P1 (no multi-pair flicker boxes). Size is measured once at lock (YOLO×FOV×0.65) and frozen; motion only recenters with EMA. Higher motion eps / rewrite interval.
**Why:** Extra stereo matches spawned glitchy extra boxes while moving; full-frame YOLO×FOV overstated size; size was re-estimated every update.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live box size from YOLO×FOV (no edge MLP / no crush-to-point)


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Box size is YOLO pixel fraction × FOV galvo span, not MLP edge probes. Placement never collapses to a point near FOV edges (min half 0.05, nudge center inward). Motion updates use light EMA; rewrite eps raised slightly.
**Why:** Side-steps made edge probes + FOV-fit crush the rect into a single lit point.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live box is acquire-and-lock, not closed-loop chase


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track box locks onto the first stereo match and keeps streaming that galvo path until Stop/disarm. Empty YOLO publishes are ignored (not “person lost”). Path rewrites only when a new match moves past pixel eps.
**Why:** Closed-loop see→draw→see is unstable: the lit box blinds the cameras, so a stationary person looked “lost.” Hold-timeouts were papering over that.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live box holds through brief YOLO dropouts


**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Live track box no longer clears after ~5 empty stereo publishes (~150 ms). It keeps drawing the last rect for 1.5 s of no-match (laser glare often blanks YOLO briefly), and starts from the detect-worker track instead of a second aim-thread YOLO snapshot.
**Why:** Box appeared then vanished with “Stereo — no detections” as soon as the lit outline washed the cameras.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-08-05] — Live track box: center + YOLO size probes


**Files changed:** `dashboard/dashboard.py`, `phase2/stereo_matcher.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track box no longer maps TL/BR corners. It reuses the live-track-center MLP point, estimates half_x/half_y from right/bottom edge-midpoint MLP probes (YOLO size), builds `galvo_rect_from_center`, and soft-fits into FOV. Dropped pad/scale/corner-eps heuristics; rewrite gate is scene-key + min rewrite interval only.
**Why:** Corner MLP + pad/scale was overthought and fought the laser-vs-YOLO domain gap; center aim already works.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase2/stereo_matcher.py`; `python phase2/stereo_matcher.py`

---

## [2026-08-05] — Circle / max range offer laser arm (optional)

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Draw circle and Show max range now pop up “Activate laser?” when the master arm is off. OK arms the beam; Cancel (or activate failure) still runs the galvo pattern blanked. Shared `_try_activate_laser` with the hard-require path used by FOV/train/aim.
**Why:** Visible placement patterns should prompt for the beam without blocking dry-run galvo motion.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-07-29] — Unfreeze live box updates; quieter 12 kpps scan

**Files changed:** `phase1/helios_usb.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Helios `set_pattern_xy` now waits for DAC ready and force-writes updated paths (old non-force updates often left the first box frozen while mirrors hummed). Live box also rewrites when the YOLO stereo bbox moves in pixels, not only when galvo corners jump. Scan rate dropped to 12 kpps / 8 pts per edge.
**Why:** Box didn’t follow the person; continuous scan hummed; pattern USB updates were being skipped.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase1/helios_usb.py`

---

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track box again maps stereo YOLO top-left and bottom-right through the MLP (two inferences) and draws the flat galvo square from that diagonal. Helios box stream slowed to 18 kpps, larger corner epsilon + 80 ms min rewrite so YOLO jitter doesn’t thrash the galvo (humming). Live track center stays on box centers.
**Why:** User wants Option-B-style UL→BR box; 30 kpps rewrites were overdriving a 20 kpps galvo.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

**Files changed:** `dashboard/dashboard.py`, `phase2/stereo_matcher.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track center/box again map stereo YOLO **box centers** through the MLP (Option A, matches Phase 1 laser-dot training). Box outline is a galvo square around that center. Aim fires immediately from the startup person snapshot instead of waiting for the next UI stereo publish. Fixed late-binding `exc` lambdas in aim error handlers.
**Why:** TL/BR corner mapping + waiting for a newer stereo frame made live track look broken after Phase 1 retrain.
**Verified by:** `python -m py_compile dashboard/dashboard.py phase2/stereo_matcher.py`; `phase2/stereo_matcher.py` self-test

---

## [2026-07-29] — Live track box/center snappier at realtime speeds

**Files changed:** `dashboard/dashboard.py`, `phase1/helios_usb.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live aim no longer re-runs YOLO; it consumes the UI stereo match each frame. Box uses fewer Helios edge samples (16 @ 30 kpps), skips tiny corner updates, throttles overlay spam, and Helios defers pattern rewrites until the DAC is ready instead of force-interrupting every tick.
**Why:** Duplicate YOLO + lock contention + dense forced USB rewrites made the living box feel laggy when the target moved.
**Verified by:** `python3 -m py_compile dashboard/dashboard.py phase1/helios_usb.py`

---

## [2026-07-29] — Phase 1 defaults: 2×32 MLP, 25×25 grid, spatial score, next-step UI

**Files changed:** `phase2/mlp_model.py`, `phase1/train.py`, `phase1/laser_detector.py`, `phase1/fov_probe.py`, `phase1/sweep.py`, `phase1/run_sweep.py`, `dashboard/dashboard.py`, `CLAUDE.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** MappingMLP default is now 2 hidden × 32 (~1.3k params) with checkpoint metadata; train uses checkerboard spatial holdout MAE; FOV train grid default 25×25; laser detector returns sub-pixel intensity-weighted core centroids; dashboard Phase 1 recipe card + bright-green Next CTA on the current step (arm → FOV → train → verify).
**Why:** Match teaching capacity to data, score real interpolation, clarify click order, and tighten laser localization for fine aiming accuracy.
**Verified by:** `MappingMLP` param count 1282; synthetic self-test val_loss≈1e-4; spatial split 13/12 on 5×5; laser core centroid on synthetic blob; `py_compile` on touched modules

---

## [2026-07-29] — YOLO aim uses stereo TL/BR → avg / flat square

**Files changed:** `phase2/stereo_matcher.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Live track center/box now map stereo top-left and bottom-right YOLO corners through the MLP, average those galvo points for center aim, and build an axis-aligned galvo square (TL→TR→BR→BL) for the outline — instead of box centers or four independent corner MLP calls.
**Why:** Matches the intended validation geometry (two diagonal stereo pairs + math for the other corners).
**Verified by:** `phase2/stereo_matcher.py` self-test; `python -m py_compile dashboard/dashboard.py phase2/stereo_matcher.py`

---

## [2026-07-29] — Phase 1/2 switcher, Tracking panel, laser verify + aim docs

**Files changed:** `dashboard/dashboard.py`, `CLAUDE.md`, `PROJECT_STATUS.md`, `TROUBLESHOOTING.md`, `CHANGELOG.md`
**What changed:** Header Phase 1 | Phase 2 toggle (persisted in prefs) swaps center stack: Phase 1 keeps MLP/Train (Synthetic check + Verify laser samples); Phase 2 shows Tracking (Live track center/box/Stop) with domain-gap warning. Verify closed-loops held-out laser CSV rows through the MLP. Docs explain YOLO miss after good train (laser vs person centers), Run validation = synthetic-only, and settle vs latency.
**Why:** YOLO aim looked bad after a real FOV train due to domain gap; need a laser-space proof and a clear Phase 2 runtime surface.
**Verified by:** `python -m py_compile dashboard/dashboard.py`

---

## [2026-07-27] — Fix clipped controls inside dashboard panels

**Files changed:** `dashboard/dashboard.py`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Scroll canvas no longer forces panel cards into a short equal-height grid (which hid lower buttons). Content height now follows widget request size with outer scrollbars; mousewheel works when hovering over controls inside the cards.
**Why:** User could not reach everything inside the MLP/Galvo boxes at normal window sizes.
**Verified by:** `python3 -m py_compile dashboard/dashboard.py`

---

## [2026-07-29] — Fit dashboard on one screen, reorder workflow

**Files changed:** `dashboard/dashboard.py`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Removed the scroll-based dashboard layout and switched back to a fixed 2×3 grid sized for one screen. Reordered panels to `Galvo → Camera 1 → Camera 2` on top and `Capture → MLP / Train → Latency` on bottom, moved manual `gx/gy` controls into `Galvo Position`, and compacted the `MLP / Train` card so the full workflow fits without scrolling.
**Why:** User wants the main controls visible at once and arranged in the order they are actually used.
**Verified by:** `python3 -m py_compile dashboard/dashboard.py`

---

## [2026-07-27] — Hard laser master arm (approve ON / instant OFF)

**Files changed:** `dashboard/dashboard.py`, `phase1/galvo.py`, `phase1/fov_probe.py`, `TROUBLESHOOTING.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Laser checkbox is a master arm: enabling asks for confirmation; OFF immediately blanks the beam even during FOV/train/circle/aim. FOV, train, and YOLO aim no longer auto-enable the laser. Circle/soft-box follow live arm state each frame (no mid-pattern restore-on).
**Why:** Safety — beam must never stay on without explicit approval, and OFF must hard-kill regardless of other jobs.
**Verified by:** `py_compile` on changed modules.

---

## [2026-07-27] — Dashboard UI visual refresh

**Files changed:** `dashboard/dashboard.py`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Replaced the gray flat tkinter look with a cohesive light control-panel theme: teal accent cards with header strip, branded top bar, styled ttk buttons/entries, muted detection-mode bar, and consistent DejaVu Sans typography/status colors.
**Why:** Make the debug dashboard read as a real UI instead of default gray widgets.
**Verified by:** `python3 -m py_compile dashboard/dashboard.py`

---

## [2026-07-27] — YOLO center aim + box outline laser tests

**Files changed:** `dashboard/dashboard.py`, `phase2/stereo_matcher.py`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** MLP panel gained **Aim YOLO center** and **Draw YOLO box** (plus Stop). Both snapshot the current stereo frames, match person P1, run MappingMLP, and drive the galvo (laser ON). Center aims at stereo box centers; box traces TL→TR→BR→BL outline twice. Added stereo helpers for normalized XY and corner MLP inputs.
**Why:** Post-train validation — see how YOLO image points map into real space with a stationary scene.
**Verified by:** `py_compile` on changed modules; `phase2/stereo_matcher.py` self-test (centers + 4 corner inputs).

---

## [2026-07-27] — FOV expand path, max-range box, ETAs, scrollable UI

**Files changed:** `phase1/fov_probe.py`, `phase1/galvo.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** FOV detect now expands outward along ±X/±Y (coarse step + local refine) then walks corners, avoiding center-thrashing binary midpoints. Galvo panel gained **Show max range** (soft ±0.90 square via ramped `draw_soft_box`). Live ETA on FOV/train status; dashboard is scrollable with lower minsize so controls stay reachable without fullscreen.
**Why:** Faster/clearer FOV probing, safer placement preview for aiming the rig, and usable UI at normal window sizes.
**Verified by:** mock FOV expand probe (43 probes, inset bounds match synthetic rect); mock soft-box trace; `py_compile` on changed modules.

---

## [2026-07-27] — FOV detect uses edge/corner binary search

**Files changed:** `phase1/fov_probe.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Replaced the coarse FOV grid with binary searches on ±X/±Y edges from center, then per-corner verify/pull-in. Saved `fov_bounds.json` now includes SW/SE/NE/NW corner coords.
**Why:** User wants exact camera-visible limits at each corner instead of sampling a dense grid of points.
**Verified by:** mock FOV probe with rectangular visibility; `py_compile`.

---

## [2026-07-27] — Dashboard FOV detect + train-at-range

**Files changed:** `phase1/fov_probe.py`, `phase1/galvo.py`, `phase1/sweep.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`
**What changed:** Added both-camera FOV probe (`FOV detect`) that stores a training box in `/mnt/ssd/data/fov_bounds.json`. Galvo moves use ramped `slew_to` with soft ±0.95 limits. Dry-run sweep replaced by FOV detect; MLP panel gained safe set-position + **Train MLP at this range** (10×10 grid → `train_model` → reload weights).
**Why:** Collect a real single-range training grid from the dashboard without CLI, without hard-jumping the galvos.
**Verified by:** `py_compile` on changed modules; mock `slew_to` + synthetic FOV probe smoke test.

---

## [2026-07-27] — ILDA laser channel probe (no GPIO rewire)

**Files changed:** `phase1/helios_usb.py`, `phase1/galvo.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `CHANGELOG.md`
**What changed:** Laser control stays on Helios→ILDA→galvo PCB. Added ILDA channel mapping (`intensity`/`green`/`green+i`/`all`/`shutter`) + Invert, and a **Probe channels** button that dwells on each mapping so the PCB GREEN feed can be identified. Default channel is `intensity`.
**Why:** Board test mode proves the laser path; computer mode must drive the correct ILDA line (often intensity, sometimes inverted) without moving wires to Jetson GPIO.
**Verified by:** `py_compile` on changed modules.

---

**Files changed:** `phase1/laser.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added Jetson GPIO laser driver (40-pin **pin 7** / PQ.06 via `gpiod`). Dashboard Laser ON drives GPIO TTL (and still asserts Helios color). Documented that galvo PCB GREEN is often an external TTL input that Helios cannot switch.
**Why:** Helios ILDA color did nothing while board test mode worked — laser was wired to PCB 5V/GND/GREEN, not a Helios-driven output.
**Verified by:** `gpiod` toggle on offset 106; `py_compile` on changed modules.

---

**Files changed:** `phase1/helios_usb.py`, `phase1/galvo.py`, `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Laser ON now drives full RGB+intensity (not green-only), keeps shutter open, and continuously re-streams hold frames like Helios test software. Longer ~40 ms frames; SDK-style open (drain IN, FW query).
**Why:** Dashboard Laser ON did nothing while Helios test mode worked — likely under-driven color/blanking and no continuous stream.
**Verified by:** `py_compile`; live toggle smoke test with Helios exclusive open.

---

**Files changed:** `phase1/helios_usb.py`, `phase1/galvo.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`, `CLAUDE.md`
**What changed:** Laser enable now drives ILDA green + intensity (TTL high-on for Quarton VLM-520-62T). Dashboard Galvo panel has a **Laser ON** checkbox (default off); circle/sweep hold frames respect laser state; laser blanks on close.
**Why:** Step 8 laser bring-up — turn the green beam on from the dashboard once TTL is plugged into Helios.
**Verified by:** `py_compile` on changed modules; dashboard relaunched with Laser ON control.

---

**Files changed:** `phase1/helios_usb.py`, `phase1/galvo.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`, `TROUBLESHOOTING.md`, `CLAUDE.md`
**What changed:** Implemented real Helios DAC USB driver (pyusb) and `HeliosGalvoDriver`. Dashboard Galvo panel auto-opens Helios when present, adds **Draw big circle** (slow ±0.85 radius, laser blanked), and enables the Galvo panel by default. Documented USB udev rule + correct `DISPLAY=:0`.
**Why:** Step 7 galvo bring-up — verify mirrors move from code before Phase 1 sweep.
**Verified by:** Helios smoke test (corners + 4 s circle); `py_compile` on changed modules; dashboard launched with Galvo panel.

## [2026-07-01] — MLP training script with synthetic CSV validation

**Files changed:** `phase1/train.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added `phase1/train.py` — loads Phase 1 `samples.csv`, trains `MappingMLP`, saves weights to `/mnt/ssd/models/mapping_model.pt` and metrics to `training_summary.json`. Supports `--synthetic` (known mapping for offline validation), `--self-test`, and real CSV when sweep data exists. Dashboard MLP panel shows last training summary, Reload model, and Run validation (checks embedded synthetic cases).
**Why:** Start Step 10 MLP training; validate the full train→save→dashboard inference path before real sweep data is collected.
**Verified by:** `python phase1/train.py --self-test` (val_loss≈0.00002); dashboard validation cases max_err<0.005; `py_compile` on changed modules.

## [2026-07-01] — Per-stage latency breakdown panel

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Latency Breakdown panel (Panels menu, slot 1×1) shows smoothed EMA timings for camera read, YOLO batch, and MLP inference separately. Camera read is timed around `read_frames_parallel`; YOLO batch around `detect_frames`; MLP on manual Run Inference. Panel enabled by default.
**Why:** Step 12 latency measurement — isolate pipeline stages instead of only end-to-end camera-card readout.
**Verified by:** `py_compile` on `dashboard/dashboard.py`.

## [2026-07-01] — Phase 1 sweep/capture/log skeleton

**Files changed:** `phase1/galvo.py`, `phase1/log.py`, `phase1/sweep.py`, `phase1/run_sweep.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added Phase 1 pipeline skeleton: mock/Helios galvo drivers, grid sweep runner (move → capture → laser detect → CSV log), session manifest under `/mnt/ssd/data/sweeps/`, and CLI `run_sweep.py`. Dashboard Galvo panel shows mock position and can run a 3×3 dry-run sweep against live camera frames.
**Why:** Prepare sweep/capture/log structure before galvo hardware arrives; verify end-to-end data flow from the dashboard and CLI.
**Verified by:** `python phase1/run_sweep.py --no-cameras --steps-x 2 --steps-y 2` writes `samples.csv` + `session.json`; `py_compile` on all new modules.

## [2026-07-01] — Relax stereo matcher for real camera layouts

**Files changed:** `phase2/stereo_matcher.py`, `CHANGELOG.md`
**What changed:** Replaced hard disparity-direction check with dual-ordering greedy match (tries cam0-left and cam1-left). Matching now uses vertical box overlap + height similarity instead of strict row alignment. Status line shows per-camera detection counts and a debug hint when both cameras detect but no pair forms.
**Why:** Live testing with a single person failed to match — likely wrong assumed camera order and/or imperfect vertical alignment between CSI modules.
**Verified by:** `python -m phase2.stereo_matcher` passes forward and reversed-layout cases.

## [2026-07-01] — Stereo matching with dashboard overlay mode

**Files changed:** `phase2/stereo_matcher.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added greedy stereo matcher (row alignment + box size + horizontal disparity). Dashboard detection controls now include a "Stereo match" mode that draws color-coded pair IDs (P1, P2, …) on matched detections and red boxes on unmatched ones; status line reports match count.
**Why:** First Phase 2 software step — verify left/right YOLO detections pair correctly before wiring MLP inference.
**Verified by:** `python phase2/stereo_matcher.py` self-test passes; dashboard imports cleanly.

## [2026-07-01] — Fix CSI pipeline: leaky queue args broke GStreamer

**Files changed:** `dashboard/camera.py`, `CHANGELOG.md`
**What changed:** Split `_LEAKY_QUEUE` into separate `gst-launch-1.0` arguments (`queue`, `max-size-buffers=1`, …) instead of one space-joined string.
**Why:** Cameras failed to open with "no frames received" — GStreamer treated the whole string as a single invalid element name.
**Verified by:** `CSICamera.open()` and `read()` succeed for sensor-id 0 and 1.

## [2026-07-01] — Live latency readout on camera cards

**Files changed:** `dashboard/camera.py`, `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Each camera card shows a smoothed end-to-end latency (capture → display) in the top-right of the panel, color-coded green/yellow/orange/red.
**Why:** Make active pipeline lag visible during bring-up and tuning.
**Verified by:** `py_compile` on changed modules.

## [2026-07-01] — Low-latency CSI capture and batch-2 YOLO stereo inference

**Files changed:** `dashboard/camera.py`, `dashboard/dashboard.py`, `phase2/yolo_detector.py`, `phase2/export_yolo_engine.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`, `TROUBLESHOOTING.md`
**What changed:** CSI pipelines now use leaky single-buffer GStreamer queues and per-camera reader threads that always keep the latest frame; dashboard reads both cameras in parallel. YOLO `detect_frames` issues one batch predict for stereo; added `phase2/export_yolo_engine.py` to rebuild the TensorRT engine with `batch=2`.
**Why:** Reduce preview/control latency from frame queueing, sequential capture, and duplicate GPU kernels.
**Verified by:** `py_compile` on changed modules; `export_yolo_engine.py` run on Jetson — engine rebuilt with input shape `(2, 3, 640, 640)`; batch `detect_frames` smoke test passes.

## [2026-07-01] — Saturated-spike laser path for distant dots

**Files changed:** `phase1/laser_detector.py`, `dashboard/capture.py`, `CHANGELOG.md`
**What changed:** Added a second detection path for near-white saturated laser blooms (G≈255, low green excess) scored by local contrast; captures now also save `cam*_raw.png` before overlays.
**Why:** At 180 cm the laser on the framed photo saturates to white — green-excess-only detection missed it entirely.
**Verified by:** User capture `20260701_155034_180cm` now detects at (832,631), 11.7 px from manual mark; prior green-background synthetics still pass.

## [2026-07-01] — Fix camera feed not restoring after Show feed toggle

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Re-enabling "Show feed" now immediately redraws the latest frame; hiding uses a blank PhotoImage instead of `image=""` so Tk can accept new frames again.
**Why:** Unchecking then re-checking Show feed left the panel stuck on "Feed hidden".
**Verified by:** `py_compile` on dashboard module.

## [2026-07-01] — Dashboard capture panel for laser debugging

**Files changed:** `dashboard/capture.py`, `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Added a Capture panel with distance/notes fields, click-to-mark on camera feeds (red crosshair), and full-resolution PNG + metadata.json export to `/mnt/ssd/data/captures/`.
**Why:** At longer range (e.g. 180 cm) the laser dot can be missed; saved frames with manual marks let us tune detection against real data.
**Verified by:** Synthetic frame saved with detection + manual mark metadata; dashboard module imports cleanly.

## [2026-07-01] — Laser detection robust on green backgrounds

**Files changed:** `phase1/laser_detector.py`, `CHANGELOG.md`
**What changed:** Laser dot scoring now uses green excess (G − max(R, B)) plus local contrast against a blurred neighborhood, with morphological opening to reject uniform green patches and background clutter.
**Why:** On green backgrounds the old detector picked the brightest green blob (often not the laser) and sometimes missed the dot entirely.
**Verified by:** Synthetic green-background scenarios including noisy uniform green and large green false-positive blobs.

## [2026-07-01] — Per-camera feed visibility toggles

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Added a "Show feed" checkbox on each camera panel to hide or show that feed. Hidden feeds show a placeholder; detection skips hidden cameras to save GPU.
**Why:** Lets the user focus on one camera at a time during bring-up and testing.
**Verified by:** Dashboard module imports cleanly; visibility state gates display and detection paths.

## [2026-07-01] — YOLO detections limited to person class

**Files changed:** `phase2/yolo_detector.py`, `CHANGELOG.md`
**What changed:** YOLO inference now passes `classes=[0]` so only COCO "person" bounding boxes are returned and drawn.
**Why:** Runtime targeting is person-only; other COCO classes were noise on the camera feeds.
**Verified by:** `classes=[0]` is the standard Ultralytics filter for person-only detection on YOLOv8n COCO weights.

## [2026-07-01] — Detection mode toggle (YOLO vs laser scan) on dashboard

**Files changed:** `phase2/yolo_detector.py`, `phase1/laser_detector.py`, `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added YOLO TensorRT wrapper with shared-engine dual-camera API, green laser dot detector, and a dashboard "Detection Mode" panel with YOLO / Laser scan radio toggle. Camera feeds now show YOLO bounding boxes or a yellow box around the detected laser dot.
**Why:** Intermediate bring-up step to visually verify object detection and laser dot detection on both CSI feeds before wiring the full runtime pipeline.
**Verified by:** Synthetic laser dot detected at (640, 360); YOLO `detect_frames` runs on two frames via shared engine; dashboard module imports cleanly.

## [2026-06-24] — CSI capture via gst-launch (venv OpenCV has no GStreamer)

**Files changed:** `dashboard/camera.py`, `TROUBLESHOOTING.md`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Replaced OpenCV `VideoCapture` with a `gst-launch-1.0` subprocess + raw BGR frame reads, because pip `opencv-python` in the venv reports `GStreamer: NO` while `gst-launch-1.0 nvarguscamerasrc` works. Documented `UU` at I2C `0x10` as successful camera detection.
**Why:** Cameras were electrically up (`i2cdetect` → `UU`) but dashboard still failed to open sensors.
**Verified by:** `CSICamera.open()` and `read()` succeed for sensor-id 0 and 1 at 640×480.

## [2026-06-24] — Fix dashboard import when run as script

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`
**What changed:** Changed `from dashboard.camera import CSICamera` to `from camera import CSICamera` so `python dashboard/dashboard.py` works (running a file inside `dashboard/` makes Python treat `dashboard.py` as the `dashboard` module, not a package).
**Why:** User hit `ModuleNotFoundError: No module named 'dashboard.camera'; 'dashboard' is not a package`.
**Verified by:** Import succeeds; only remaining startup failure without `DISPLAY` is the expected tkinter display error.

## [2026-06-24] — CSI camera feeds on debug dashboard

**Files changed:** `dashboard/camera.py`, `dashboard/dashboard.py`, `TROUBLESHOOTING.md`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added `CSICamera` (nvarguscamerasrc + GStreamer via OpenCV) and replaced the Camera 1/2 placeholder panels with live preview labels that refresh at ~30 FPS. Graceful error text when a sensor cannot be opened. Documented CSI bring-up (jetson-io overlay, GStreamer smoke test) in troubleshooting.
**Why:** Two IMX219 CSI cameras are connected; the dashboard should show live feeds as soon as the kernel exposes them.
**Verified by:** Module imports cleanly; open failure path tested when no `/dev/video*` devices present; GStreamer reports `No cameras available` until jetson-io overlay is applied.

## [2026-06-23] — Troubleshooting doc for bring-up tips

**Files changed:** `TROUBLESHOOTING.md`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added a troubleshooting guide with a standard entry format (Situation / Symptoms / How to make it work / Notes). Documented the `DISPLAY=:1` fix for running the tkinter dashboard from Cursor/SSH, plus venv bring-up and dashboard sanity checks.
**Why:** Capture working fixes so future sessions don't rediscover the same display and startup issues.
**Verified by:** `export DISPLAY=:1` + `python dashboard/dashboard.py` confirmed working by user on Jetson desktop display `:1`.

## [2026-06-23] — Debug dashboard with MLP I/O panel

**Files changed:** `dashboard/dashboard.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added a tkinter debug dashboard with a 3×2 grid of panels. The MLP I/O panel loads `MappingMLP`, accepts normalized stereo coordinates, runs inference, and displays gx/gy. Five hardware-dependent panels are greyed-out placeholders.
**Why:** Provide a live debug UI for MLP inference before cameras and galvo hardware are connected.
**Verified by:** Model loads with random weights when `mapping_model.pt` is absent; dummy inference on `(0.5, 0.5, 0.5, 0.5)` returns gx/gy; `dashboard.py` parses and imports cleanly.

## [2026-06-23] — MLP skeleton for Phase 2 mapping model

**Files changed:** `phase2/mlp_model.py`, `CHANGELOG.md`, `PROJECT_STATUS.md`
**What changed:** Added `MappingMLP` — a 4→2 PyTorch MLP with three 64-neuron ReLU hidden layers, plus `save()` and `load()` methods. Included a `__main__` block that runs a dummy forward pass.
**Why:** Step 4 of the build sequence — establish the mapping model architecture before Phase 1 training data collection.
**Verified by:** Ran `python phase2/mlp_model.py` on dummy input `(1, 4)`; output shape confirmed `torch.Size([1, 2])`.

## [2026-06-22] — Initial Jetson environment setup

**Files changed:** None (environment setup, no code files yet)
**What changed:** Installed and verified the full Python stack on the Jetson NVMe SSD inside a venv. Exported YOLOv8n to a TensorRT FP16 engine.
**Why:** Pre-hardware software environment needed to be established before cameras and laser arrive.
**Verified by:** `torch.cuda.is_available()` → True; YOLOv8n TensorRT engine loaded and ran inference on dummy input successfully.
