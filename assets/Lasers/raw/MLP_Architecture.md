# MappingMLP — Architecture & Design Justification

**Purpose:** Document the design choices behind the Phase 1 mapping model (`MappingMLP`),
the reasoning for each, and the concrete experiments that validate (or improve) those
choices with evidence rather than assertion.

**Model role:** Learns the mapping `(x1, y1, x2, y2) → (gx, gy)` — stereo pixel
coordinates to galvanometer aiming angles. This is the heart of the system; it replaces
manual stereo calibration with a learned warp.

---

## 1. Current Architecture

```
Linear(4  → 64) → ReLU
Linear(64 → 64) → ReLU
Linear(64 → 64) → ReLU
Linear(64 → 2)            # no activation — raw galvo output
```

| Layer            | Shape    | Parameters |
| ---------------- | -------- | ---------- |
| Linear 1 + ReLU  | 4 → 64   | 320        |
| Linear 2 + ReLU  | 64 → 64  | 4,160      |
| Linear 3 + ReLU  | 64 → 64  | 4,160      |
| Linear 4 (output)| 64 → 2   | 130        |
| **Total**        | —        | **~8,770** |

- **Inputs (4):** `(x1, y1, x2, y2)` — target center in each camera, normalized to 0–1.
- **Outputs (2):** `(gx, gy)` — galvo aiming angles. (Option A: center-point only, no
  distance. Adding depth later makes this `output_size=3`.)
- **Naming note:** "4 layers" by weight-matrix count = "3 hidden layers" by hidden-layer
  count. Same network, two conventions.

---

## 2. What Governs the Right Size

Model capacity should match **(a)** the complexity of the target function and **(b)** the
amount of available data. Bigger is *not* safer.

**The target function is easy.** `(pixels) → (galvo angles)` is a smooth, low-dimensional
(4→2), continuous calibration warp — lens distortion + perspective + mounting offsets.
No discontinuities, no high-frequency detail.

**The dataset is modest.** A few thousand grid samples from the Phase 1 sweep.

A smooth function + limited data means a *small* network is the principled choice. An
oversized network can memorize the exact grid points and then interpolate poorly at the
in-between positions runtime actually requires — degrading the one thing that matters.

---

## 3. Sizing Trade-offs

| Size   | Example            | ~Params   | Pros                                                              | Cons (this problem)                                                                 |
| ------ | ------------------ | --------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Small  | 2 hidden, 32 wide  | ~1,300    | Less overfitting; better interpolation between points; simple     | May underfit if the warp is unexpectedly complex                                    |
| Medium | 3 hidden, 64 wide  | ~8,800    | Comfortable capacity margin; robust default; still tiny           | Mild overkill; more params to overfit given limited data                            |
| Large  | 4–5 hidden, 128+   | 50k–200k+ | Capacity for genuinely complex mappings                           | No complex mapping exists here; real overfit risk; can *hurt* grid-to-grid interp   |

---

## 4. Justification of Each Choice

### Activation — ReLU
- **Why:** Simple, fast, no vanishing-gradient issues, universal default. The non-linearity
  is what lets stacked `Linear` layers represent a *curved* surface instead of collapsing
  into a single straight-line mapping.
- **Caveat:** ReLU produces a piecewise-linear (faceted) surface; the true mapping is
  smoothly curved. Smooth activations (**Tanh**, **GELU**) can interpolate calibration
  curves slightly more cleanly, sometimes with fewer neurons.
- **Verdict:** Sound starting default. Tanh/GELU is a legitimate experiment, not a settled
  win. The output layer correctly has **no** activation so raw galvo values pass through.

### Depth — 3 hidden layers
- More depth than this function needs. Depth pays off for *compositional* functions; a
  calibration warp is not strongly compositional. Two hidden layers would very likely
  suffice; even one wide layer can (universal approximation). Extra depth is harmless at
  this scale but isn't earning its keep.

### Width — 64 neurons
- Generous for 4 inputs. 16–32 is likely plenty for a function this smooth. 64 provides
  margin at negligible cost.

### Overall verdict
The current 3×64 net is a **safe, slightly over-provisioned default**. It will work. The
strongest reason to consider shrinking is **generalization** (not speed): with a smooth
function and limited data, a smaller net may interpolate *better*, not just equally.

---

## 5. Is Architecture the Right Place to Optimize?

**No — architecture is not the bottleneck.** Ranked by impact on real targeting accuracy:

1. **Domain gap (dominant risk):** Training uses laser-dot centroids; runtime uses YOLO
   bounding-box centers. This systematic mismatch outweighs any width/depth/activation gain.
2. **Data coverage:** How well the Phase 1 grid samples the working volume.
3. **Output scaling / conditioning:** Galvo targets must be normalized for training, not
   just inputs, or MSE is poorly conditioned.
4. **Validation method:** Use a *spatial* holdout (train on some galvo regions, test on
   unseen ones) to measure genuine interpolation.
5. **Architecture tweaks:** Real but marginal next to the above.

Architecture tweaks are cheap to test, so they're still worth running — partly because the
*results* are good evidence, and partly because a smaller net may win.

---

## 6. Recommended Bake-off (Evidence, Not Assertion)

Run on identical Phase 1 data, scored in **real galvo units (or mm at a known distance)**
against a **spatial holdout**:

| Variable      | Variants to test                  |
| ------------- | --------------------------------- |
| Width         | 64 vs 32 vs 16                    |
| Depth         | 3 hidden vs 2 hidden              |
| Activation    | ReLU vs Tanh vs GELU              |
| Regularization| + light weight decay; early stop  |

**Expected outcome:** a smaller, possibly smoother network ties or beats the current 3×64.
Reporting "we tested and chose the smallest model that holds accuracy" is a stronger,
more defensible result than "we picked 64 to be safe."

This same bake-off harness also serves the separate **MLP vs. polynomial regression**
comparison.

---

## 7. Key Takeaways

- Capacity should match function complexity **and** data volume; here both say *small*.
- ReLU is a fine default; its piecewise-linear surface is the only mild mismatch with a
  smooth warp — worth a Tanh/GELU experiment.
- The current 3×64 net works; 2×32 is a strong candidate to tie or beat it on
  generalization.
- The real accuracy levers are the domain gap, data coverage, output scaling, and spatial
  validation — not the architecture.
- Decide architecture by bake-off, measured in physical units against a spatial holdout.
