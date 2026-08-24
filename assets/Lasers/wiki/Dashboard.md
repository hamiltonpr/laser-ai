**Phase 1 (Training) specific:**

- **Galvo sweep progress** — which grid positions have been visited vs. remain, visualized as a 2D heatmap of the galvo coordinate space. Immediately shows you if coverage has holes or if the sweep got stuck.
- **Laser dot detection confidence** — per-frame: was the dot found? What was its centroid? What was the blob size/brightness? If detection starts failing (dot too dim, ambient light changed), you see it immediately rather than silently collecting garbage samples.
- **Training loss curve** — live MSE as training epochs run. Flat loss = converged or stuck. Spiking loss = outlier data or bad learning rate.
- **Sample collection rate** — samples/minute. If it drops, something upstream is bottlenecking.
- **Dataset size & coverage** — total samples collected, and how many per region of the galvo space (are you oversampling the center and undersampling corners?).

**Phase 2 (Runtime) specific:**

- **Detection confidence scores** — YOLO's confidence for each detected object. Low confidence = the model is guessing, which will make your MLP inputs noisy.
- **Stereo match status** — did the same object get found in both cameras? If not, the whole pipeline stalls. A simple green/red indicator per class.
- **MLP input vs. output monitor** — exactly what you said: the raw (x1,y1,x2,y2) going in and the (gx,gy) coming out. Useful to spot if coordinates are drifting or hitting clipping bounds (0 or 4095).

**Both phases:**

- **Pipeline stage timing** — per-stage latency in real time. Even in training/debug mode, knowing which stage is slow helps. A bar chart updating each cycle.
- **Error/exception log** — last N exceptions with timestamps and which layer threw them. Beats scrolling a terminal.
- **Galvo command vs. actual** — if you ever add feedback from the galvo (some drivers report position), this is the gap between what you commanded and where it went. Even without feedback, showing the commanded position on a 2D scatter over time reveals drift or oscillation patterns.
- **Camera sync indicator** — are both frames from the same timestamp? A simple delta between frame timestamps. If cameras drift out of sync, this is where you'll first see it.

### Toggleability Architecture

Your instinct here is exactly right. The way to handle this cleanly is a **panel registry** — each panel has:

- An enable/disable toggle
- A declared "performance cost" tag (high/medium/low)
- An update rate slider (update every N frames instead of every frame)

The camera feed panels are the big offenders (raw frame data over whatever transport you're using to the dashboard). Everything else — numbers, coordinates, timing, loss curves — is trivially cheap. So the practical tiers are:

- **Heavy** (toggle off first): raw camera feeds with overlays
- **Medium**: training loss curve live updates, dataset coverage heatmap
- **Light** (almost always on): coordinates, error log, stage timing, sync indicator