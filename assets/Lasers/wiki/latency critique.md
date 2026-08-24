Going through Latency.md with the same critical eye. There's some good thinking here but several numbers don't survive scrutiny, and a few stages are missing entirely.

### What's solid

The table format — stage by stage with explicit numbers — is the right way to think about a real-time system. Most hobby projects don't even attempt this. Calling out the difference between electronic propagation (microseconds) and mechanical inertia (milliseconds) is correct. The general shape is right: capture dominates, inference is the second biggest chunk, mechanical motion is non-trivial, everything else is noise.

### The holes

**1. The 33 ms capture number is right for the wrong reason.**

33 ms is "one frame at 30 FPS" (1000/30 = 33.3). That's the _frame interval_, not the capture-and-transfer latency. These are different things:

- _Frame interval_ is how often a new frame arrives. At 30 FPS, every 33 ms.
- _Capture latency_ is how long from "photons hit the sensor" to "buffer is available to software." This depends on exposure time + sensor readout + transfer time.

For an IMX219 at 1280×720 over CSI, the actual capture-to-buffer latency is roughly: exposure time (variable, often 5–20 ms in normal lighting) + sensor readout (~10–15 ms) + minimal CSI transfer time. So real capture latency is closer to 15–35 ms depending on exposure, and it's _bounded by but not equal to_ the frame interval.

More importantly, the doc references "MJPEG over USB" which doesn't apply — CSI cameras don't use MJPEG, and there's no USB in the camera path. Either the latency document is describing a different camera setup than the parts list specifies, or the numbers were derived from a USB-MJPEG reference and copy-pasted in. Either way, this row is conceptually muddled even though the 33 ms ballpark happens to be approximately right.

**2. There's no row for "waiting for the next synchronized frame pair."**

Even if individual frame capture is fast, you have _two_ cameras that aren't hardware-synced (covered in the hardware review). At runtime you're waiting for both buffers to arrive, and they can be offset by up to a full frame interval. Worst case you add another 16–33 ms here that the table doesn't account for. Best case (well-managed software triggering) you add 1–5 ms of jitter.

This is a real latency line item: **inter-camera sync / pair assembly: 5–30 ms**, not currently in the table.

**3. The 8 ms TensorRT inference is for one camera, not two.**

YOLOv8n at FP16 on Jetson Orin Nano runs at roughly 6–10 ms per 640×640 image. The table lists 8 ms as a single line item, but you have two camera streams to process. Options:

- _Sequential inference_: 8 ms × 2 = 16 ms
- _Batched inference (batch=2)_: ~10–13 ms (some speedup over sequential but not linear)
- _Two concurrent inference contexts_: in theory parallel, in practice limited by GPU contention; realistically 10–14 ms

The doc seems to assume "one inference covers both cameras" which only works if you batch them, and even then it's not 8 ms. Real number is **10–14 ms** for the dual-camera case, regardless of strategy.

**4. The 2.0 ms "High-Res Crop & Refine" stage is unexplained.**

It's labeled "Fast OpenCV geometric math tracking on the small native crop" which is vague. What's actually being computed here? If it's just extracting the bbox center from YOLO output, that's microseconds, not 2 ms. If it's running OpenCV cornerSubPix or similar refinement on a crop, that takes longer and depends heavily on the crop size and refinement window.

This row exists in Latency.md but the operation isn't described in Software_Design.md's layer breakdown. Either it's redundant with Layer 4's MLP input prep (which the software doc puts at ~zero time), or it's a separate refinement step that should be documented in the software layers too. As written, 2 ms is a guess without a defined operation behind it.

**5. The 0.5 ms MLP inference is plausible but undertimed for what's described.**

A tiny MLP (a few thousand parameters) on Jetson CPU runs in microseconds, not 500 µs. 0.5 ms is fine as a budget, but it implies the model is bigger than the doc claims, or that the time includes Python overhead (which is real and easy to underestimate — `torch.load`-ing the model, moving tensors to/from device, etc.).

In practice, if you implement this naively in Python with PyTorch on CPU, you'll likely see 1–3 ms per inference call due to framework overhead, not the model itself. If you implement it carefully (pre-allocated tensors, no Python-level loops, possibly compile to TorchScript or ONNX), 0.5 ms or less is achievable. This row depends on implementation discipline that isn't specified anywhere.

**6. The 1.0 ms "Helios USB DAC Write" misses what the Helios actually does.**

The Helios DAC isn't a one-shot writer — it's a _continuous point streamer_. You don't write one coordinate and have the galvo move there; you write a buffer of points and the DAC plays them out at a configured rate (typically 20–40 kpps). The relevant latency isn't "write time" — it's the gap between when your software updates the target and when the DAC catches up to the new buffer.

Helios has an internal buffer of up to 4096 points, and it consumes them at the streaming rate. If your buffer is, say, 60 points and the rate is 30 kpps, the buffer empties in 2 ms — meaning your software update takes effect 0–2 ms later, depending on where in the buffer the DAC is currently reading.

So this row should really be:

- **USB transfer of new point buffer**: ~0.5–1 ms
- **DAC buffer playout delay (worst case)**: ~1–3 ms

Combined more like **2–4 ms**, not 1.0 ms. Not a huge difference, but it's structurally wrong about how the hardware works.

**7. The 2.5 ms galvo motion is optimistic for tracking jumps.**

"Average physical flight and settling time for the 20kpps mirror motors to swing across a standard tracking frame arc" — sure, _if_ the arc is small. Galvo settling time depends strongly on step size:

- Small step (within a degree or two): 0.5–1 ms to within 1% settling
- Medium step (5–10°): 2–4 ms
- Large step (full workspace, 20–40°): 5–10 ms or more

If your tracking target jumps significantly between frames — which it will for fast-moving objects or scene changes — you're in the medium-to-large step regime, not the small-step regime. And this is for a _known-spec_ galvo. For the unknown $109 Amazon galvo, settling time could be anywhere from 2 ms to 10+ ms, and you can't predict it without testing.

Honest range: **2–8 ms** depending on step size, with a real risk that the cheap galvo is worse than spec.

**8. There's no row for laser blanking / on-off latency.**

The Quarton laser has TTL modulation, which is fast (microseconds), so this is genuinely negligible. But for _drawing a box around the target_ (per the software design), the laser is being switched on and off rapidly during the path-tracing, and the on-off behavior of the laser is part of the visible output. Worth at least a "negligible" line for completeness.

**9. There's no row for software glue, scheduling, and Python overhead.**

This is the silent killer in real-time Python systems. Between each numbered stage in your table, there's:

- Python function calls (microseconds each, add up)
- GIL contention if you're using threads
- Frame buffer copies between OpenCV and TensorRT (1–3 ms each if not zero-copy)
- Tensor-to-numpy conversions
- Scheduling jitter from the Linux kernel (~1–5 ms worst case on a non-RT kernel)

For a budget that adds up to 48.6 ms, you should add **5–10 ms of "glue and scheduling overhead"** as a real line item, or accept that the actual end-to-end will be 10–20% higher than the sum of the stages.

**10. The "end to end" framing has a conceptual issue.**

The 48.6 ms total is described as "reaction time from camera input to laser output." But:

- Camera input is itself delayed from real-world events by half the exposure time on average (the sensor integrates light over the exposure window, so the "moment captured" is the midpoint of exposure, which is 2–10 ms before the frame arrives)
- Laser output reaching the target is essentially instantaneous (speed of light) so no addition needed at the back end

So real "real-world event → laser at new position" latency is more like the table total + half-exposure + sync wait + the corrections above. Honest end-to-end estimate is **75–110 ms**, not 48.6 ms.

That sounds bad but it's actually still fine for most of your applications. A person walking at 1 m/s moves 7–11 cm in that window. A target at rest is targeted instantly. Mosquito tracking (if you ever got there) needs to be 10× faster than this to work. The number just needs to be honest.

### What I'd add or change

A more realistic latency table for this system would look something like:

|Stage|Honest Estimate|Notes|
|---|---|---|
|Sensor exposure midpoint to readout complete|10–20 ms|depends on lighting|
|CSI transfer & buffer ready|1–3 ms||
|Inter-camera sync wait|5–30 ms|software-synced pair, can be reduced with hardware sync|
|YOLOv8n inference, both cameras (batched)|10–14 ms|TensorRT FP16|
|Detection postprocess + stereo match + bbox center extraction|2–4 ms||
|MLP inference (well-implemented)|0.5–2 ms|depends on Python overhead|
|Path build + Helios buffer prep|1–2 ms||
|Helios USB transfer + buffer playout delay|2–4 ms|worst-case buffer position|
|Galvo settle (medium step)|2–6 ms|step-size dependent|
|Python/OS scheduling overhead|5–10 ms|distributed across the pipeline|
|**Honest end-to-end**|**40–95 ms**|typical ~60–75 ms|

This is a wider range than the current table but it reflects the actual variability of the system. The 48.6 ms number is achievable on a _good_ run with everything optimized; the 90+ ms number is what you'll see when something is slightly off (Python GC pause, large galvo step, sync slip). Both are real.

### Structural changes I'd make

A few things about how the latency analysis is organized:

- **Separate "per-frame minimum" from "end-to-end"**. The minimum is set by capture (~33 ms at 30 FPS); the end-to-end includes everything serial after that. Lumping them confuses the picture.
- **Note which stages run in parallel**. Capture from camera 1 and camera 2 should be concurrent, not serial. YOLO on both can be batched. Path building and DAC write can pipeline with the next frame's capture. The current table reads as if everything is strictly serial, which would actually be slower than the system needs to be.
- **Add a "worst case vs typical"** column or two separate tables. Real-time systems are characterized by their _worst-case_ latency, not their average. A 48 ms average with a 200 ms tail because of a GC pause is much worse than a steady 75 ms.
- **Mark which stages you've actually measured vs estimated**. Right now everything looks equally certain. In reality, you've probably benchmarked nothing yet — these are all reasonable guesses based on documentation. That's fine for a planning doc, but it should be labeled, with a note that real measurements will come during integration.
- **Tie the latency to the use case**. 48 ms is great for stationary or slowly-moving targets. It's marginal for a person walking. It's useless for anything actually fast. The doc should be explicit about what target velocities the system can track at the claimed latency — that's the number that determines whether the project succeeds for its intended applications.

The bones of the latency analysis are right; it just has some specific numbers that are off, some stages that are missing, and some implicit assumptions (single-camera inference, hardware-synced cameras, large-step galvo performance) that aren't true. Fixing those and adding the missing rows would turn it from a "looks rigorous" table into one that's actually predictive of real system behavior.