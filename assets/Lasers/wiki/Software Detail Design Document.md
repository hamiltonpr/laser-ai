## AI Stereo Camera → Galvanometer Laser Targeting System

**Version:** 1.0  
**Platform:** NVIDIA Jetson Orin Nano 8GB — JetPack (Ubuntu 22.04)  
**Language:** Python 3.10+  
**Last Updated:** 2026-06-10

---

## Table of Contents

1. [System Architecture Overview](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#1-system-architecture-overview)
2. [Phase 1 — Training Stack](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#2-phase-1--training-stack)
    - [T1 · Galvo Command Generator](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t1--galvo-command-generator)
    - [T2 · DAC Driver (pyHelios)](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t2--dac-driver-pyhelios)
    - [T3 · Synchronized Camera Capture](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t3--synchronized-camera-capture)
    - [T4 · Laser Dot Detector](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t4--laser-dot-detector)
    - [T5 · Training Data Logger](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t5--training-data-logger)
    - [T6 · MLP Trainer](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#t6--mlp-trainer)
3. [Phase 2 — Runtime Stack](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#3-phase-2--runtime-stack)
    - [R1 · Camera Capture](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r1--camera-capture)
    - [R2 · Object Detection (YOLO + TensorRT)](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r2--object-detection-yolo--tensorrt)
    - [R3 · Target Filter & Stereo Matcher](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r3--target-filter--stereo-matcher)
    - [R4 · Custom Mapping AI (MLP)](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r4--custom-mapping-ai-mlp)
    - [R5 · Vector Path Builder](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r5--vector-path-builder)
    - [R6 · DAC Driver (pyHelios)](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#r6--dac-driver-pyhelios)
4. [Inter-Phase Bridge: The Model File](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#4-inter-phase-bridge-the-model-file)
5. [Data Formats Reference](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#5-data-formats-reference)
6. [Configuration & Constants](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#6-configuration--constants)
7. [Dependency Summary](https://claude.ai/chat/35928e69-04a6-413b-8273-059cef36f5b0#7-dependency-summary)

---

## 1. System Architecture Overview

The software is divided into two entirely separate programs that share one artifact: the trained MLP weights file.

**Phase 1 (Training)** runs once — or any time the physical rig is disturbed — and produces `mapping_model.pt`. It is a batch data-collection and training pipeline, not a real-time loop.

**Phase 2 (Runtime)** runs live and loads `mapping_model.pt` at startup. It is a tight inference loop targeting ~20–60 FPS.

```
╔══════════════════════════════════════════════════════════════════════╗
║                     PHASE 1 — TRAINING PROGRAM                       ║
║                                                                      ║
║  T1: Galvo Command          Systematic grid sweep of galvo space     ║
║       Generator              ↓ (gx, gy) target pairs                 ║
║                                                                      ║
║  T2: DAC Driver             Sends command → laser dot appears        ║
║       (pyHelios)             ↓ (ready signal after settle delay)     ║
║                                                                      ║
║  T3: Camera Capture         Simultaneous frame grab, both cameras    ║
║       (OpenCV + GStreamer)   ↓ (frame_cam1, frame_cam2)              ║
║                                                                      ║
║  T4: Laser Dot Detector     Threshold → centroid per camera          ║
║       (OpenCV classical CV) ↓ (x1,y1), (x2,y2)                       ║
║                                                                      ║
║  T5: Data Logger            Append row to CSV dataset                ║
║       (Python + Pandas)     ↓ training_data.csv                      ║
║                                                                      ║
║  T6: MLP Trainer            Load CSV → train → save weights          ║
║       (PyTorch)             ↓ mapping_model.pt                       ║
╚══════════════════════════════════════════════════════════════════════╝
                                   │
                          mapping_model.pt
                                   │
╔══════════════════════════════════════════════════════════════════════╗
║                     PHASE 2 — RUNTIME PROGRAM                        ║
║                                                                      ║
║  R1: Camera Capture         Continuous stereo frame grab             ║
║       (OpenCV + GStreamer)  ↓ (frame_cam1, frame_cam2) @ 60 FPS      ║
║                                                                      ║
║  R2: Object Detection       Batched YOLO inference (TensorRT)        ║
║       (YOLOv8n → TRT FP16) ↓ detections per camera                   ║
║                                                                      ║
║  R3: Target Filter &        Discard, pair, normalize coords          ║
║       Stereo Matcher        ↓ (x1_n, y1_n, x2_n, y2_n)               ║
║                                                                      ║
║  R4: Mapping AI             MLP inference → galvo coords             ║
║       (PyTorch MLP)         ↓ (gx, gy, [distance])                   ║
║                                                                      ║
║  R5: Vector Path Builder    Build laser drawing path                 ║
║       (Python + NumPy)      ↓ [(x, y, R, G, B), ...]                 ║
║                                                                      ║
║  R6: DAC Driver             Stream points over USB to Helios DAC     ║
║       (pyHelios)            ↓ analog voltages → galvo & laser        ║
╚══════════════════════════════════════════════════════════════════════╝
```

### Key Design Principles

- **Normalized pixel coordinates throughout.** All pixel coordinates are stored and fed to the MLP in the range `[0.0, 1.0]` (divided by image width/height). This makes the MLP resolution-agnostic; Phase 1 can train at 1920×1080 while Phase 2 runs at 1280×720 and the mapping remains valid.
- **No geometric calibration.** The system does not compute intrinsic/extrinsic camera matrices or use triangulation equations. The MLP learns the mapping empirically from laser dot observations.
- **Separation of detection and mapping.** YOLO (R2) is a general-purpose detector from the open-source ecosystem. The MLP (R4/T6) is the only custom-trained component.
- **Option A first.** The initial build uses center-point MLP output (single galvo aim point). Option B (two-corner output that scales with distance) is an upgrade path once the end-to-end pipeline is validated.

---

## 2. Phase 1 — Training Stack

### T1 · Galvo Command Generator

**Package:** Python standard library  
**Source file:** `phase1/galvo_sweep.py`

#### Description

This module is the outer loop of the training program. It generates a systematic sweep of `(gx, gy)` galvanometer coordinate pairs that cover the entire usable workspace of the galvo. For each target position, it:

1. Emits the `(gx, gy)` command to T2
2. Waits a configurable settling time (default: 5 ms) for the mirrors to physically stop
3. Signals T3 to capture frames
4. Loops to the next position

The sweep pattern is a uniform 2D grid (e.g., 50×50 = 2,500 points). Optionally, the grid can be repeated at multiple target distances by moving a calibration board physically closer or farther between passes, adding a distance dimension to the dataset.

#### Input

|Parameter|Type|Description|
|---|---|---|
|`gx_range`|`(int, int)`|Min/max galvo X, default `(0, 4095)`|
|`gy_range`|`(int, int)`|Min/max galvo Y, default `(0, 4095)`|
|`grid_steps`|`int`|Grid resolution per axis, default `50`|
|`settle_ms`|`float`|Mirror settle time in ms, default `5.0`|
|`distances`|`list[float]`|Physical target distances to sweep (optional)|

#### Output

|Field|Type|Description|
|---|---|---|
|`gx`|`int`|Commanded galvo X `[0–4095]`|
|`gy`|`int`|Commanded galvo Y `[0–4095]`|
|`distance`|`float`|Physical distance of target board (m), or `None`|

→ Passed directly to **T2**.

---

### T2 · DAC Driver (pyHelios)

**Package:** `pyHelios` (Python wrapper around Helios C++ library)  
**Interface:** USB (`libusb` backend)  
**Source file:** `shared/dac_driver.py` _(shared with R6)_

#### Description

A thin wrapper around pyHelios that provides two modes of operation:

- **Positioning mode (Phase 1):** Sends a single static `(gx, gy)` point and holds it steady. The laser stays on. Used to create the visible dot for camera observation.
- **Streaming mode (Phase 2):** Continuously streams a point list at ~30,000 points/sec. Used for drawing tracking boxes at runtime.

In positioning mode, after sending the command the driver optionally emits a `ready` signal after the requested settle delay, serializing execution so T3 does not capture while mirrors are still moving.

#### Input (Positioning Mode — Phase 1)

|Field|Type|Description|
|---|---|---|
|`gx`|`int`|Galvo X coordinate `[0–4095]`|
|`gy`|`int`|Galvo Y coordinate `[0–4095]`|
|`settle_ms`|`float`|Wait before `ready` callback|

#### Input (Streaming Mode — Phase 2)

|Field|Type|Description|
|---|---|---|
|`point_list`|`list[tuple]`|`[(x, y, r, g, b), ...]` — see R5|
|`fps`|`int`|Target frame rate `[30–60]`|

#### Output

- **Phase 1:** `ready: bool` — True when mirrors have settled
- **Phase 2:** None (fire-and-forget USB stream)

→ Phase 1 output triggers **T3**.  
→ Phase 2 output drives the Helios DAC hardware.

---

### T3 · Synchronized Camera Capture

**Package:** `OpenCV` + `GStreamer` (`nvarguscamerasrc`)  
**Interface:** MIPI CSI-2 (×2 cameras)  
**Source file:** `phase1/capture.py`

#### Description

Opens both IMX219 camera streams simultaneously via GStreamer pipelines and grabs one frame from each on a common trigger. The trigger is the `ready` signal from T2.

Both cameras use the same GStreamer pipeline string pointing to `sensor_id=0` and `sensor_id=1` respectively. Frames are captured at **training resolution** (1920×1080) to maximize laser dot localization precision. This is higher than the runtime resolution used in Phase 2.

Because the Jetson has two native CSI ports and `nvarguscamerasrc` handles hardware synchronization at the ISP level, the two frames are captured with sub-millisecond skew, which is sufficient for a stationary laser dot.

#### GStreamer Pipeline (per camera)

```
nvarguscamerasrc sensor_id=N
  ! video/x-raw(memory:NVMM), width=1920, height=1080, framerate=30/1
  ! nvvidconv
  ! video/x-raw, format=BGRx
  ! videoconvert
  ! appsink
```

#### Input

|Field|Type|Description|
|---|---|---|
|`trigger`|`bool`|`ready` signal from T2|
|`sensor_ids`|`(int, int)`|Default `(0, 1)`|
|`resolution`|`(int, int)`|Training resolution, default `(1920, 1080)`|

#### Output

|Field|Type|Description|
|---|---|---|
|`frame_cam1`|`np.ndarray`|BGR image, shape `(1080, 1920, 3)`|
|`frame_cam2`|`np.ndarray`|BGR image, shape `(1080, 1920, 3)`|

→ Passed to **T4**.

---

### T4 · Laser Dot Detector

**Package:** `OpenCV` (classical CV — no AI)  
**Source file:** `phase1/dot_detector.py`

#### Description

Finds the sub-pixel centroid of the laser dot in each camera frame using classical computer vision. No neural network is involved — the dot is bright green against a relatively neutral background, making threshold-based detection reliable and fast.

**Algorithm:**

1. Convert frame to HSV color space
2. Apply a narrow green-channel HSV mask (H: 50–80, S: 80–255, V: 180–255) to isolate the 520 nm dot
3. Apply Gaussian blur to reduce sensor noise
4. Threshold the masked image to find the bright blob
5. Find contours; reject any contour smaller than a minimum area (filters reflections and noise)
6. Compute the centroid of the largest contour using image moments
7. Optionally refine to sub-pixel accuracy using `cv2.cornerSubPix`
8. Normalize: divide `(cx, cy)` by `(frame_width, frame_height)` → `[0.0, 1.0]`

If no valid dot is found in either camera, the sample is discarded and the sweep continues to the next position.

#### Input

|Field|Type|Description|
|---|---|---|
|`frame_cam1`|`np.ndarray`|BGR frame from camera 1|
|`frame_cam2`|`np.ndarray`|BGR frame from camera 2|
|`min_area_px`|`int`|Minimum blob area to accept, default `5`|

#### Output

|Field|Type|Description|
|---|---|---|
|`x1_n, y1_n`|`float`|Normalized centroid in camera 1 `[0.0–1.0]`|
|`x2_n, y2_n`|`float`|Normalized centroid in camera 2 `[0.0–1.0]`|
|`valid`|`bool`|False if dot not found in either camera|

→ Passed to **T5** (only if `valid == True`).

---

### T5 · Training Data Logger

**Package:** `Python` + `Pandas` (or plain CSV)  
**Source file:** `phase1/logger.py`

#### Description

Appends each valid training sample to a persistent CSV file on the NVMe SSD. Each row captures the four normalized camera coordinates (inputs to the MLP) and the three ground-truth labels (the known galvo position and distance).

The file is opened in append mode with a flush after every write, so a crash or power loss during collection does not corrupt completed samples. A run can be interrupted and resumed by simply restarting the sweep from where it left off (the sweep generator can be configured to skip positions already present in the log).

The logger also maintains a running count and prints periodic progress to stdout.

#### Input

|Field|Type|Description|
|---|---|---|
|`x1_n, y1_n`|`float`|Normalized dot centroid in camera 1|
|`x2_n, y2_n`|`float`|Normalized dot centroid in camera 2|
|`gx`|`int`|Commanded galvo X `[0–4095]`|
|`gy`|`int`|Commanded galvo Y `[0–4095]`|
|`distance`|`float`|Physical target distance (m), or `None`|

#### CSV Schema

```
x1_n, y1_n, x2_n, y2_n, gx_norm, gy_norm, distance
```

_All galvo coordinates stored as normalized floats `[0.0–1.0]` (divide by 4095) for consistent MLP training._

#### Output

|File|Description|
|---|---|
|`training_data.csv`|Append-only dataset, N rows × 7 columns|

→ Consumed by **T6**.

---

### T6 · MLP Trainer

**Package:** `PyTorch` (or `scikit-learn MLPRegressor` for lightweight prototyping)  
**Source file:** `phase1/train_mlp.py`

#### Description

Loads the completed CSV dataset, defines the MLP architecture, trains it to convergence, and saves the final weights. This module runs once after data collection is complete (it is not part of the sweep loop).

**MLP Architecture (Option A — center-point output):**

```
Input:   [x1_n, y1_n, x2_n, y2_n]         → 4 neurons
Hidden:  [64, 64, 32]                        → 3 layers, ReLU activations
Output:  [gx_norm, gy_norm, distance_norm]  → 3 neurons
```

Total parameters: ~7,000. Model file size: ~30 KB.

**Training configuration:**

|Parameter|Value|
|---|---|
|Loss function|Mean Squared Error (MSE)|
|Optimizer|Adam|
|Learning rate|`1e-3` with cosine decay|
|Batch size|`256`|
|Epochs|`500` (with early stopping on val loss)|
|Train/val split|90% / 10%|

**Output normalization:** All targets (`gx`, `gy`, distance) are normalized to `[0.0, 1.0]` before training. The runtime system de-normalizes back to `[0–4095]` for galvo commands.

The trainer logs the training and validation loss curve to `training_log.csv` and saves a `loss_curve.png` for inspection.

#### Input

|File|Description|
|---|---|
|`training_data.csv`|Completed dataset from T5|

#### Output

|File|Description|
|---|---|
|`mapping_model.pt`|Trained PyTorch model weights|
|`model_config.json`|Architecture metadata (layer sizes, norm params)|
|`training_log.csv`|Per-epoch loss history|
|`loss_curve.png`|Visual training curve|

→ `mapping_model.pt` and `model_config.json` are loaded by **R4** at runtime startup.

---

## 3. Phase 2 — Runtime Stack

### R1 · Camera Capture

**Package:** `OpenCV` + `GStreamer` (`nvarguscamerasrc`)  
**Interface:** MIPI CSI-2 (×2 cameras)  
**Source file:** `phase2/camera.py`

#### Description

Continuously grabs synchronized stereo frames at **runtime resolution** (1280×720 @ 60 FPS) and places them into a shared memory buffer accessible by R2. Runs in a dedicated background thread so frame acquisition never blocks the inference loop.

The lower resolution compared to Phase 1 is intentional: YOLO detection does not require 1080p, and the reduced pixel count cuts decode time and memory bandwidth, allowing higher frame rates.

Frames are stored in NVIDIA unified memory (`cv2.cuda.GpuMat` or the nvvidconv output buffer) so that YOLO inference in R2 can access them without a CPU-GPU copy.

#### GStreamer Pipeline (per camera)

```
nvarguscamerasrc sensor_id=N
  ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=60/1
  ! nvvidconv
  ! video/x-raw, format=BGRx
  ! videoconvert
  ! appsink drop=1 max-buffers=2
```

`drop=1` ensures the buffer always holds the most recent frame; old frames are dropped rather than queued, preventing latency accumulation.

#### Input

|Parameter|Type|Description|
|---|---|---|
|`sensor_ids`|`(int, int)`|Default `(0, 1)`|
|`resolution`|`(int, int)`|Runtime resolution, default `(1280, 720)`|
|`fps`|`int`|Target frame rate, default `60`|

#### Output

|Field|Type|Description|
|---|---|---|
|`frame_cam1`|`np.ndarray`|BGR image `(720, 1280, 3)`, in unified memory|
|`frame_cam2`|`np.ndarray`|BGR image `(720, 1280, 3)`, in unified memory|
|`timestamp`|`float`|Capture timestamp (seconds, monotonic clock)|

→ Passed to **R2** on each cycle.

---

### R2 · Object Detection (YOLO + TensorRT)

**Package:** `Ultralytics YOLOv8n` → compiled `TensorRT FP16` engine  
**Source file:** `phase2/detector.py`

#### Description

Runs object detection on both camera frames in a **single batched inference pass** to maximize GPU utilization. The two frames are stacked into a batch of size 2, passed through the TensorRT engine, and the resulting detections are split back out per camera.

**Model:** YOLOv8n (nano variant). Pre-trained on COCO (80 classes). No fine-tuning required for this project — the system uses the standard COCO classes and filters in R3. The model is compiled from `.pt` to `.engine` (TensorRT FP16) using the Ultralytics export pipeline during setup; this is a one-time offline step.

**Input resolution to YOLO:** 640×640 (internal to YOLO). The camera frames at 1280×720 are letterbox-scaled to 640×640 by the TensorRT preprocessor before inference.

**Inference time:** ~8 ms for the batched dual-camera pass on Jetson Orin Nano Tensor Cores.

#### Input

|Field|Type|Description|
|---|---|---|
|`frame_cam1`|`np.ndarray`|BGR image `(720, 1280, 3)`|
|`frame_cam2`|`np.ndarray`|BGR image `(720, 1280, 3)`|
|`conf_threshold`|`float`|Minimum detection confidence, default `0.5`|
|`iou_threshold`|`float`|NMS IoU threshold, default `0.45`|

#### Output

```
detections_cam1: list[Detection]
detections_cam2: list[Detection]

Detection = {
    class_id:   int,    # COCO class index (e.g., 15 = cat)
    class_name: str,    # Human-readable label
    confidence: float,  # [0.0–1.0]
    bbox_norm:  (x_center_n, y_center_n, w_n, h_n)
                        # Normalized to [0.0–1.0] relative to 1280×720
}
```

→ Passed to **R3**.

---

### R3 · Target Filter & Stereo Matcher

**Package:** Python standard library  
**Source file:** `phase2/matcher.py`

#### Description

Two responsibilities in sequence:

**Filtering:** Discards any `Detection` whose `class_name` is not in the configured `TARGET_CLASSES` list. This is a simple allowlist check. All other detections are dropped.

**Stereo Matching:** Pairs up the same physical object as seen from both cameras. The matching strategy depends on scene complexity:

- **Simple case (assumed for v1.0):** Assume at most one instance of each target class is present. If Camera 1 sees one cat and Camera 2 sees one cat, they are trivially paired.
- **Multi-instance case (future work):** Hungarian algorithm or IoU-based matching using the expected horizontal disparity between cameras.

After matching, the module extracts the **center point** of each matched object's bounding box from both cameras and normalizes the coordinates to `[0.0, 1.0]`.

```
x_center_n = bbox_norm.x_center_n   (already normalized by R2)
y_center_n = bbox_norm.y_center_n
```

#### Input

|Field|Type|Description|
|---|---|---|
|`detections_cam1`|`list[Detection]`|From R2|
|`detections_cam2`|`list[Detection]`|From R2|
|`TARGET_CLASSES`|`list[str]`|e.g., `["cat", "dog"]`|

#### Output

```
matched_targets: list[StereoTarget]

StereoTarget = {
    class_name: str,
    x1_n: float,  # Normalized center-x in camera 1
    y1_n: float,  # Normalized center-y in camera 1
    x2_n: float,  # Normalized center-x in camera 2
    y2_n: float,  # Normalized center-y in camera 2
    confidence: float  # Min confidence of the two detections
}
```

If no valid stereo pair is found, returns an empty list. The pipeline skips R4/R5/R6 for that frame and the laser is held off.

→ Passed to **R4**.

---

### R4 · Custom Mapping AI (MLP)

**Package:** `PyTorch` (inference only)  
**Source file:** `phase2/mapper.py`  
**Model file:** `mapping_model.pt` + `model_config.json`

#### Description

The heart of the system. Loads the MLP trained in Phase 1 and runs inference at runtime to convert normalized stereo pixel coordinates into galvanometer aiming commands.

At startup, this module:

1. Reads `model_config.json` to reconstruct the exact architecture trained in T6
2. Loads `mapping_model.pt` weights
3. Compiles to `torch.jit.script` for Jetson-optimized CPU inference (the MLP is too small to warrant GPU overhead; CPU inference costs ~0.5 ms)

**At runtime (per frame, per target):**

1. Constructs input tensor `[x1_n, y1_n, x2_n, y2_n]` (shape: `[1, 4]`)
2. Runs forward pass
3. De-normalizes output: multiply by 4095 for `gx`/`gy`, multiply by `max_distance_m` for distance
4. Clamps `gx`/`gy` to `[0, 4095]`

#### Input

|Field|Type|Description|
|---|---|---|
|`x1_n, y1_n`|`float`|Normalized target center in camera 1|
|`x2_n, y2_n`|`float`|Normalized target center in camera 2|

#### Output

|Field|Type|Description|
|---|---|---|
|`gx`|`int`|Galvo X aiming coordinate `[0–4095]`|
|`gy`|`int`|Galvo Y aiming coordinate `[0–4095]`|
|`distance_m`|`float`|Estimated target distance in meters (informational)|

#### Known Limitation — Phase 1→2 Domain Gap

During Phase 1, the MLP learns from laser dot centroids. During Phase 2, it receives YOLO bounding box centers. These are not the same point. If YOLO detects a cat, its bounding box center is somewhere in the middle of the cat's body — not necessarily where a laser dot would appear if the galvo was aimed at that cat.

This is the **primary unaddressed source of runtime error**. The expected result is a systematic offset bias: the laser will consistently point slightly away from the YOLO center because the YOLO center is semantically different from the laser dot center. Mitigation strategies (post-hoc offset calibration, domain-specific fine-tuning) are future work.

→ Passed to **R5**.

---

### R5 · Vector Path Builder

**Package:** `Python` + `NumPy`  
**Source file:** `phase2/path_builder.py`

#### Description

Constructs the laser drawing path — the sequence of `(x, y, R, G, B)` points that the Helios DAC will stream to the galvo at ~30,000 points/sec. The human eye sees this high-speed scan as a continuous shape (persistence of vision).

**For Option A (center-point mapping):** R4 provides a single `(gx, gy)` center. This module builds a fixed-size box around that center in galvo coordinates:

```
half = BOX_HALF_SIZE  # configurable, e.g., 200 DAC units
top_left     = (gx - half, gy - half)
top_right    = (gx + half, gy - half)
bottom_right = (gx + half, gy + half)
bottom_left  = (gx - half, gy + half)
```

**Path construction:**

1. **Blanking move to start:** laser OFF, jump to top-left corner
2. **Laser ON at top-left**
3. Trace: top-left → top-right → bottom-right → bottom-left → top-left
4. **Dwell points** at each corner: repeat the corner point `DWELL_COUNT` times (default: 3) to give mirrors time to physically decelerate and change direction, preventing corner rounding artifacts
5. **Laser OFF**

Each point in the final list is a 5-tuple:

```
(x: int, y: int, r: int, g: int, b: int)
   [0–4095]        [0–255 each]
```

For a green laser: `r=0, g=255, b=0` when laser should be on; `r=0, g=0, b=0` for blanking.

#### Input

|Field|Type|Description|
|---|---|---|
|`gx, gy`|`int`|Center galvo coordinate from R4|
|`BOX_HALF_SIZE`|`int`|Half-width of box in DAC units, default `200`|
|`DWELL_COUNT`|`int`|Corner dwell repetitions, default `3`|

#### Output

|Field|Type|Description|
|---|---|---|
|`point_list`|`list[tuple]`|`[(x, y, r, g, b), ...]` — full draw cycle|

Typical point count: ~20–30 points per box cycle (4 edges + 4 corners × dwell + blanking transitions).

→ Passed to **R6**.

---

### R6 · DAC Driver (pyHelios)

**Package:** `pyHelios`  
**Interface:** USB  
**Source file:** `shared/dac_driver.py` _(shared with T2)_

#### Description

See **T2** description for shared architecture. In Phase 2 streaming mode, this module calls `pyHelios.writeFrame()` with the point list from R5 and targets 30–60 FPS output. The Helios DAC handles timing internally at its 30 kpps point rate.

The call is non-blocking; pyHelios buffers the frame and returns immediately. The Jetson's USB bus latency contributes ~1.0 ms to the total pipeline latency.

#### Input

|Field|Type|Description|
|---|---|---|
|`point_list`|`list[tuple]`|From R5: `[(x, y, r, g, b), ...]`|

#### Output

None (side effect: analog voltages on Helios ILDA output → galvo + laser hardware)

---

## 4. Inter-Phase Bridge: The Model File

The sole artifact that connects Phase 1 to Phase 2 is the trained model package, consisting of two files:

|File|Contents|Produced by|Consumed by|
|---|---|---|---|
|`mapping_model.pt`|PyTorch state dict (weights + biases)|T6|R4|
|`model_config.json`|Architecture params + normalization min/max|T6|R4|

**`model_config.json` schema:**

```json
{
  "input_size": 4,
  "hidden_layers": [64, 64, 32],
  "output_size": 3,
  "activation": "relu",
  "norm": {
    "gx_max": 4095,
    "gy_max": 4095,
    "distance_max_m": 3.0
  },
  "trained_at_resolution": [1920, 1080],
  "training_samples": 2500,
  "final_val_loss": 0.00042
}
```

If the physical rig is disturbed (camera moved, galvo repositioned, baseplate shifted), **both files must be regenerated** by running Phase 1 again. The model encodes the physical geometry of the assembled system; it is not portable across configurations.

---

## 5. Data Formats Reference

### Coordinate Spaces

|Space|Range|Used in|
|---|---|---|
|Raw pixel (training)|`[0, 1920]` × `[0, 1080]`|T3 raw capture|
|Raw pixel (runtime)|`[0, 1280]` × `[0, 720]`|R1 raw capture, R2 raw bbox|
|Normalized pixel|`[0.0, 1.0]` × `[0.0, 1.0]`|T4 output, T5 CSV, R3 output, R4 input|
|Normalized galvo|`[0.0, 1.0]` × `[0.0, 1.0]`|T5 CSV, T6 training|
|Raw galvo (DAC units)|`[0, 4095]` × `[0, 4095]`|T2 input, R4 output, R5 input, R6 input|

### Key Structs

```python
# Detection (R2 output)
Detection = {
    "class_id":   int,
    "class_name": str,
    "confidence": float,
    "bbox_norm":  (cx_n: float, cy_n: float, w_n: float, h_n: float)
}

# StereoTarget (R3 output / R4 input)
StereoTarget = {
    "class_name": str,
    "x1_n": float, "y1_n": float,  # camera 1 center, normalized
    "x2_n": float, "y2_n": float,  # camera 2 center, normalized
    "confidence": float
}

# GalvoTarget (R4 output / R5 input)
GalvoTarget = {
    "gx": int,           # [0–4095]
    "gy": int,           # [0–4095]
    "distance_m": float  # informational
}

# HeliosPoint (R5 output / R6 input)
HeliosPoint = (x: int, y: int, r: int, g: int, b: int)
              # x, y: [0–4095]; r, g, b: [0–255]
```

---

## 6. Configuration & Constants

All tunable parameters live in a single `config.py` loaded at startup by both programs.

```python
# config.py

# ─── Camera ───────────────────────────────────────────────
TRAINING_RESOLUTION   = (1920, 1080)
RUNTIME_RESOLUTION    = (1280, 720)
RUNTIME_FPS           = 60
SENSOR_ID_CAM1        = 0
SENSOR_ID_CAM2        = 1

# ─── Galvo Sweep (Phase 1) ────────────────────────────────
GALVO_MIN             = 0
GALVO_MAX             = 4095
GRID_STEPS            = 50        # 50×50 = 2500 training points
MIRROR_SETTLE_MS      = 5.0

# ─── Laser Dot Detection (Phase 1) ───────────────────────
HSV_GREEN_LOWER       = (50, 80, 180)
HSV_GREEN_UPPER       = (80, 255, 255)
MIN_DOT_AREA_PX       = 5

# ─── MLP Training (Phase 1) ──────────────────────────────
MLP_HIDDEN_LAYERS     = [64, 64, 32]
LEARNING_RATE         = 1e-3
BATCH_SIZE            = 256
MAX_EPOCHS            = 500
EARLY_STOP_PATIENCE   = 30
TRAIN_VAL_SPLIT       = 0.9

# ─── YOLO Detection (Phase 2) ────────────────────────────
YOLO_ENGINE_PATH      = "models/yolov8n.engine"
YOLO_CONF_THRESHOLD   = 0.5
YOLO_IOU_THRESHOLD    = 0.45
TARGET_CLASSES        = ["cat"]   # Edit to change targeting

# ─── Laser Path (Phase 2) ────────────────────────────────
BOX_HALF_SIZE         = 200       # DAC units
CORNER_DWELL_COUNT    = 3

# ─── File Paths ───────────────────────────────────────────
TRAINING_DATA_CSV     = "data/training_data.csv"
MODEL_WEIGHTS         = "models/mapping_model.pt"
MODEL_CONFIG          = "models/model_config.json"
```

---

## 7. Dependency Summary

|Package|Version|Phase|Purpose|
|---|---|---|---|
|`Python`|3.10+|Both|Runtime language|
|`OpenCV`|4.8+|Both|Camera capture, image processing|
|`GStreamer` + `nvarguscamerasrc`|JetPack default|Both|CSI camera pipeline|
|`PyTorch`|2.x (JetPack wheel)|Both|MLP training (P1) + inference (P2)|
|`pyHelios`|latest|Both|Helios DAC USB control|
|`NumPy`|1.24+|Both|Array math, path building|
|`Pandas`|2.x|Phase 1|Training dataset management|
|`Ultralytics`|8.x|Phase 2|YOLOv8n model + TensorRT export|
|`TensorRT`|JetPack default|Phase 2|Accelerated YOLO inference|
|`torch.jit`|(with PyTorch)|Phase 2|MLP script compilation|

All packages are free and open source. TensorRT and nvarguscamerasrc ship with JetPack; all others are installable via `pip`.

---

_End of Software Detail Design Document_