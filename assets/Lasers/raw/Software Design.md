![[Pasted image 20260522145150.png]]

## Phase 1 Software

| Layer                          | Package / Software                                                                                         | Cost                        | System Responsibility                                                                                                                                                                                          |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------- | --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Galvo Command Generator     | Python (standard library)                                                                                  | Free                        | Generates a sweep of known `(gx, gy)` target positions across the galvo coordinate range, optionally at multiple target distances. Decides what point to aim at next and how long to wait for mirror settling. |
| 2. DAC Driver                  | pyHelios (Python wrapper around Helios C library)                                                          | Free (open source)          | Sends the commanded galvo position over USB to the Helios DAC, which moves the mirrors and fires the laser. Holds the position steady during the camera capture window.                                        |
| 3. Synchronized Camera Capture | OpenCV + GStreamer (`nvarguscamerasrc`)                                                                    | Free (open source)          | Captures one frame from each IMX219 camera at the same moment. Configured at higher resolution (e.g. 1920×1080) for maximum laser dot localization precision.                                                  |
| 4. Laser Dot Detection         | OpenCV (classical CV — thresholding + centroid)                                                            | Free (included with OpenCV) | Finds the bright laser dot in each camera frame and computes its sub-pixel centroid coordinates. No AI needed — the dot is bright and the math is simple.                                                      |
| 5. Data Logger                 | Python + Pandas (or plain CSV)                                                                             | Free (open source)          | Appends each training sample to a dataset file. Each row contains the inputs (pixel coordinates from both cameras) and the labels (known galvo coordinates, optionally distance).                              |
| 6. MLP Training                | Scikit-Learn MLPRegressor (lighteweight Artificial Neural Network meant for predicting continuous numbers) | Free (open source)          | Loads the collected dataset, defines the small MLP architecture, trains it with the Adam optimizer and mean-squared-error loss, and saves the trained weights to a file (`mapping_model.pt`).                  |

**Output:** A trained model weights file that gets loaded by Layer 4 of the runtime stack.

---

### Phase 2 — Runtime Stack

|Layer|Package / Software|Cost|System Responsibility|
|---|---|---|---|
|1. Camera Capture|OpenCV + GStreamer (`nvarguscamerasrc`)|Free (open source)|Continuously grabs synchronized frames from both IMX219 cameras and holds them in unified memory. Configured at lower resolution (e.g. 1280×720 @ 60 FPS) for runtime speed.|
|2. Object Detection|YOLOv8n compiled to TensorRT engine (FP16)|Free (Ultralytics YOLO is open source; TensorRT ships with JetPack)|Runs object detection on both camera frames in a single batched inference pass. Outputs a list of detected objects with class labels and bounding boxes per camera.|
|3. Target Filter + Stereo Match|Python (standard library)|Free|Discards detections of classes the system doesn't care about. Pairs up matching objects between the two camera views (assumes one object of each class for now).|
|4. Custom Mapping AI|PyTorch (loads the model trained in Phase 1)|Free (open source)|Takes the target's pixel coordinates from both cameras and predicts the galvanometer aiming coordinates (and optionally distance). Outputs either a single center point (Option A) or two box corners (Option B).|
|5. Vector Path Builder|Python + NumPy|Free (open source)|Constructs the laser drawing path — corners of the box, dwell points for sharp corners, and blanking points for laser-off transitions. Outputs a point list formatted for the Helios DAC.|
|6. DAC Driver|pyHelios (Python wrapper around Helios C library)|Free (open source)|Continuously streams the point list over USB to the Helios DAC at ~30–60 FPS. The DAC converts the digital points into analog voltages that physically drive the galvo mirrors and switch the laser on/off.|

**Phase 2 result:** Laser physically tracks the target object in real-world space, drawing a box around it.

## Overview from Claude -> The Software Stack — A Walkthrough

Imagine you're explaining this to a friend who's never seen the project. Here's the story, layer by layer, the way the data actually flows.

### The Big Picture

This system has two cameras watching a scene, an AI brain figuring out what to look at and where it is in space, and a laser that physically points at the chosen target. The software's job is to be the connective tissue between "photons hitting the camera sensor" and "mirrors deflecting a laser beam."

There are actually **two software stacks** in this project:

1. **The Training Stack (Phase 1)** — runs once, ahead of time, to build the custom mapping AI. This produces a trained model file.
2. **The Runtime Stack (Phase 2)** — runs live, sixty times per second, to actually track and target objects. This loads the trained model file produced by Phase 1.

We'll walk through the Runtime Stack first because it's the main event, then go back and cover the Training Stack that makes it possible.

---

## THE RUNTIME STACK (Phase 2)

Think of it as **six layers stacked on top of each other**, with data flowing from top (the physical world entering the cameras) to bottom (the physical world being lit up by the laser). Each layer has one job and hands its output to the next layer down.

### Layer 1 — Camera Capture (OpenCV + GStreamer)

**What it does:** Grabs raw images from both cameras, sixty times per second, and keeps them in the computer's memory.

**The software:** OpenCV, which is a free computer vision library that's been around forever. On the Jetson, OpenCV talks to the cameras through a pipeline called GStreamer using a special NVIDIA module called `nvarguscamerasrc`. That's a mouthful, but all it means is "the official NVIDIA way to get images out of cameras plugged into the Jetson's ribbon-cable ports."

**Why this layer exists:** Cameras don't speak Python. They produce raw streams of pixel data over a hardware interface. OpenCV converts that raw stream into something the rest of the software can work with — a grid of numbers representing the image, sitting in RAM, ready for the next layer to grab.

**Hand-off to next layer:** Two image arrays per cycle (one from each camera), held in shared memory so nothing gets copied unnecessarily.

### Layer 2 — Object Detection (YOLO running through TensorRT)

**What it does:** Looks at each image and says "there's a cat here at pixel (340, 512), and a chair over there at (800, 400)." It draws invisible boxes around things it recognizes.

**The software:** YOLO (You Only Look Once) is a famous family of object-detection neural networks. We'd use a small fast version like YOLOv8n. But raw YOLO models from PyTorch run slower than they need to, so we convert the model into a TensorRT engine. TensorRT is NVIDIA's specialized "interpreter" that takes a generic AI model and rewrites it to run as fast as possible on NVIDIA hardware specifically. Same model, same answers, just much faster.

**Why this layer exists:** The cameras see pixels. The galvanometer aims at objects. Something has to translate "this region of pixels" into "this is a cat." YOLO is that translator. It's a general-purpose recognizer that already knows what cats, dogs, chairs, and dozens of other things look like.

**Hand-off to next layer:** A list of detections per camera — what was found and where it was in the image. For example: `Camera 1: cat at (340, 512). Camera 2: cat at (380, 510).`

### Layer 3 — Target Filter and Stereo Matching (Plain Python)

**What it does:** Two small jobs. First, it throws away detections we don't care about (we want cats, ignore the chair). Second, it pairs up the same object as seen by both cameras (the cat in Camera 1 is the same cat in Camera 2).

**The software:** Just regular Python code. No special library needed — this is logic, not computation.

**Why this layer exists:** YOLO is a generalist; it tells you about everything it sees. The project only cares about specific targets. Also, the AI mapping model in the next layer needs paired coordinates representing the same physical object from both viewpoints. So someone has to say "yes, these two detections refer to the same cat." For now we're keeping it simple by assuming there's only one of each kind of object in the scene, which makes the matching trivial.

**Hand-off to next layer:** Pixel coordinates of the target in both camera images. The exact format depends on which mapping strategy we picked — see the next layer.

### Layer 4 — The Custom Mapping AI (PyTorch MLP)

**What it does:** Takes pixel coordinates and outputs galvanometer aiming commands to point the laser at that real-world location.

**The software:** PyTorch, the most popular deep-learning framework. The model itself is tiny — a "multilayer perceptron" (MLP) with a few thousand parameters. For comparison, the YOLO model in the previous layer has millions. This thing is a featherweight.

**Why this layer exists:** This is the heart of the project. Pixel coordinates and galvanometer angles are related, but the relationship depends on where the cameras are mounted, where the galvo is mounted, lens distortion, and other physical quirks of the setup. Rather than measuring all that manually and writing geometry equations, we let a small AI _learn_ the relationship from examples. During Phase 1 (training), we collected thousands of examples of "when the galvo was aimed here, the laser dot appeared at these pixel coordinates in both cameras." The MLP learned the inverse mapping. Now at runtime, we feed it pixel coordinates and it tells us where to aim.

#### Two Mapping Strategy Options

There's a design choice here about _what_ the MLP outputs, and the project can go either way:

**Option A — Center-point mapping (simple).** The MLP takes the center point of the target as seen by each camera and outputs a single galvanometer position pointing at the object's center.

- Input: `(x1, y1, x2, y2)` — the center pixel of the target in each camera
- Output: `(gx, gy, [distance])` — one galvo position aimed at the object's center
- The vector path builder in Layer 5 then constructs a box around that center point in galvo space

This is the easier path. The MLP only has to learn one mapping function. Layer 5 handles all the shape-drawing logic. Downside: the box is a fixed size in galvo coordinates, so it won't naturally grow or shrink as the target moves closer or farther.

**Option B — Corner mapping (richer).** The MLP takes the corners of the target's bounding box as seen by each camera and outputs the corresponding corners in galvo space. The box is drawn between those two corner points.

- Input: `(x1_tl, y1_tl, x2_tl, y2_tl, x1_br, y1_br, x2_br, y2_br)` — top-left and bottom-right corners of the target in each camera (8 numbers instead of 4)
- Output: `(gx_tl, gy_tl, gx_br, gy_br, [distance])` — top-left and bottom-right corners in galvo space
- Layer 5 just connects those two corners into a rectangle

This is more powerful. The box automatically resizes as the target gets closer or farther because the corner spacing in pixels naturally changes with distance. The MLP is doing more work — it's effectively learning two mapping functions (one per corner) — but it's still a small model. Downside: needs more training data and the data collection during Phase 1 is slightly more involved (you have to define where the "corners" are when aiming a laser dot, which we'll discuss in the training stack section).

Either option works. Option A is faster to build and prove out; Option B gives a more realistic-looking box that scales with target distance. A reasonable plan is to build Option A first to validate the end-to-end pipeline, then upgrade to Option B once everything works.

**Hand-off to next layer:** Galvanometer coordinates as numbers between 0 and 4095 (a 12-bit range), representing the X and Y aiming voltages the DAC will produce. Either one point (Option A) or two corner points (Option B).

### Layer 5 — Vector Path Building (Python + NumPy)

**What it does:** Decides what shape to draw with the laser. To draw a box around the target, this layer builds a list of points the laser will trace: top-left corner, top-right corner, bottom-right corner, bottom-left corner, back to top-left. It also adds "dwell" points (repeated points at corners so the mirrors have time to physically stop and turn) and "blanking" points (laser-off commands when moving between shapes so you don't see ghost lines).

**The software:** Just Python with NumPy for fast array math. NumPy is the standard numerical library — it makes working with lists of points efficient.

**Why this layer exists:** A galvanometer doesn't draw shapes the way a printer does. It's continuously sweeping a mirror, and the laser is either on or off at each instant. To make a visible box, you have to feed the DAC a stream of points that, when drawn quickly enough, look like a box to the human eye (persistence of vision, same principle as old CRT TVs). Without this layer, the laser would just be a single dot — which works, but a box around the target is more useful and looks cooler.

Note: how this layer behaves depends on which mapping strategy Layer 4 used. With Option A (center-point), this layer constructs the four corners of the box around the given center. With Option B (corner mapping), this layer just connects the two corners it was given into a rectangle. Either way, the dwell-and-blanking logic is the same.

**Hand-off to next layer:** A list of points, each one being `(x, y, red, green, blue)` — position plus laser color channels — formatted exactly the way the Helios DAC expects.

### Layer 6 — DAC Driver (pyHelios)

**What it does:** Streams the point list over USB to the Helios Laser DAC, which converts the digital numbers into analog voltages that physically move the galvo mirrors and switch the laser on and off.

**The software:** pyHelios, a Python wrapper around the official Helios C library. It handles the USB communication protocol so we don't have to think about packet formats and timing.

**Why this layer exists:** Galvanometers need precise analog voltages, not digital instructions. The Helios DAC is the hardware bridge — give it digital points, it produces the right voltages. The pyHelios library is the software bridge to that hardware bridge. It's the last stop in the software stack before electricity becomes light.

**Hand-off to next layer:** Voltage signals over an ILDA cable to the actual galvanometer and laser hardware. Software's job is done.

### The Runtime Stack Drawn Out

```
┌─────────────────────────────────────────────────┐
│  Layer 1: OpenCV + GStreamer                    │
│  Grabs camera frames into memory                │
└─────────────────────────────────────────────────┘
                      ↓
            (two image arrays)
                      ↓
┌─────────────────────────────────────────────────┐
│  Layer 2: YOLO via TensorRT                     │
│  Detects objects in each image                  │
└─────────────────────────────────────────────────┘
                      ↓
            (detections per camera)
                      ↓
┌─────────────────────────────────────────────────┐
│  Layer 3: Filter + Stereo Match (Python)        │
│  Picks the target, pairs it across cameras      │
└─────────────────────────────────────────────────┘
                      ↓
   (center points OR corner points, per camera)
                      ↓
┌─────────────────────────────────────────────────┐
│  Layer 4: Custom Mapping MLP (PyTorch)          │
│  Converts pixel coords to galvo coords          │
│  Option A: outputs center point in galvo space  │
│  Option B: outputs two box corners in galvo     │
└─────────────────────────────────────────────────┘
                      ↓
       (galvo center point OR galvo corners)
                      ↓
┌─────────────────────────────────────────────────┐
│  Layer 5: Vector Path Builder (Python/NumPy)    │
│  Builds laser path (box, dwells, blanking)      │
└─────────────────────────────────────────────────┘
                      ↓
       (point list: x, y, R, G, B per point)
                      ↓
┌─────────────────────────────────────────────────┐
│  Layer 6: pyHelios DAC Driver                   │
│  Streams points to the Helios DAC over USB      │
└─────────────────────────────────────────────────┘
                      ↓
         (analog voltages → hardware)
```

---

## THE TRAINING STACK (Phase 1)

This is a separate program that runs once, before the main system is ever used live. Its only job is to build the trained MLP weights file that Layer 4 of the runtime stack loads. Once training is done, this stack is set aside.

It has five layers, and like the runtime stack, data flows top to bottom — but the loop is fundamentally different. Instead of "world → laser," it's "laser → world → cameras → AI learning."

### Training Layer 1 — Galvo Command Generator (Python)

**What it does:** Picks a target galvanometer position to aim at, then sends that command to the DAC. It systematically sweeps across the full galvo coordinate range so the model learns the entire workspace, not just one spot.

**The software:** Plain Python script. It maintains a list of positions to visit — typically a grid pattern across the 0–4095 range in both X and Y, possibly repeated at multiple target distances by moving a target board closer or farther between passes.

**Why this layer exists:** Training data has to come from somewhere. By deciding the galvo positions ourselves, we know the "correct answer" (the ground truth) for every sample — because we're the ones who picked it.

**Hand-off to next layer:** A target `(gx, gy)` and a settling time to wait before the cameras capture.

### Training Layer 2 — DAC Driver (pyHelios)

**What it does:** Same software as Runtime Layer 6, used in reverse-flow context. It sends the commanded galvo position over USB to the Helios DAC, which moves the mirrors and turns on the laser. After a brief settling delay (so the mirrors physically stop moving), it holds that position steady while the cameras snap their pictures.

**Why this layer exists:** This is what actually makes the laser dot appear at the chosen location in the real world. Without it, there's nothing for the cameras to see.

**Hand-off to next layer:** A signal that the laser is now pointing at the target position and is steady.

### Training Layer 3 — Synchronized Camera Capture + Laser Dot Detection (OpenCV)

**What it does:** Captures one frame from each camera simultaneously, then finds the exact pixel location of the laser dot in each image.

**The software:** OpenCV again. For laser dot detection, classical computer vision is more than enough — no AI needed. The script thresholds the image to find the brightest spot (or the most green spot, for a green laser), finds the centroid of the bright blob, and reports its sub-pixel coordinates.

**Why this layer exists:** This converts "laser is pointing somewhere in the world" into "laser appears at these pixel coordinates in our cameras" — which is the input side of the training data.

For Option A (center-point) training, this is straightforward: find the laser dot's center in each camera, done.

For Option B (corner mapping) training, this is a little more involved. There are a few approaches:

- **Move the galvo to trace out corner positions.** Aim the laser at "top-left of an imagined box," capture cameras, then aim at "bottom-right," capture again. Each training sample is built from two galvo commands and two pairs of camera frames.
- **Use a calibration object.** Place a known target with visible corners (like a printed rectangle) in the scene, aim the laser at each corner in turn, and record both the galvo positions and where those corners appear in the cameras.
- **Train Option A first, then derive Option B.** A trained Option A model can be queried at many points to generate corner-pair training data offline.

Option A is much simpler to collect data for, which is part of why building it first is a reasonable plan.

**Hand-off to next layer:** Pixel coordinates of the laser dot(s) from both cameras, plus the known galvo position(s) they correspond to.

### Training Layer 4 — Data Logger (Python + CSV/Pandas)

**What it does:** Writes every training sample to a file on disk. Each row is one example: the inputs (pixel coordinates) and the labels (galvo coordinates).

**The software:** Either plain Python writing to a CSV file, or the Pandas library if we want fancier data management. Nothing exotic.

**Why this layer exists:** Training a neural network requires having all the data in one place. The collection process runs for hours and produces thousands of samples; we need to save them as we go so a power outage or a stumble over the cable doesn't lose the work. The saved file is also what gets passed to the actual training script — the data collection and the model training are typically separate scripts.

**Hand-off to next layer:** A CSV file (or similar) with thousands of rows, one per training sample.

### Training Layer 5 — MLP Training (PyTorch)

**What it does:** Loads all the collected training samples, defines the small MLP architecture, and trains it by repeatedly showing it examples and adjusting its internal weights until its predictions get close to the ground truth. Saves the final trained weights to a file.

**The software:** PyTorch. The training loop is short — maybe 50 lines of Python. Loss function: mean squared error between predicted galvo coordinates and actual galvo coordinates. Optimizer: Adam (a standard choice). Train for a few hundred epochs, watch the loss curve, save the result.

**Why this layer exists:** This is the moment where data becomes intelligence. The collected examples are passed through the network thousands of times in randomized batches, and each pass nudges the network's weights to make better predictions next time. After training converges, the weights file is the entire output of Phase 1 — a small file (maybe 30 KB) that contains everything the model has learned about the geometric relationship between cameras and galvo.

**Hand-off to next layer:** A trained model file (`mapping_model.pt` or similar) that gets copied into the runtime system and loaded by Runtime Layer 4.

### The Training Stack Drawn Out

```
┌─────────────────────────────────────────────────┐
│  Training Layer 1: Galvo Command Generator      │
│  Python script picks (gx, gy) targets           │
└─────────────────────────────────────────────────┘
                      ↓
              (target galvo coords)
                      ↓
┌─────────────────────────────────────────────────┐
│  Training Layer 2: pyHelios DAC Driver          │
│  Sends commands to galvo, fires laser           │
└─────────────────────────────────────────────────┘
                      ↓
       (laser dot visible in real world)
                      ↓
┌─────────────────────────────────────────────────┐
│  Training Layer 3: OpenCV Capture + Detection   │
│  Snap both cameras, find laser dot pixels       │
└─────────────────────────────────────────────────┘
                      ↓
        (x1, y1, x2, y2) paired with (gx, gy)
                      ↓
┌─────────────────────────────────────────────────┐
│  Training Layer 4: Data Logger (CSV/Pandas)     │
│  Append sample to dataset file                  │
└─────────────────────────────────────────────────┘
                      ↓
              (CSV with thousands of rows)
                      ↓
┌─────────────────────────────────────────────────┐
│  Training Layer 5: PyTorch MLP Training         │
│  Train the model, save weights to disk          │
└─────────────────────────────────────────────────┘
                      ↓
       (mapping_model.pt — used by Runtime Layer 4)
```

---

## How the Two Stacks Connect

The training stack is run once (or whenever the physical setup changes — moving a camera or galvo invalidates the old model). It produces a single file: the trained MLP weights.

That file is the bridge between the two stacks. The runtime stack loads it into Layer 4 at startup, and from then on, the runtime system uses it to translate pixel coordinates into galvo commands sixty times per second.

If the project goes with Option A first and later upgrades to Option B, only the training stack changes — the runtime stack stays the same shape, just with a different model file in Layer 4 and a slightly different hand-off format between Layers 3, 4, and 5. The rest of the system doesn't care.

That's the whole software architecture. Anyone who reads this should be able to sketch both stacks on a whiteboard and understand which pieces talk to which.