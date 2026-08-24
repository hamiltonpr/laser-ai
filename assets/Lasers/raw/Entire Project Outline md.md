# AI Stereo Camera → Galvanometer Laser Targeting System

## Project Overview

This project is a stereo-camera-based laser targeting system using:

- Two synchronized cameras
- General object recognition
- A custom filtering pipeline
- A custom-trained AI mapping model
- A galvanometer-controlled laser system

The system has two major phases:

1. **Phase 1 — Training**
2. **Phase 2 — Runtime / Live Targeting**

The core idea is that the AI learns how to convert stereo camera coordinates into galvanometer aiming coordinates and distance.

Instead of using traditional triangulation and calibration equations, the project trains a model directly from real observed data.

---

# System Goal

Input:
- Two camera views of the same target/object

Output:
- Correct galvanometer X/Y aiming coordinates
- Correct target distance/depth

Result:
- Laser points at the desired object in real-world space

---

# Core Concept

The system uses stereo vision.

Each object appears at different image coordinates in each camera.

Example:

Camera 1:
```text
(x1, y1)
```

Camera 2:
```text
(x2, y2)
```

These coordinate pairs are used as inputs to a custom AI model.

The AI predicts:

```text
(galvo_x, galvo_y, distance)
```

which controls the galvanometer and laser.

---

# PHASE 1 — TRAINING SYSTEM

## Purpose

Generate labeled training data and train the AI mapping model.

This phase teaches the AI:

```text
(camera coordinates) → (galvo coordinates + distance)
```

---

# Phase 1 Flow

## Step 1 — Choose Known Galvanometer Position

A known target position is selected manually or programmatically.

Chosen values:

```text
(galvo_x, galvo_y, distance)
```

These become the ground-truth labels.

---

## Step 2 — Galvanometer Points Laser

The galvanometer physically aims the laser at the selected point in space.

The laser dot becomes the training reference.

---

## Step 3 — Cameras Observe Laser Dot

Both cameras view the laser dot simultaneously.

This creates a stereo observation of the same physical point.

---

## Step 4 — Detect Laser Dot in Both Cameras

The system extracts the laser dot coordinates from both images.

Outputs:

Camera 1:
```text
(x1, y1)
```

Camera 2:
```text
(x2, y2)
```

The laser dot itself is intentionally used as the detected object during training.

---

## Step 5 — Create Training Sample

Training sample structure:

Input:
```text
(x1, y1, x2, y2)
```

Target / Ground Truth:
```text
(galvo_x, galvo_y, distance)
```

This forms one supervised training example.

---

## Step 6 — AI Model Predicts Output

The custom AI model receives:

```text
(x1, y1, x2, y2)
```

and predicts:

```text
(predicted_gx, predicted_gy, predicted_distance)
```

---

## Step 7 — Compare Prediction to Ground Truth

The predicted values are compared against the known correct values.

Example error calculations:

```text
Δgx
Δgy
Δdistance
```

Loss/error is computed.

---

## Step 8 — Update AI Model

The model weights are updated using optimization/backpropagation.

The system improves over repeated samples.

---

## Step 9 — Repeat Across Many Positions

The process repeats across many:

```text
(gx, gy, distance)
```

positions to build a large dataset.

Goal:
- robust spatial mapping
- accurate targeting
- generalized prediction ability

---

# PHASE 2 — LIVE TARGETING SYSTEM

## Purpose

Use the trained model to identify and target objects in real time.

This phase performs:

```text
(real-world objects) → (laser targeting)
```

---

# Phase 2 Flow

## Step 1 — Cameras Capture Scene

Two cameras simultaneously observe the environment.

Both cameras view the same real-world scene from different angles.

---

## Step 2 — General Object Recognition

Object recognition runs independently on both camera feeds.

Potential hardware:
- NVIDIA Jetson Nano
- Jetson Orin
- similar edge AI hardware

Potential outputs:
- cat
- dog
- chair
- person
- etc.

---

## Step 3 — Target Filter

A custom filtering layer selects only desired object classes.

Example:

```text
cat = keep
chair = ignore
cow = ignore
```

This separates:
- general object detection
from
- project-specific targeting logic

---

## Step 4 — Stereo Object Matching

Objects detected in Camera 1 must be matched with the same objects in Camera 2.

Example:

```text
Camera 1 cat A ↔ Camera 2 cat A
```

This creates valid stereo pairs.

---

## Step 5 — Extract Stereo Coordinates

The matched object coordinates are extracted.

Outputs:

```text
(x1, y1, x2, y2)
```

These represent the same physical object viewed from two angles.

---

## Step 6 — AI Mapping Model (Trained)

The trained AI model receives:

```text
(x1, y1, x2, y2)
```

and predicts:

```text
(galvo_x, galvo_y, distance)
```

The AI has learned the spatial mapping during Phase 1.

---

## Step 7 — Command Galvanometer

The predicted outputs are sent to the galvanometer system.

Controls include:
- X angle
- Y angle
- distance/focus parameter

Distance represents depth from a defined system reference/base.

---

## Step 8 — Laser Points at Target

The laser physically aims at the detected object in real-world space.

This completes the live targeting loop.

---

# Important Architectural Notes

## Learned Mapping Instead of Traditional Calibration

Traditional stereo systems often use:
- camera calibration matrices
- triangulation equations
- geometric transformations

This project instead uses:
- direct learned mapping via AI

The model learns:
```text
stereo image coordinates
→
laser aiming coordinates
```

directly from data.

---

# Distance Parameter

The distance output is a physically adjustable parameter representing target depth from a defined system reference.

Possible uses:
- focus adjustment
- depth targeting
- focal plane control
- spatial positioning

Final implementation details may evolve.

---

# Possible Future Improvements

## Better Object Matching

Future versions may include:
- stereo correspondence algorithms
- object tracking
- confidence scoring
- temporal smoothing

---

## More Advanced Coordinate Representation

Current simplified representation:
```text
single point per object
```

Future versions could use:
- bounding boxes
- center points
- segmentation masks
- pose estimation

---

## Faster Parallel Processing

Potential optimization areas:
- dual-camera parallel inference
- GPU acceleration
- TensorRT optimization
- asynchronous pipelines

---

# Hardware Components

Potential components include:

## Cameras
- Stereo camera pair
- synchronized image capture

## Compute Hardware
- NVIDIA Jetson Nano
- NVIDIA Jetson Orin
- edge AI accelerator

## Laser System
- laser module
- galvanometer mirrors
- focus/distance control system

---

# Data Flow Summary

## Training Phase

```text
Known Galvo Position
    ↓
Laser Points at Spot
    ↓
Cameras Observe Laser Dot
    ↓
Extract Stereo Coordinates
    ↓
Train AI Model
    ↓
Compare Prediction to Ground Truth
    ↓
Update Model
```

---

## Runtime Phase

```text
Stereo Cameras Observe Scene
    ↓
Object Recognition
    ↓
Target Filtering
    ↓
Stereo Object Matching
    ↓
Extract Coordinates
    ↓
AI Mapping Model
    ↓
Galvanometer Commands
    ↓
Laser Targets Object
```

---

# High-Level Summary

This project is an AI-driven stereo vision targeting system that learns how to convert dual-camera observations into real-world laser aiming coordinates using a custom-trained mapping model.