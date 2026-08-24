**Jetson Setup State — June 22 2026**

**Hardware**

- NVIDIA Jetson Orin Nano Dev Kit 8GB
- 256GB NVMe SSD (Fikwot FN501 Pro) mounted at `/mnt/ssd`
- Boot: JetPack 6.2 on 32GB microSD (~82% full — OS + JetPack libraries only)
- SSD: ~2% used, 220GB free — all project work lives here

**Network & Access**

- Jetson IP: `10.0.0.75` (WiFi)
- Username: `prfhamil`
- SSH from Windows PowerShell: `ssh prfhamil@10.0.0.75`

**Dev Workflow**

- Code written in Cursor on main machine → pushed to private GitHub repo → pulled onto Jetson
- Git credentials stored via `credential.helper store` using a Personal Access Token
- Repo lives at `/mnt/ssd/<repo-folder>`

**Python Environment**

- System Python: 3.10.12
- Virtual environment: `/mnt/ssd/venv` — auto-activates on login via `~/.bashrc`
- Always activate manually if needed: `source /mnt/ssd/venv/bin/activate`
- pip tmp and cache redirected to SSD via `PIP_CACHE_DIR` and `TMPDIR` in `~/.bashrc`

**Installed Packages (inside venv)**

|Package|Version|Source|
|---|---|---|
|torch|2.8.0|`pypi.jetson-ai-lab.io/jp6/cu126`|
|torchvision|0.23.0|`pypi.jetson-ai-lab.io/jp6/cu126`|
|ultralytics|8.4.75|pip|
|opencv (cv2)|4.13.0|pip|
|pandas|2.3.3|pip|
|pyhelios|2.2.4|pip (import as `pyhelios` lowercase)|
|numpy|1.26.4|pip (pinned to `<2` — required by torch)|
|onnx|1.22.0|pip|
|onnxslim|0.1.94|pip|
|tensorrt|10.3.0|JetPack system install, linked via `jetpack.pth`|

**Key install notes:**

- Torch must come from `pypi.jetson-ai-lab.io` — never from generic pip, it won't have CUDA support
- Install ultralytics with `--no-deps` to prevent it overwriting torch
- `onnxruntime-gpu` is unavailable for aarch64 — not needed for TensorRT export, ignore the warning
- TensorRT is a JetPack system package at `/usr/lib/python3.10/dist-packages/tensorrt` — made available to venv via `/mnt/ssd/venv/lib/python3.10/site-packages/jetpack.pth`
- `libcusparselt0` installed via `cusparselt-local-tegra-repo-ubuntu2204-0.7.1_1.0-1_arm64.deb` from NVIDIA

**Models**

- `/mnt/ssd/models/yolov8n.pt` — YOLOv8n PyTorch weights (6.2MB)
- `/mnt/ssd/models/yolov8n.engine` — TensorRT FP16 compiled engine (8.8MB), compiled for this specific Jetson hardware

**Verified working:**

- `torch.cuda.is_available()` → `True`
- YOLOv8n TensorRT FP16 engine loads and runs inference successfully

**Next step: Step 4 — MLP skeleton**