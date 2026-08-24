# Troubleshooting & Bring-Up Tips

Practical fixes for common problems when starting software on the Jetson.
Add new entries using the format below whenever we discover something that works.

---

## Entry format (use for every new tip)

```
### [Short title]

**Situation:** What you are trying to do and where (e.g. Cursor terminal, SSH, desktop).

**Symptoms:** Error messages or behavior that tells you something is wrong.
             (Omit if the situation alone is enough.)

**How to make it work:** Numbered steps and exact commands.

**Notes:** Optional — why it happens, how to avoid it next time, related tips.
```

---

## Before running anything

Always start from a known-good shell:

```bash
source /mnt/ssd/venv/bin/activate
cd /mnt/ssd/laser-ai
```

Confirm the venv is active — your prompt should show `(venv)`.

---

## Entries

### GUI app fails from Cursor or SSH — no DISPLAY

**Situation:** Running a tkinter app (e.g. the debug dashboard) from a Cursor remote terminal or SSH session on the Jetson (`prfhamil@prfhamil-desktop`).

**Symptoms:**
```
_tkinter.TclError: no display name and no $DISPLAY environment variable
```

**How to make it work:**

1. Point the shell at the Jetson's local desktop display (currently `:0` on this machine):
   ```bash
   export DISPLAY=:0
   export XAUTHORITY=/run/user/1000/gdm/Xauthority
   python dashboard/dashboard.py
   ```

2. If you get a permission / "can't open display" error, run this **once** from a terminal on the Jetson's physical desktop (monitor + keyboard):
   ```bash
   xhost +local:
   ```
   Then retry step 1 from Cursor/SSH.

3. **Alternative:** Open Terminal on the Jetson desktop directly and run the app there — `DISPLAY` is set automatically and you don't need `export`.

**Notes:** Cursor's integrated terminal does not set `DISPLAY`. The GNOME desktop and Xorg are still running on the Jetson; remote shells just can't see them until you export `DISPLAY`. To check which display is active: `ls /tmp/.X11-unix/` — a socket named `X0` means use `:0`.

---

### Debug dashboard — "No trained model" warning

**Situation:** Launching `python dashboard/dashboard.py` before Phase 1 training has saved weights.

**Symptoms:** Yellow warning label: *"No trained model — showing untrained output"*. Inference still runs but gx/gy are meaningless.

**How to make it work:** This is expected. The dashboard uses random weights until `/mnt/ssd/models/mapping_model.pt` exists. No fix needed for bring-up testing — use the panel to verify the UI and inference path. After training, restart the dashboard; it will load weights automatically.

**Notes:** Weights path is fixed at `/mnt/ssd/models/mapping_model.pt` (see `CLAUDE.md`).

---

### Quick sanity check before opening the dashboard

**Situation:** You want to confirm tkinter and the display are wired up before launching the full dashboard.

**How to make it work:**

```bash
source /mnt/ssd/venv/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
python -c "import tkinter as tk; tk.Tk().destroy(); print('tkinter OK')"
```

If that prints `tkinter OK`, run `python dashboard/dashboard.py`.

---

### Helios DAC — Access denied / mock galvo fallback

**Situation:** Galvo is plugged in (`lsusb` shows `1209:e500 Helios Laser DAC`) but the dashboard says mock / USB permissions failed.

**Symptoms:**
```
[Errno 13] Access denied (insufficient permissions)
Mock galvo (Helios unavailable: …)
```

**How to make it work:**

1. Install a udev rule (once) so `plugdev` can talk to the DAC:
   ```bash
   sudo tee /etc/udev/rules.d/99-heliosdac.rules >/dev/null <<'EOF'
   ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="1209", ATTR{idProduct}=="e500", MODE="0660", GROUP="plugdev"
   EOF
   sudo udevadm control --reload-rules
   sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=1209 --attr-match=idProduct=e500
   ```
2. Confirm you are in `plugdev` (`groups`) and the device is group-writable:
   ```bash
   ls -l /dev/bus/usb/*/* | head
   lsusb -d 1209:e500
   ```
3. Unplug/replug the Helios if the node is still `root:root` mode `0644`, then relaunch the dashboard.

**Notes:** The PyPI package `pyhelios` is **not** the Bitlasers DAC library. This project uses `pyusb` via `phase1/helios_usb.py`.

---

### Laser ON does nothing — galvo PCB 5V / GREEN terminals

**Situation:** Quarton laser is powered from the galvo board (`5V`, `GND`, `GREEN`) and board “test mode” turns the beam on, but Helios/dashboard Laser ON does not.

**What it usually means:** With this control board, plugging the ILDA cable auto-switches from onboard show/test to computer mode (`Ixxx` auto ILDA). Laser type must be **`ttL1`** (TTL), not `rGb0` (analog). Wrong ILDA channel/invert still looks like “software doesn’t work.”

**How to make it work (stay on ILDA — no GPIO rewire):**

1. On the LED menu: `Vxxx` → Confirm → set laser type to **`ttL1`**, Confirm to save (persists across power cycles).
2. Keep laser wired to PCB `5V` / `GND` / `GREEN`; ILDA cable plugged into Helios.
3. On the dashboard Galvo panel, click **Probe channels** (eyewear on) and watch which step lights the beam.
4. Leave **ILDA channel** (+ Invert if needed) on the working setting, then use **Laser ON**.

**Master arm:** Laser ON requires an approve dialog. FOV detect / train / YOLO aim will not turn the beam on themselves — arm Laser ON first. Clicking Laser OFF hard-kills the beam even mid-pattern.

**Notes:** Default channel is `intensity` (ILDA single-color blanking). Helios still streams hold frames continuously while the dashboard is open. Board menu buttons: Function / Confirm / Up / Down.

---

### FOV detect finds nothing / Train MLP disabled

**Situation:** Laser works, but **FOV detect** reports no both-camera points, or **Train MLP at this range** says to run FOV detect first.

**How to make it work:**

1. Switch Detection Mode to **Laser scan** and confirm the yellow box appears on **both** camera feeds with Laser ON.
2. Run **FOV detect** (eyewear on) — expands outward along ±X/±Y, then walks corners. Center must be visible to both cameras first. Status line shows a live ETA.
3. If empty: put the beam near center so both feeds show the yellow Laser-scan box, then retry.
4. After a green FOV box is shown, use **Train MLP at this range** (10×10 grid + train). Bounds (with corners) save to `/mnt/ssd/data/fov_bounds.json`.

**Notes:** Galvo moves ramp via `slew_to` and soft-cap at ±0.95. Set-position / train clamp into the FOV box when one is known. Sweep defaults: `settle_ms=50`, `capture_delay_ms=100` (re-read after settle). Dashboard latency EMA is Phase 2 timing, not this settle budget.

---

### YOLO aim / Draw YOLO box looks wrong after a good train

**Situation:** FOV detect + Train MLP finished with high dual-detect count and low val MAE, but **Live track center** / **Live track box** (Phase 2) miss the person.

**What it means:** Phase 1 trains on **laser dot** centroids (`detect_laser`). Phase 2 feeds **YOLO person box centers** (and naive stereo corners for the box outline). The MLP never saw those person points — this is the domain gap, not “not enough settle” and not slow avg latency.

**How to check the MLP itself:**

1. Arm Laser ON, Detection Mode → **Laser scan**.
2. Phase 1 → **Verify laser samples** — replays held-out CSV rows: stereo laser coords → MLP → slew → re-detect. If pixel error is small, the mapping is fine on laser space.
3. **Synthetic check** (formerly “Run validation”) only applies to `--synthetic` models; ignore it after a real FOV train.

**Near-term:** trust laser verify for Phase 1 quality; treat YOLO aim as experimental until a person-point mitigation exists (denser grid alone will not close the gap).

---

### What does “Run validation” / Synthetic check do?

**Situation:** Unclear whether the button proves the real model.

**Answer:** It only runs if `training_summary.json` contains `validation_cases` (written by `phase1/train.py --synthetic`). It compares MLP outputs to the fake synthetic mapping. After **Train MLP at this range**, that key is absent — use **Verify laser samples** instead.

---

### CSI cameras — "No cameras available" or dashboard shows open failure

**Situation:** Two IMX219 CSI cameras are connected to the Jetson Orin Nano, but GStreamer / the dashboard cannot open them.

**Symptoms:**
- `gst-launch-1.0 nvarguscamerasrc sensor-id=0 ...` prints `No cameras available`
- No `/dev/video*` devices: `ls /dev/video*` returns nothing
- Dashboard Camera 1/2 panels show a red error under the feed

**How to make it work:**

1. Confirm cables are seated on the correct CSI ports (CAM0 / CAM1 on the carrier board) and the Jetson is powered off when reseating.
2. Configure the camera device-tree overlay with Jetson-IO (required on a fresh Jetson before CSI sensors appear):
   ```bash
   sudo /opt/nvidia/jetson-io/jetson-io.py
   ```
   Select the carrier board, enable **both** CSI camera connectors for IMX219, save, and reboot when prompted.
3. After reboot, verify the kernel sees cameras:
   ```bash
   ls /dev/video*
   ```
   You should see at least one video device per camera.
4. Test a single camera with GStreamer:
   ```bash
   gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=30 ! \
     'video/x-raw(memory:NVMM),width=640,height=480' ! nvvidconv ! fakesink
   ```
   Repeat with `sensor-id=1` for the second CSI port. If feeds are swapped in the dashboard, swap the `sensor-id` values in `dashboard/dashboard.py` (`_build_camera_panel` calls).
5. Launch the dashboard:
   ```bash
   source /mnt/ssd/venv/bin/activate
   export DISPLAY=:0
   export XAUTHORITY=/run/user/1000/gdm/Xauthority
   python dashboard/dashboard.py
   ```

**Notes:** `nvargus-daemon` must be running (`systemctl is-active nvargus-daemon` → `active`). Camera 1 maps to `sensor-id=0`, Camera 2 to `sensor-id=1` by default. Capture resolution is 1280×720 in `dashboard/camera.py`; the dashboard downscales for display only. Pipelines use leaky single-buffer queues and background reader threads so `read()` always returns the latest frame (not the oldest queued). For fused stereo YOLO inference, re-export the engine: `python phase2/export_yolo_engine.py` (run on the Jetson; takes several minutes).

---

### CSI cameras — jetson-io configured but I2C probe fails (-121)

**Situation:** Jetson-IO overlay is saved and the board boots the `imx219-dual` config, but cameras still won't open.

**Symptoms:**
- Dashboard: `sensor-id=0: failed to open (check CSI cable and jetson-io config)`
- `dmesg | grep imx219` shows:
  ```
  imx219 9-0010: imx219_board_setup: error during i2c read probe (-121)
  imx219 10-0010: imx219_board_setup: error during i2c read probe (-121)
  ```
- Still no `/dev/video*` devices

**What it means:** The kernel overlay is correct — it *expects* IMX219 sensors on both CSI ports. Error **-121** is an I2C communication failure: the Jetson cannot talk to the camera module over the ribbon cable. This is almost always **physical**, not software.

**How to make it work:**

1. **Power off completely** (not just reboot) before touching CSI cables.
2. **Reseat both ribbon cables** on the Jetson carrier board (CAM0 and CAM1) and on each camera board:
   - Lift the black plastic latch, slide the cable fully in, then press the latch down firmly.
   - Contacts must face the correct direction (on the Orin Nano dev kit, contacts typically face **inward toward the module/heatsink**, not toward the board edge — check the silkscreen near each connector).
3. **Try one camera at a time** on CAM0 only to isolate a bad cable or module:
   ```bash
   sudo /opt/nvidia/jetson-io/jetson-io.py
   ```
   Select **single** IMX219 on port A (not dual), save, reboot. If one camera works alone, swap cables/modules to find the faulty one.
4. **Confirm the modules are IMX219** (e.g. Raspberry Pi Camera Module v2). A different sensor needs a different jetson-io overlay.
5. **Check cable type** — Jetson CSI uses 15-pin 1.0 mm pitch; some camera boards ship with 22-pin 0.5 mm cables that need an adapter.
6. After reseating, verify I2C sees the sensor (address `0x10` on buses 9 and 10):
   ```bash
   sudo i2cdetect -y -r 9
   sudo i2cdetect -y -r 10
   ```
   **`UU` at `10` means success** — the IMX219 driver has claimed the sensor. All `--` means no electrical contact yet.
7. When `ls /dev/video*` shows devices and GStreamer works, relaunch the dashboard.

---

### CSI cameras — i2cdetect shows `UU` but dashboard still fails

**Situation:** `sudo i2cdetect -y -r 9` and `10` show `UU` at address `10`, `/dev/video0` exists, and `gst-launch-1.0 nvarguscamerasrc ...` works — but the dashboard reports failed to open.

**Symptoms:**
- Hardware and kernel are fine (`UU` = driver bound to IMX219 at I2C `0x10`)
- `python -c "import cv2; ... GStreamer: NO"` in the venv

**What it means:** The pip `opencv-python` in `/mnt/ssd/venv` is **not built with GStreamer**, so `cv2.VideoCapture(..., cv2.CAP_GSTREAMER)` cannot talk to `nvarguscamerasrc` even though `gst-launch-1.0` can.

**How to make it work:** `dashboard/camera.py` uses `gst-launch-1.0` directly (not OpenCV) for capture. Pull the latest code and relaunch:
```bash
source /mnt/ssd/venv/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
python dashboard/dashboard.py
```
First frame from each camera may take ~2 seconds while the GStreamer pipeline starts.

**Notes:** On this unit, `/boot/extlinux/extlinux.conf` boots `tegra234-p3767-camera-p3768-imx219-dual.dtbo` — no further jetson-io changes needed once I2C shows `UU`.

---

*Last verified bring-up:* 2026-06-24 — both IMX219 sensors show `UU` at I2C `0x10`; GStreamer capture works; dashboard uses gst-launch subprocess (venv OpenCV lacks GStreamer).
