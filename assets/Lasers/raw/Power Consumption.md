### 1. Component Power Consumption Specs (DC Rails)

| **Component**                       | **Input Voltage (DC)**       | **Average Running Power**  | **Peak Surge Budget** | **Notes / Mobility Impact**                                                                                                    |
| ----------------------------------- | ---------------------------- | -------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| **NVIDIA Jetson Orin Nano (8GB)**   | $9\text{V} - 20\text{V}$     | $7.0\text{W}$              | $15.0\text{W}$        | Runs the entire dual-camera capture, OpenCV scaling, and TensorRT YOLO AI pipeline. **Comes with its own plug to the wall.**   |
| **Laser Galvos & Drivers (20kpps)** | $\pm 15\text{V}$ (Dual Rail) | $30.0\text{W}$             | $45.0\text{W}$        | Consumes more power when mirrors snap rapidly to draw bounding boxes due to mechanical inertia. **Should plug into the wall.** |
| **Quarton 5mW Green Laser**         | $5\text{V}$                  | $0.3\text{W}$              | $0.5\text{W}$         | Negligible draw ($\approx 60\text{mA}$). Power can be pulled straight from the Show Card harness. **NEEDS A POWER SUPPLY**     |
| **Helios Laser DAC**                | $5\text{V}$ (via USB)        | $1.25\text{W}$             | $1.25\text{W}$        | Fully powered by the Jetson's USB bus; included inside the Jetson's upper power envelope.                                      |
| **SYSTEM TOTALS**                   | —                            | **$\approx 38.5\text{W}$** | **$61.7\text{W}$**    | **Target a $65\text{W}$ minimum continuous mobile power supply delivery.**                                                     |

### 2. Mobile Robot Power Distribution Topology

To run this safely on a mobile platform, you bypass the $110\text{V}$ AC silver transformer box entirely and route your main battery through dedicated high-efficiency DC-to-DC regulators.

|**Power Channel**|**Target Hardware**|**Required Regulator Type**|**Wiring Configuration**|
|---|---|---|---|
|**Channel A**|Jetson Orin Nano|High-Efficiency $12\text{V}$ or $19\text{V}$ DC Buck Regulator|Steps main battery down to a stable voltage fed straight into the Jetson's barrel jack.|
|**Channel B**|20kpps Galvo Driver Boards|Industrial Dual-Output Regulator (e.g., $24\text{V}$ Input to $\pm15\text{V}$ Output)|Splices raw battery power into a positive $+15\text{V}$ line, a negative $-15\text{V}$ line, and a common Ground wire.|
|**Channel C**|Quarton Laser Module|Tiny $5\text{V}$ Buck Regulator|Powers the Red ($5\text{V}$) and Black ($\text{GND}$) wires on the Show Card to cleanly match the Helios DAC logic.|

### 3. Battery Longevity Reference (Based on a $24\text{V}$ Battery)

|**Battery Capacity (at 24V)**|**Total Energy Capacity**|**Estimated Run-Time (Continuous Tracking)**|
|---|---|---|
|**3 Ah** (Small / Lightweight)|$72\text{ Wh}$|$\approx 1.6 \text{ Hours}$|
|**5 Ah** (Standard Robot Pack)|$120\text{ Wh}$|$\approx 2.6 \text{ Hours}$|
|**10 Ah** (Extended Endurance)|$240\text{ Wh}$|$\approx 5.3 \text{ Hours}$|