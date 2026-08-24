
| **Layer**        | **Source of Error**                                  | **Expected Real-World Variance**                       |
| ---------------- | ---------------------------------------------------- | ------------------------------------------------------ |
| **Mechanical**   | Galvo Mirror Axle Jitter & JST Cable Noise           | $\pm 0.024\text{ mm}$                                  |
| **Optical**      | Laser Spot Blooming (Wavelength Divergence)          | $\pm 1.25\text{ mm}$ (Dot Radius width)                |
| **Software**     | Mathematical Transformation & Perspective Flattening | $\pm 0.50\text{ mm}$                                   |
| **Resolution**   | Sub-Pixel High-Res OpenCV Sensor Crop Refinement     | $\pm 0.20\text{ mm}$                                   |
| **SYSTEM TOTAL** | **Combined Practical Tracking Repeatability**        | **$\approx \pm 1.5\text{ mm}$ to $\pm 2.0\text{ mm}$** |
