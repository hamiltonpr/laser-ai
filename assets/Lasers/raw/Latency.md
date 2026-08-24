
Camera -> Nano Jetson -> helios

| **Pipeline Stage**                         | **Latency Contribution** | **Processing Notes**                                                                                                                                              |
| ------------------------------------------ | ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Hardware Capture & Transfer**         | 33.0 ms                  | Fixed time for the sensor to capture and stream the MJPEG frame over USB.                                                                                         |
| **2. Hardware Scaling ($640 \times 640$)** | 1.5 ms                   | Executed inside video memory using Jetson hardware acceleration.                                                                                                  |
| **3. TensorRT AI Inference**               | 8.0 ms                   | Lightweight object detection (YOLO) running on dedicated Tensor Cores.                                                                                            |
| **4. High-Res Crop & Refine**              | 2.0 ms                   | Fast OpenCV geometric math tracking on the small native crop.                                                                                                     |
| **5. AI Mapping Transformation**           | 0.5 ms                   | Quick coordinate math translation performed on the CPU.                                                                                                           |
| **6. Helios USB DAC Write**                | 1.0 ms                   | Native point streaming over USB using a compiled C++ library wrapper.                                                                                             |
| **7. Helios -> Galvo & Laser Driver**      | 0.1 ms                   | **Electronic Propagation:** The Helios DAC drops analog voltages down the DB25 cable while the Quarton TTL driver switches states instantly ($<50\,\mu\text{s}$). |
| **8. galvo moves laser**                   | 2.5 ms                   | **Mechanical Inertia:** The average physical flight and settling time for the 20kpps mirror motors to swing across a standard tracking frame arc.                 |
| **Total End-to-End Latency**               | **48.6 ms**              | **Total reaction time from camera input to laser output.**                                                                                                        |
