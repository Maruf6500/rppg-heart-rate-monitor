# Contactless Optical Vitals Monitor (rPPG)

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Zero Install](https://img.shields.io/badge/Runtime-Browser%20WebGL%20%2F%20WASM-38bdf8.svg)](#quick-start)
[![Algorithm](https://img.shields.io/badge/Signal%20Processing-POS%20%2B%20CHROM%20Hybrid-a78bfa.svg)](#signal-processing-pipeline)
[![MediaPipe](https://img.shields.io/badge/Vision-MediaPipe%20FaceMesh%20468--pt-10b981.svg)](#anatomical-skin-roi-tracking)

A zero-install, real-time **Remote Photoplethysmography (rPPG)** clinical telemetry web application that extracts **Heart Rate (BPM)**, **Heart Rate Variability (HRV RMSSD)**, **Respiratory Rate**, and **Signal SNR** directly from a live webcam feed or uploaded smartphone video.

![Live rPPG Telemetry Preview](assets/preview.png)

---

## Key Capabilities

* **Real-Time Dual Acquisition:** Works seamlessly with both a **live webcam** (`getUserMedia`) and **uploaded phone videos** (`.mp4`, `.mov`, `.webm`).
* **Anatomical Skin ROI Isolation:** Uses **MediaPipe FaceMesh** (468 facial landmarks) paired with a **YCbCr chrominance skin filter** across the forehead and bilateral malar cheeks—automatically rejecting hair, eyeglasses, shadows, and specular glare.
* **Motion-Robust Hybrid DSP (`js/rppg-engine.js`):** Combines **POS (Plane-Orthogonal-to-Skin)** and **CHROM** spectral power distributions with **1.8-second fast lock-in**, uniform `30 Hz` resampling, **MAD step-spike suppression**, and a **4th-order zero-phase Butterworth bandpass filter** (`0.72–3.2 Hz`).
* **Strict Zero-Reset Safety:** Keeps all vitals strictly at `0` in **Standby** mode and immediately resets buffers and readouts (`0 BPM`, `0 ms`, `0 /min`, `0% Confidence`, flatline waveform) within `< 1s` whenever no subject is detected in frame.
* **Dual Oscilloscope & Broadcast Export:** Displays a synchronized **Arterial PPG Pulse Waveform** alongside a live **Cardiac FFT Power Spectrum (`45–180 BPM`)**, optional **Reference Oximeter/Watch comparison badge**, **CSV telemetry export**, and **1-click `.webm` video recording** in both `16:9` (`1280x720`) and `9:16` (`1080x1920`) mobile formats.

---

## Signal Processing Pipeline

```mermaid
flowchart LR
    A["Webcam / Uploaded Video"] --> B["MediaPipe FaceMesh (360px Work Buffer)"]
    B --> C["Forehead + Cheek Polygons & YCbCr Skin Mask"]
    C --> D["30 Hz Linear Resampling + MAD Despiking"]
    D --> E["Weight-Normalized POS (65%) + CHROM (35%)"]
    E --> F["Moving-Avg Detrend + 4th-Order Butterworth (0.72-3.2 Hz)"]
    F --> G["1024-pt Hann FFT + Parabolic Peak & Sub-Harmonic Guard"]
    G --> H["BPM, HRV (RMSSD), Respiration, SNR & Confidence HUD"]
```

### Mathematical Formulation
1. **Hemoglobin Optical Modulation:** Arterial blood volume pulses modulate dermal light absorption most strongly in the green channel (`~520–560 nm`).
2. **POS Projection (Wang et al., 2017):** Over sliding `1.4 s` windows of temporally normalized RGB channels $\mathbf{C}_n(t) = \mathbf{C}(t)/\mu(\mathbf{C}) - 1$:
   $$S_1 = G_n - B_n, \qquad S_2 = G_n + B_n - 2 R_n, \qquad h = S_1 + \frac{\sigma(S_1)}{\sigma(S_2)} S_2$$
3. **CHROM Projection (De Haan & Jeanne, 2013):**
   $$X_s = 3 R_n - 2 G_n, \qquad Y_s = 1.5 R_n + G_n - 1.5 B_n, \qquad s = X_s - \frac{\sigma(X_s)}{\sigma(Y_s)} Y_s$$
4. **Hybrid Spectral Fusion & Sub-Harmonic Guard:** Normalized band power spectra are fused ($0.65\,P_{\text{POS}} + 0.35\,P_{\text{CHROM}}$) with parabolic sub-bin interpolation and half-frequency verification above `105 BPM` to prevent `2x` harmonic doubling.

---

## Anatomical Skin ROI Tracking

| Region | MediaPipe 468-Landmark Indices | Purpose |
| :--- | :--- | :--- |
| **Forehead** | `109, 10, 338, 297, 337, 151, 108, 67` | High capillary density; minimal expression motion |
| **Left Malar Cheek** | `118, 101, 36, 205, 187, 123` | Strong arterial perfusion; avoids eyes & mouth |
| **Right Malar Cheek** | `347, 330, 266, 425, 411, 352` | Bilateral spatial averaging reduces lighting asymmetry |

All pixels inside these polygons additionally pass a chrominance gate (`Cb ∈ [72, 134]`, `Cr ∈ [128, 180]`, `RGB ∈ (25, 248)`).

---

## Verification & Benchmark Results

### 1. Synthetic DSP Stress Benchmark (`tests/benchmark.html`)
Evaluated in headless Chromium directly against `js/rppg-engine.js`:

| Scenario | Duration | Ground Truth | Estimated | Error | SNR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fast-Lock Startup | `2.2 s` | `72.0 BPM` | `71.14 BPM` | `0.86 BPM` | `-1.28 dB` |
| Bradycardia + Ambient Drift | `8.0 s` | `54.0 BPM` | `53.69 BPM` | `0.31 BPM` | `6.39 dB` |
| Post-Exercise + Noise | `8.0 s` | `136.0 BPM` | `136.22 BPM` | `0.22 BPM` | `8.47 dB` |
| Head Motion (`1.85 Hz`) + Exposure Step | `8.0 s` | `78.0 BPM` | `77.90 BPM` | `0.10 BPM` | `7.16 dB` |
| Variable FPS Jitter (`22–34 Hz`) | `8.0 s` | `84.0 BPM` | `84.15 BPM` | `0.15 BPM` | `8.74 dB` |
| Weak 8-Bit Quantized Signal | `8.0 s` | `66.0 BPM` | `65.85 BPM` | `0.15 BPM` | `7.49 dB` |

* **Mean Absolute Error (MAE):** `0.30 BPM` | **Warm DSP Latency:** `2.8 – 4.5 ms/frame`
* **Step Response (`70 → 112 BPM`):** `70.1 BPM` at `6s` → `110.4 BPM` within `4s` of step → `112.0 BPM` at `12s`.

### 2. End-to-End Compressed `.webm` Video Upload Tests
Tested end-to-end through HTML5 `<video>` decoding, MediaPipe FaceMesh, YCbCr masking, and `RPPGEngine` using synthetic hemoglobin-modulated portrait videos:

| Test Video | True BPM | `t = 5.5s` | `t = 8.2s` | Confidence / Quality |
| :--- | :---: | :---: | :---: | :---: |
| `test_64bpm.webm` | `64` | `64 BPM` | `61 BPM` | `32%` (`FAIR`) |
| `test_82bpm_motion.webm` (lateral sway) | `82` | `82 BPM` | `83 BPM` | `100%` (`EXCELLENT`, `8.0 dB`) |
| `test_108bpm.webm` | `108` | `108 BPM` | `108 BPM` | `100%` (`EXCELLENT`, `7.0 dB`) |

---

## Quick Start

Browsers require `http://localhost` or `https://` (not `file:///`) for webcam permissions.

```bash
git clone https://github.com/Maruf6500/rppg-heart-rate-monitor.git
cd rppg-heart-rate-monitor
python -m http.server 8090
```

Then open:
* **Main Application:** `http://localhost:8090`
* **Automated Benchmark Suite:** `http://localhost:8090/tests/benchmark.html`

> **Lighting Tip for Best Accuracy:** Face soft, flicker-free natural daylight (or a diffused DC LED light) evenly from the front, and remain still for the first `2–6` seconds while the optical pulse buffer stabilizes.

---

## Project Structure

```text
rppg-heart-rate-monitor/
├── index.html              # Clinical UI, video controls, & responsive Tailwind layout
├── js/
│   ├── rppg-engine.js      # 30 Hz resampling, MAD despiking, POS+CHROM, Butterworth, FFT
│   └── app.js              # MediaPipe FaceMesh, YCbCr ROI sampler, dual oscilloscope, WebM recorder
├── tests/
│   └── benchmark.html      # Runnable 6-scenario DSP accuracy & zero-reset verification suite
├── assets/
│   └── preview.png         # Live video-analysis telemetry screenshot
├── .gitignore
├── LICENSE
└── README.md
```

---

## References

1. Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017). *Algorithmic Principles of Remote PPG*. IEEE Transactions on Biomedical Engineering, 64(7), 1479–1491.
2. de Haan, G., & Jeanne, V. (2013). *Robust Pulse Rate From Chrominance-Based rPPG*. IEEE Transactions on Biomedical Engineering, 60(10), 2878–2886.

## Disclaimer

This software is intended strictly for **educational, research, and bioengineering prototyping purposes**. It is **not** a cleared medical device and must not be used for clinical diagnosis or medical decision-making.
