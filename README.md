# 77 GHz FMCW MIMO Automotive Radar — 4D Point-Cloud & OS-CFAR CLI Bench

Industrial **77 GHz FMCW MIMO Automotive 4D Imaging Radar** DSP engine and interactive command-line workbench implementing **2D Range-Doppler FFT**, **2D Ordered-Statistic CFAR (`OS-CFAR`)**, **virtual-array spatial DoA beamforming**, and **4D Cartesian `(X, Y, Z, Velocity)` point-cloud reconstruction** with reproducible `.cf32` IQ forensics.

## Diagnostic Visualizations

![Range-Doppler CFAR Heatmap](plots/01_range_doppler_cfar_heatmap.png)
![Azimuth Angle Spectrum](plots/02_azimuth_angle_spectrum.png)
![4D Cartesian Point Cloud BEV](plots/03_4d_cartesian_pointcloud_bev.png)
![Beat Spectrum and SNR Profile](plots/04_beat_spectrum_and_snr_profile.png)

## Installation & Quickstart

```bash
git clone https://github.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench.git
cd fmcw-mimo-automotive-radar-4d-pointcloud-bench
pip install -e . pytest
pytest -v
```

## Industrial CLI Commands & Usage Playbook

Engineers, researchers, and clients can run the interactive CLI directly via `python3 -m fmcw_radar` (or `fmcw-radar` after `pip install -e .`) to test custom multi-target scenarios, inspect raw `.cf32` radar cubes, tune CFAR thresholds, and benchmark latency.

### 1. Run Built-In 3-Target Validation Self-Test
Validates range resolution (`0.391 m`), velocity resolution (`0.761 m/s`), OS-CFAR detection, and virtual-array azimuth accuracy on the default highway scenario (`18.5 m`, `32.0 m`, `44.5 m`):
```bash
python3 -m fmcw_radar self-test --snr 18 --cfar-mult 6.5
```

### 2. Synthesize a Custom Multi-Target `.cf32` Radar Cube
Generate your own synthetic `complex64` MIMO radar cube with custom targets (`range_m,vel_mps,az_deg,amplitude` separated by `;`) and SHA-256 chain-of-custody hash:
```bash
python3 -m fmcw_radar synth \
  --targets "14.0,-9.5,-16.0,1.2;27.5,0.0,3.5,1.4;41.0,15.0,21.0,1.0" \
  --snr 16 \
  --seed 2026 \
  --out /tmp/custom_highway_3target.cf32
```

### 3. Analyze Any `.cf32` Raw IQ Radar Cube (Yours or Provided Sample)
Run 2D Range-Doppler FFT + 2D OS-CFAR + virtual-array DoA on any `complex64` radar capture and export a structured JSON detection report:
```bash
# Analyze the included reference capture:
python3 -m fmcw_radar analyze \
  --input data/fmcw_77ghz_mimo_3target_8x64x256.cf32 \
  --shape 8,64,256 \
  --fs 20000000 \
  --slope 30e12 \
  --cfar-mult 6.5 \
  --json-out /tmp/radar_detections.json

# Or analyze the custom cube generated in Step 2:
python3 -m fmcw_radar analyze \
  --input /tmp/custom_highway_3target.cf32 \
  --shape 8,64,256 \
  --cfar-mult 6.5
```

### 4. Tune CFAR Sensitivity in Heavy Clutter / Low SNR
Increase `--cfar-mult` (e.g., `8.5`–`10.0`) to suppress false alarms in dense urban clutter, or lower it (`5.0`–`6.0`) to detect weak distant targets:
```bash
python3 -m fmcw_radar self-test --snr 12 --cfar-mult 5.5
```

### 5. Run Multi-SNR Detection & Latency Benchmark
Measure detection completeness and per-frame processing latency (`ms`) across SNR operating points:
```bash
python3 -m fmcw_radar benchmark --snrs 10,14,18,22
```

## Sample Capture & Provenance

- **Reference IQ Cube:** `data/fmcw_77ghz_mimo_3target_8x64x256.cf32` (`(8, 64, 256)` `complex64` at `20 MSPS`, `77 GHz`, `30 THz/s` chirp slope)
- **Benchmark Report:** `reports/fmcw_benchmark_report.json`
- **Integrity Verification:** `sha256sum -c SHA256SUMS`
- **Verification Status:** `8/8 pytest` passing (`hardware_status: NOT_EXECUTED`).

---

## Author & License

- **Author:** Shahnawaz Khurram — Principal RF & DSP Engineer
- **Organization:** [Signal Research Lab](https://github.com/signalresearchlab-dotcom)
- **License:** MIT License (`Copyright (c) 2026 Shahnawaz Khurram — Signal Research Lab`)

## Consulting, Custom R&D & Collaboration

![Signal Research Lab — Consulting & Collaboration](https://raw.githubusercontent.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench/main/SIGNAL_RESEARCH_LAB_SERVICES.png)
