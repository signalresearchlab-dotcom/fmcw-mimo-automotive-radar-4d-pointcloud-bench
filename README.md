# 77 GHz FMCW MIMO Automotive Radar — 4D Point-Cloud Benchmark

Automotive 77 GHz FMCW MIMO radar DSP pipeline implementing 2D Range-Doppler processing, CFAR detection, virtual-array azimuth estimation, and 4D Cartesian point-cloud synthesis.

## Diagnostic Visualizations

![Range-Doppler CFAR Heatmap](https://raw.githubusercontent.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench/main/plots/01_range_doppler_cfar_heatmap.png)
![Azimuth Angle Spectrum](https://raw.githubusercontent.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench/main/plots/02_azimuth_angle_spectrum.png)
![4D Cartesian Point Cloud BEV](https://raw.githubusercontent.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench/main/plots/03_4d_cartesian_pointcloud_bev.png)
![Beat Spectrum and SNR Profile](https://raw.githubusercontent.com/signalresearchlab-dotcom/fmcw-mimo-automotive-radar-4d-pointcloud-bench/main/plots/04_beat_spectrum_and_snr_profile.png)

## Quickstart & CLI

    pip install numpy matplotlib pytest
    PYTHONPATH=. pytest -v
    PYTHONPATH=. python3 -m fmcw_radar --self-test

## Sample Capture & Provenance

- Cube shape: `(8, 64, 256)` complex64 (`.cf32`) at 20 MSPS
- Targets verified: 18.5 m, 32.0 m, 44.5 m
- Checksums: `sha256sum -c SHA256SUMS`
