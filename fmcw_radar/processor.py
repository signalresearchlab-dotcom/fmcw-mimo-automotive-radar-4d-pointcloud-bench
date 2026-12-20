from __future__ import annotations
import hashlib, math
from pathlib import Path
import numpy as np

C_MPS = 299_792_458.0

def synthesize_fmcw_mimo_cube(
    n_rx: int = 8,
    n_chirps: int = 64,
    n_samples: int = 256,
    fc: float = 77_000_000_000.0,
    slope: float = 30e12,
    fs: float = 20_000_000.0,
    t_chirp: float = 40e-6,
    snr_db: float = 18.0,
    seed: int = 2026,
) -> dict:
    """Synthesize 3D FMCW MIMO radar data cube (n_rx, n_chirps, n_samples) with 3 highway targets."""
    rng = np.random.default_rng(seed)
    lam = C_MPS / fc
    t_fast = np.arange(n_samples, dtype=np.float64) / fs
    t_slow = np.arange(n_chirps, dtype=np.float64) * t_chirp
    rx_idx = np.arange(n_rx, dtype=np.float64)

    # 3 targets: (range_m, velocity_mps, azimuth_deg, rcs_amp)
    targets = [
        (18.5, -12.0, -18.0, 1.15),  # Oncoming fast vehicle left lane
        (32.0,   0.0,   4.0, 1.35),  # Stationary highway barrier/truck ahead
        (44.5, +14.5, +22.0, 0.95),  # Receding vehicle right lane
    ]

    cube = np.zeros((n_rx, n_chirps, n_samples), dtype=np.complex128)
    for r0, vel, az_deg, amp in targets:
        f_beat = (2.0 * slope * r0) / C_MPS
        f_dopp = (2.0 * vel) / lam
        az_rad = math.radians(az_deg)
        # Spatial phase across half-wavelength virtual array
        spatial_ph = -math.pi * rx_idx * math.sin(az_rad)
        fast_ph = 2.0 * math.pi * f_beat * t_fast
        slow_ph = 2.0 * math.pi * f_dopp * t_slow
        cube += amp * np.exp(1j * (spatial_ph[:, None, None] + slow_ph[None, :, None] + fast_ph[None, None, :]))

    sig_pwr = max(float(np.mean(np.abs(cube) ** 2)), 1e-20)
    noise_pwr = sig_pwr / (10.0 ** (snr_db / 10.0))
    noise = (rng.normal(0.0, math.sqrt(noise_pwr / 2.0), cube.shape)
             + 1j * rng.normal(0.0, math.sqrt(noise_pwr / 2.0), cube.shape))
    cube += noise

    return {
        "cube": cube,
        "fc": fc,
        "slope": slope,
        "fs": fs,
        "t_chirp": t_chirp,
        "targets": targets,
        "range_res_m": round((C_MPS * fs) / (2.0 * slope * n_samples), 3),
        "vel_res_mps": round((C_MPS / fc) / (2.0 * n_chirps * t_chirp), 3),
    }

def process_range_doppler_cfar_4d(meta: dict, guard: int = 2, train: int = 4, cfar_mult: float = 6.5) -> dict:
    """Run 2D Range-Doppler FFT, 2D OS-CFAR target detection & virtual-array azimuth beamforming."""
    cube = meta["cube"]
    n_rx, n_chirps, n_samples = cube.shape
    fc, slope, fs, t_chirp = meta["fc"], meta["slope"], meta["fs"], meta["t_chirp"]
    lam = C_MPS / fc

    win_r = np.hanning(n_samples)[None, None, :]
    win_d = np.hanning(n_chirps)[None, :, None]
    rd_cube = np.fft.fftshift(np.fft.fft2(cube * win_r * win_d, axes=(1, 2)), axes=1)
    # Non-coherent integration across all 8 virtual RX channels
    rd_mag = np.mean(np.abs(rd_cube) ** 2, axis=0)

    r_axis = (np.arange(n_samples, dtype=np.float64) * fs / float(n_samples)) * (C_MPS / (2.0 * slope))
    v_axis = (np.arange(-n_chirps // 2, n_chirps // 2, dtype=np.float64) / (float(n_chirps) * t_chirp)) * (lam / 2.0)

    # 2D Ordered-Statistic CFAR (75th percentile of training window) + local maximum check
    pad = guard + train
    detections = []
    angle_grid = np.linspace(-60.0, 60.0, 481)
    rx_idx = np.arange(n_rx, dtype=np.float64)
    steer_mat = np.exp(-1j * math.pi * np.outer(rx_idx, np.sin(np.radians(angle_grid))))

    for d_idx in range(pad, n_chirps - pad):
        for r_idx in range(pad, n_samples // 2):
            cut = float(rd_mag[d_idx, r_idx])
            patch = rd_mag[d_idx - pad : d_idx + pad + 1, r_idx - pad : r_idx + pad + 1]
            if cut < float(np.max(patch)):
                continue
            mask = np.ones(patch.shape, dtype=bool)
            mask[train : train + 2 * guard + 1, train : train + 2 * guard + 1] = False
            train_cells = patch[mask]
            os_noise = float(np.percentile(train_cells, 75))
            if cut > cfar_mult * max(os_noise, 1e-12):
                # Virtual array spatial spectrum at detected (d_idx, r_idx) bin
                snap = rd_cube[:, d_idx, r_idx]
                ang_spec = np.abs(snap.conj().T @ steer_mat)
                az_est = float(angle_grid[int(np.argmax(ang_spec))])
                r_est = float(r_axis[r_idx])
                v_est = float(v_axis[d_idx])
                x_m = r_est * math.sin(math.radians(az_est))
                y_m = r_est * math.cos(math.radians(az_est))
                detections.append({
                    "range_m": round(r_est, 2),
                    "velocity_mps": round(v_est, 2),
                    "azimuth_deg": round(az_est, 2),
                    "x_m": round(x_m, 2),
                    "y_m": round(y_m, 2),
                    "snr_db": round(10.0 * math.log10(cut / max(os_noise, 1e-12)), 1),
                })

    detections.sort(key=lambda item: item["range_m"])
    return {
        "rd_power_db": 10.0 * np.log10(np.maximum(rd_mag[:, : n_samples // 2], 1e-12)),
        "r_axis": r_axis[: n_samples // 2],
        "v_axis": v_axis,
        "detections": detections,
    }

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
