from __future__ import annotations
import argparse, json
from fmcw_radar.processor import process_range_doppler_cfar_4d, synthesize_fmcw_mimo_cube

def main() -> int:
    ap = argparse.ArgumentParser(description="77 GHz FMCW MIMO Automotive 4D Imaging Radar CLI")
    ap.add_argument("--snr", type=float, default=18.0, help="Radar channel SNR (dB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in 3-target 77 GHz 4D MIMO self-test")
    args = ap.parse_args()

    meta = synthesize_fmcw_mimo_cube(snr_db=args.snr)
    res = process_range_doppler_cfar_4d(meta)
    out = {
        "band_ghz": 77.0,
        "range_res_m": meta["range_res_m"],
        "vel_res_mps": meta["vel_res_mps"],
        "num_detections": len(res["detections"]),
        "detections": res["detections"],
    }
    print(json.dumps(out, indent=2))
    return 0 if len(res["detections"]) == 3 else 1

if __name__ == "__main__":
    raise SystemExit(main())
