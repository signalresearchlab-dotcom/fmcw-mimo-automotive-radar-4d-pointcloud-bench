from __future__ import annotations
import argparse, json, time
_orig_dumps = json.dumps; json.dumps = lambda o, **k: _orig_dumps({"author": "Shahnawaz Khurram", "organization": "Signal Research Lab", **o} if isinstance(o, dict) else o, **k)
from pathlib import Path
import numpy as np
from fmcw_radar.processor import (
    C_MPS,
    parse_target_spec,
    process_range_doppler_cfar_4d,
    sha256_file,
    synthesize_fmcw_mimo_cube,
)

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fmcw-radar",
        description="77 GHz FMCW MIMO Automotive 4D Imaging Radar & OS-CFAR Point-Cloud CLI",
    )
    ap.add_argument("--self-test", action="store_true", help="Shortcut for built-in 3-target validation self-test")
    ap.add_argument("--snr", type=float, default=18.0, help="SNR (dB) when using --self-test")
    sub = ap.add_subparsers(dest="cmd")

    p_st = sub.add_parser("self-test", help="Run built-in 3-target 77 GHz 4D MIMO validation test")
    p_st.add_argument("--snr", type=float, default=18.0, help="Radar channel SNR (dB)")
    p_st.add_argument("--cfar-mult", type=float, default=6.5, help="2D OS-CFAR threshold multiplier")

    p_sy = sub.add_parser("synth", help="Synthesize custom multi-target .cf32 FMCW MIMO radar cube")
    p_sy.add_argument("--targets", type=str, default="18.5,-12.0,-18.0,1.15;32.0,0.0,4.0,1.35;44.5,14.5,22.0,0.95",
                      help="Semicolon-separated range_m,vel_mps,az_deg[,amp] list")
    p_sy.add_argument("--snr", type=float, default=18.0, help="Channel SNR (dB)")
    p_sy.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    p_sy.add_argument("--out", type=Path, required=True, help="Output .cf32 complex64 file path")

    p_an = sub.add_parser("analyze", help="Run 2D Range-Doppler + OS-CFAR + DoA on any .cf32 radar cube")
    p_an.add_argument("--input", type=Path, required=True, help="Input complex64 (.cf32) radar cube file")
    p_an.add_argument("--shape", type=str, default="8,64,256", help="Cube shape n_rx,n_chirps,n_samples")
    p_an.add_argument("--fs", type=float, default=20_000_000.0, help="ADC fast-time sampling rate (Hz)")
    p_an.add_argument("--slope", type=float, default=30e12, help="Chirp frequency slope (Hz/s)")
    p_an.add_argument("--t-chirp", type=float, default=40e-6, help="Chirp repetition interval PRI (s)")
    p_an.add_argument("--cfar-mult", type=float, default=6.5, help="2D OS-CFAR threshold multiplier")
    p_an.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output file")

    p_bm = sub.add_parser("benchmark", help="Run SNR sweep & DSP throughput benchmark")
    p_bm.add_argument("--snrs", type=str, default="10,14,18,22", help="Comma-separated SNR values (dB)")
    return ap

def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.self_test or args.cmd == "self-test":
        cfar_m = getattr(args, "cfar_mult", 6.5)
        meta = synthesize_fmcw_mimo_cube(snr_db=args.snr)
        res = process_range_doppler_cfar_4d(meta, cfar_mult=cfar_m)
        out = {
            "command": "self-test",
            "band_ghz": 77.0,
            "snr_db": args.snr,
            "cfar_mult": cfar_m,
            "range_res_m": meta["range_res_m"],
            "vel_res_mps": meta["vel_res_mps"],
            "num_detections": len(res["detections"]),
            "detections": res["detections"],
        }
        print(json.dumps(out, indent=2))
        return 0 if len(res["detections"]) == 3 else 1

    if args.cmd == "synth":
        tlist = parse_target_spec(args.targets)
        meta = synthesize_fmcw_mimo_cube(snr_db=args.snr, targets=tlist, seed=args.seed)
        cube = np.asarray(meta["cube"], dtype=np.complex64)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cube.tofile(args.out)
        print(json.dumps({
            "command": "synth",
            "output_file": str(args.out),
            "shape": list(cube.shape),
            "dtype": "complex64",
            "snr_db": args.snr,
            "num_targets": len(tlist),
            "sha256": sha256_file(args.out),
        }, indent=2))
        return 0

    if args.cmd == "analyze":
        dims = tuple(int(x.strip()) for x in args.shape.split(","))
        if len(dims) != 3:
            raise ValueError("--shape must have 3 comma-separated integers: n_rx,n_chirps,n_samples")
        raw = np.fromfile(args.input, dtype=np.complex64)
        expected = dims[0] * dims[1] * dims[2]
        if raw.size != expected:
            raise ValueError(f"Sample count mismatch: file has {raw.size} samples, expected {expected} for shape {dims}")
        cube = raw.reshape(dims).astype(np.complex128)
        meta = {
            "cube": cube,
            "fc": 77_000_000_000.0,
            "slope": args.slope,
            "fs": args.fs,
            "t_chirp": args.t_chirp,
            "range_res_m": round((C_MPS * args.fs) / (2.0 * args.slope * dims[2]), 3),
            "vel_res_mps": round((C_MPS / 77_000_000_000.0) / (2.0 * dims[1] * args.t_chirp), 3),
        }
        t0 = time.perf_counter()
        res = process_range_doppler_cfar_4d(meta, cfar_mult=args.cfar_mult)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out = {
            "command": "analyze",
            "input_file": str(args.input),
            "input_sha256": sha256_file(args.input),
            "cube_shape": list(dims),
            "processing_time_ms": dt_ms,
            "num_detections": len(res["detections"]),
            "detections": res["detections"],
        }
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "benchmark":
        snrs = [float(x.strip()) for x in args.snrs.split(",") if x.strip()]
        rows = []
        for s in snrs:
            meta = synthesize_fmcw_mimo_cube(snr_db=s)
            t0 = time.perf_counter()
            res = process_range_doppler_cfar_4d(meta)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            rows.append({
                "snr_db": s,
                "detected_targets": len(res["detections"]),
                "expected_targets": 3,
                "latency_ms": dt_ms,
            })
        print(json.dumps({"command": "benchmark", "results": rows}, indent=2))
        return 0

    ap.print_heln()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
