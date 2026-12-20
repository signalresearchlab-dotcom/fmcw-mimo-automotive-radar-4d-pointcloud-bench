import json, subprocess, sys
from pathlib import Path
import numpy as np
from fmcw_radar.processor import parse_target_spec, process_range_doppler_cfar_4d, synthesize_fmcw_mimo_cube

def test_fmcw_mimo_cube_shape():
    m = synthesize_fmcw_mimo_cube()
    assert m["cube"].shape == (8, 64, 256) and np.iscomplexobj(m["cube"])

def test_cfar_detects_all_three_highway_targets():
    m = synthesize_fmcw_mimo_cube(snr_db=18.0)
    res = process_range_doppler_cfar_4d(m)
    dets = res["detections"]
    assert len(dets) == 3
    assert abs(dets[0]["range_m"] - 18.5) < 0.6 and abs(dets[0]["azimuth_deg"] - (-18.0)) < 1.5
    assert abs(dets[1]["range_m"] - 32.0) < 0.6 and abs(dets[1]["velocity_mps"] - 0.0) < 0.8
    assert abs(dets[2]["range_m"] - 44.5) < 0.6 and abs(dets[2]["azimuth_deg"] - 22.0) < 1.5

def test_4d_cartesian_pointcloud_coordinates():
    m = synthesize_fmcw_mimo_cube()
    dets = process_range_doppler_cfar_4d(m)["detections"]
    for d in dets:
        assert np.isclose(np.hypot(d["x_m"], d["y_m"]), d["range_m"], atol=0.1)

def test_low_snr_cfar_resilience():
    m = synthesize_fmcw_mimo_cube(snr_db=12.0, seed=77)
    dets = process_range_doppler_cfar_4d(m)["detections"]
    assert len(dets) == 3

def test_parse_target_spec():
    t = parse_target_spec("12.0,-5.0,-10.0;28.0,9.5,15.0,1.4")
    assert len(t) == 2 and t[0] == (12.0, -5.0, -10.0, 1.0) and t[1] == (28.0, 9.5, 15.0, 1.4)

def test_cli_self_test():
    r = subprocess.run([sys.executable, "-m", "fmcw_radar", "--self-test"], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout)["num_detections"] == 3

def test_cli_synth_and_analyze_roundtrip(tmp_path: Path):
    iq_file = tmp_path / "custom_targets.cf32"
    rep_file = tmp_path / "custom_report.json"
    subprocess.run([
        sys.executable, "-m", "fmcw_radar", "synth",
        "--targets", "14.0,-6.5,-15.0,1.2;36.0,11.0,18.0,1.3",
        "--snr", "20", "--out", str(iq_file),
    ], check=True)
    subprocess.run([
        sys.executable, "-m", "fmcw_radar", "analyze",
        "--input", str(iq_file), "--shape", "8,64,256", "--json-out", str(rep_file),
    ], check=True)
    data = json.loads(rep_file.read_text(encoding="utf-8"))
    assert data["num_detections"] == 2
    assert abs(data["detections"][0]["range_m"] - 14.0) < 0.6
    assert abs(data["detections"][1]["range_m"] - 36.0) < 0.6

def test_cli_benchmark():
    r = subprocess.run([sys.executable, "-m", "fmcw_radar", "benchmark", "--snrs", "12,18"], capture_output=True, text=True, check=True)
    data = json.loads(r.stdout)
    assert len(data["results"]) == 2 and all(row["detected_targets"] == 3 for row in data["results"])
