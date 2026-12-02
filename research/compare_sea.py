#!/usr/bin/env python3
"""Imprime metricas clave de varios experimentos de sea_natural lado a lado."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
recs = {}
for line in (ROOT / "research/runs/sea_natural/results.jsonl").read_text().splitlines():
    r = json.loads(line); recs[r["name"]] = r
names = sys.argv[1:] or list(recs)
rows = [("score", lambda r: r["score"], "{:.4f}"), ("standstill", lambda r: r["score_breakdown"]["terms"].get("standstill"), "{:.3f}")]
for k, f in [("velocity_tracking_accuracy_0to1", "{:.3f}"), ("fall_rate_per_episode", "{:.3f}"), ("duty_factor_mean", "{:.3f}"),
             ("stride_frequency_hz_mean", "{:.2f}"), ("foot_clearance_peak_m", "{:.4f}"), ("knee_height_min_backward_m", "{:.4f}"),
             ("knee_height_min_forward_m", "{:.4f}"), ("impact_force_mean", "{:.1f}"), ("orientation_stability_0to1", "{:.4f}"),
             ("orientation_smoothness_0to1", "{:.3f}"), ("movement_smoothness", "{:.4f}"), ("joint_deviation_mean_rad", "{:.3f}"),
             ("standstill_joint_vel_rms_rad_s", "{:.3f}"), ("standstill_action_rate_mean", "{:.4f}"), ("standstill_base_speed_mps", "{:.4f}"),
             ("standstill_yaw_rate_rad_s", "{:.3f}"), ("standstill_footstep_rate_hz", "{:.2f}"),
             ("foot_clearance_mean_m", "{:.4f}"), ("step_length_m", "{:.3f}"), ("speed_bin_slow_step_length_m", "{:.3f}"),
             ("speed_bin_slow_stride_hz", "{:.2f}"), ("speed_bin_slow_speed_ratio", "{:.3f}"),
             ("speed_bin_mid_step_length_m", "{:.3f}"), ("speed_bin_fast_step_length_m", "{:.3f}")]:
    rows.append((k, (lambda k: lambda r: r["metrics"].get(k))(k), f))
# rebote del torso (m/s^2): la metrica del objetivo "que no salte"; no entra en el score
for d in ("forward", "backward"):
    rows.append((f"base_acc_z_{d}", (lambda d: lambda r: r["metrics"]["smoothness_by_direction"].get(d, {}).get("base_acc_z_mean"))(d), "{:.2f}"))
print(f"{'':32}" + "".join(f"{n[:22]:>24}" for n in names))
for label, get, fmt in rows:
    cells = []
    for n in names:
        r = recs.get(n)
        v = get(r) if r and r.get("status") == "ok" else None
        cells.append(f"{fmt.format(v) if v is not None else '-':>24}")
    print(f"{label[:32]:32}" + "".join(cells))
for n in names:
    r = recs.get(n)
    if r and r.get("status") != "ok": print(n, r.get("status"), r.get("error", "")[-300:])
