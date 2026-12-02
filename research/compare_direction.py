#!/usr/bin/env python3
"""Compara salidas de scripts/rsl_rl/eval_direction.py: adelante vs atras, uno o varios runs.

Uso:
    python research/compare_direction.py research/runs/direction_eval/*.json
    python research/compare_direction.py a.json b.json --buckets fwd_fast bwd_fast
"""

import argparse
import json
from pathlib import Path

ROWS = [
    # (clave, etiqueta, formato)
    ("samples", "muestras (env*paso)", "{:.0f}"),
    ("cmd_speed", "rapidez pedida m/s", "{:.2f}"),
    ("speed_ratio", "velocidad lograda / pedida", "{:.3f}"),
    ("track_exp", "tracking exp (std 0.5)", "{:.3f}"),
    ("lin_vel_err", "error de velocidad m/s", "{:.3f}"),
    ("drift_across_cmd_abs", "deriva lateral m/s", "{:.3f}"),
    ("yaw_rate_err_abs", "error de giro rad/s", "{:.3f}"),
    ("stride_hz_mean", "cadencia Hz", "{:.2f}"),
    ("step_length_m", "largo de paso m", "{:.3f}"),
    ("duty_mean", "duty factor", "{:.3f}"),
    ("sync_diagonal", "sincronia diagonal (trote=1)", "{:.3f}"),
    ("sync_same_side", "sincronia mismo lado", "{:.3f}"),
    ("sync_front_back", "sincronia del/tras juntas", "{:.3f}"),
    ("swing_peak_height_mean", "altura pico del pie m", "{:.3f}"),
    ("knee_height_mean", "altura rodilla m", "{:.3f}"),
    ("impact_force_mean", "fuerza de pisada N", "{:.1f}"),
    ("pitch_deg", "cabeceo medio deg (+ nariz abajo)", "{:+.2f}"),
    ("pitch_deg_std", "cabeceo std deg", "{:.2f}"),
    ("roll_deg", "rolido medio deg", "{:+.2f}"),
    ("roll_deg_std", "rolido std deg", "{:.2f}"),
    ("base_height", "altura torso m", "{:.3f}"),
    ("base_vz_abs", "rebote |vz| m/s", "{:.3f}"),
    ("ang_vel_xy_sq", "ang_vel_xy^2", "{:.3f}"),
    ("joint_dev", "desvio de pose default rad", "{:.3f}"),
    ("torque_abs", "torque medio Nm", "{:.2f}"),
    ("torque_sat_rate", "saturacion de torque", "{:.3f}"),
    ("action_rate", "action rate", "{:.3f}"),
    ("falls_per_min", "caidas / min", "{:.3f}"),
]
PER_FOOT = [
    ("duty_per_foot", "duty", "{:.2f}"),
    ("stride_hz_per_foot", "cadencia Hz", "{:.2f}"),
    ("swing_peak_height_per_foot", "pico pie m", "{:.3f}"),
    ("knee_height_per_foot", "rodilla m", "{:.3f}"),
    ("impact_force_per_foot", "pisada N", "{:.0f}"),
]


def fmt(value, pattern):
    return "-" if value is None else pattern.format(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--buckets", nargs="+", default=["fwd_slow", "bwd_slow", "fwd_fast", "bwd_fast", "lateral"])
    parser.add_argument("--per-foot", action="store_true", help="Agrega la tabla por pata")
    args = parser.parse_args()

    runs = [json.loads(p.read_text()) for p in args.results]
    for i, r in enumerate(runs):
        print(f"[{i}] {r['run']}  ({r['num_envs']} envs x {r['num_steps']} pasos)")
    print()

    cols = [(i, b) for b in args.buckets for i in range(len(runs))]
    header = f"{'':34s}" + "".join(f"{b + ' [' + str(i) + ']':>15s}" for i, b in cols)
    print(header)
    print("-" * len(header))
    for key, label, pattern in ROWS:
        cells = [fmt(runs[i]["buckets"].get(b, {}).get(key), pattern) for i, b in cols]
        print(f"{label:34s}" + "".join(f"{c:>15s}" for c in cells))

    if args.per_foot:
        feet = runs[0]["foot_names"]
        for key, label, pattern in PER_FOOT:
            print(f"\n{label} por pata")
            for foot in feet:
                cells = [fmt((runs[i]["buckets"].get(b, {}).get(key) or {}).get(foot), pattern) for i, b in cols]
                print(f"  {foot:32s}" + "".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    main()
