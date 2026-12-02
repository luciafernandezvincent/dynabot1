#!/usr/bin/env python3
"""Documenta un experimento de la tanda sea_delay_range.

Deja, para cada experimento, en research/experiment_docs/sea_delay_range/ (y una copia en
research/runs/sea_delay_range/<name>/):
  <name>.yaml  hiperparametros (delta, base, config efectiva) + score y metricas clave
  <name>.txt   explicacion de por que se eligieron los cambios (la escribe el agente)

Uso: python research/document_sea.py <name> <archivo_explicacion.txt>
"""
import json
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
VARIANT = "sea_natural"
KEYS = (
    "velocity_tracking_accuracy_0to1", "fall_rate_per_episode", "duty_factor_mean", "stride_frequency_hz_mean",
    "foot_clearance_peak_m", "knee_height_min_backward_m", "knee_height_min_forward_m", "impact_force_mean",
    "orientation_stability_0to1", "orientation_smoothness_0to1", "movement_smoothness", "joint_deviation_mean_rad",
    "standstill_joint_vel_rms_rad_s", "standstill_action_rate_mean", "standstill_base_speed_mps",
    "standstill_yaw_rate_rad_s", "standstill_footstep_rate_hz",
)


def main() -> int:
    name, txt = sys.argv[1], Path(sys.argv[2])
    run_dir = ROOT / "research" / "runs" / VARIANT / name
    docs = ROOT / "research" / "experiment_docs" / VARIANT
    docs.mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load((run_dir / "hiperparametros.yaml").read_text())
    record = None
    for line in (ROOT / "research" / "runs" / VARIANT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] == name:
            record = r
    if record and record.get("status") == "ok":
        m = record["metrics"]
        doc = {
            "experimento": name,
            "score": round(record["score"], 4),
            "valido": record["valid"],
            "terminos_score": {k: round(v, 4) for k, v in record["score_breakdown"]["terms"].items()},
            "metricas": {k: m.get(k) for k in KEYS},
            "video": record.get("video_path"),
            **{k: v for k, v in doc.items() if k != "experimento"},
        }
    else:
        doc["status"] = record.get("status") if record else "sin registro"
    for out in (docs / f"{name}.yaml", run_dir / f"{name}.yaml"):
        out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    for out in (docs / f"{name}.txt", run_dir / f"{name}.txt"):
        shutil.copyfile(txt, out)
    print(f"[OK] {docs / name}.yaml/.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
