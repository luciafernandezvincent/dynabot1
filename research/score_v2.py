#!/usr/bin/env python3
"""Score v2 para la tanda sea_natural (PROPUESTA, no reemplaza a score.py).

Diferencias con score.py (03/11/2026):

1. Referencias re-ancladas al regimen SEA actual: promedio de las dos seeds de la receta base
   de sea_natural (baseline_natural_5120 seed 42 y exp_614_baseline_seed7 seed 7). score.py usa
   baseline_ar (21/08, sin SEA ni delay) para casi todo, y con eso impacto y despeje quedan
   saturados/clavados para todas las corridas SEA. Se promedian dos seeds porque
   baseline_natural_5120 sola es un outlier con suerte (quietud que no se reproduce).

2. velocity_tracking con rampa lineal por tramos: 0.0 en ref-0.20, 0.5 en ref, 1.0 en 1.0.
   En score.py se usa x/(x+ref) con x en [0,1] y ref=0.97, que tiene techo 0.507: el termino
   de mas peso (0.234) casi no discrimina y exp_604 (abandona lo rapido, tracking 0.71) quedaba 1ro.

3. Nuevo termino `rebound`: aceleracion vertical media del torso (base_acc_z_mean, promedio
   adelante/atras de smoothness_by_direction). Es el "no saltar" del pedido y no entraba.
   Peso 0.07; el resto de los pesos se escala x0.93.

slow_gait, gait, gate, caidas y restricciones duras quedan iguales que en score.py.

Uso:
    python research/score_v2.py logs/rsl_rl/anymal_d_flat/sea_natural/*/eval/results.json
    python research/score_v2.py ... --compare     # tabla v1 vs v2 ordenada por v2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as v1  # noqa: E402

_SCALE = 0.93
WEIGHTS = {name: w * _SCALE for name, w in v1.WEIGHTS.items()}
WEIGHTS["rebound"] = 1.0 - sum(WEIGHTS.values())  # = 0.07

# Referencias: media de baseline_natural_5120 y exp_614_baseline_seed7 (sea_natural, 5120 envs).
REF_VELOCITY_TRACKING = 0.9089
TRACKING_ZERO_BELOW = 0.20  # el termino vale 0 a esta distancia debajo de la referencia
REF_ORIENTATION_VARIANCE = 0.000275
REF_ANGULAR_ACC = 5.7546
REF_JOINT_ACC = 0.013265
REF_IMPACT_FORCE = 105.03
REF_FOOT_CLEARANCE = 0.04272
REF_KNEE_CLEARANCE_MIN = 0.04405
REF_STANDSTILL_JOINT_VEL_RMS = 0.2600
REF_STANDSTILL_ACTION_RATE = 0.04858
REF_STANDSTILL_BASE_SPEED = 0.02121
REF_STANDSTILL_FOOTSTEP_RATE = 1.8343
REF_BASE_ACC_Z = 3.115  # m/s^2


def _tracking_term(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    if x >= REF_VELOCITY_TRACKING:
        return 0.5 + 0.5 * v1._ramp(x, REF_VELOCITY_TRACKING, 1.0)
    return 0.5 * v1._ramp(x, REF_VELOCITY_TRACKING - TRACKING_ZERO_BELOW, REF_VELOCITY_TRACKING)


def _rebound(results: dict) -> float | None:
    sd = results.get("smoothness_by_direction") or {}
    vals = [e["base_acc_z_mean"] for e in (sd.get("forward"), sd.get("backward")) if e and "base_acc_z_mean" in e]
    return float(sum(vals) / len(vals)) if vals else None


def score_results(results: dict) -> dict:
    # Reusa la logica de v1 y recalcula los terminos con referencias/formas nuevas.
    base = v1.score_results(results)
    raw = dict(base["raw_quantities"])
    terms = dict(base["terms"])
    lo, hi = v1._lower_is_better, v1._higher_is_better

    if "velocity_tracking" in raw:
        terms["velocity_tracking"] = _tracking_term(raw["velocity_tracking"])
    if "orientation_variance_rad2" in raw:
        terms["orientation_stability"] = lo(raw["orientation_variance_rad2"], REF_ORIENTATION_VARIANCE)
    if "angular_acc_rad_s2" in raw:
        terms["orientation_smoothness"] = lo(raw["angular_acc_rad_s2"], REF_ANGULAR_ACC)
    if "joint_acc" in raw:
        terms["movement_smoothness"] = lo(raw["joint_acc"], REF_JOINT_ACC)
    if "impact_force_n" in raw:
        terms["impact"] = lo(raw["impact_force_n"], REF_IMPACT_FORCE)
    if "foot_clearance_peak_m" in raw:
        terms["foot_clearance"] = hi(raw["foot_clearance_peak_m"], REF_FOOT_CLEARANCE)
    if "knee_clearance_min_m" in raw:
        terms["knee_clearance"] = hi(raw["knee_clearance_min_m"], REF_KNEE_CLEARANCE_MIN)
    if "standstill_joint_vel_rms_rad_s" in raw:
        terms["standstill"] = (
            lo(raw["standstill_joint_vel_rms_rad_s"], REF_STANDSTILL_JOINT_VEL_RMS)
            + lo(raw["standstill_action_rate"], REF_STANDSTILL_ACTION_RATE)
            + lo(raw["standstill_base_speed_mps"], REF_STANDSTILL_BASE_SPEED)
            + lo(raw["standstill_footstep_rate_hz"], REF_STANDSTILL_FOOTSTEP_RATE)
        ) / 4.0

    missing = list(base["missing_metrics"])
    acc_z = _rebound(results)
    if acc_z is not None:
        raw["base_acc_z_m_s2"] = acc_z
        terms["rebound"] = lo(acc_z, REF_BASE_ACC_Z)
    else:
        missing.append("smoothness_by_direction.*.base_acc_z_mean")

    total_weight = sum(WEIGHTS[n] for n in terms)
    contributions = {n: WEIGHTS[n] / total_weight * v for n, v in terms.items()} if total_weight > 0 else {}
    base_score = sum(contributions.values())
    score = base_score * base["locomotion_gate"] - base["fall_penalty"]
    violations = list(base["violations"])
    if acc_z is None:
        violations.append("falta base_acc_z_mean (eval.py viejo)")

    return {
        "score": float(score),
        "base_score": float(base_score),
        "locomotion_gate": base["locomotion_gate"],
        "fall_penalty": base["fall_penalty"],
        "valid": len(violations) == 0,
        "terms": terms,
        "raw_quantities": raw,
        "contributions": contributions,
        "missing_metrics": missing,
        "violations": violations,
        "score_v1": base["score"],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Score v2 (propuesta) de uno o mas results.json")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--json", action="store_true")
    p.add_argument("--compare", action="store_true", help="tabla v1 vs v2 con terminos, ordenada por v2")
    a = p.parse_args()

    out = {}
    for path in a.results:
        name = path.parent.parent.name if path.parent.name == "eval" else path.stem
        out[name] = score_results(json.loads(path.read_text()))

    if a.json:
        print(json.dumps(out, indent=2))
        return 0

    ab = {"velocity_tracking": "trk", "standstill": "quie", "slow_gait": "lent", "foot_clearance": "pata",
          "knee_clearance": "rod", "orientation_stability": "oriE", "orientation_smoothness": "oriS",
          "movement_smoothness": "movS", "impact": "imp", "gait": "gait", "rebound": "reb"}
    rows = sorted(out.items(), key=lambda kv: -kv[1]["score"])
    hdr = f"{'#':>2} {'experimento':34s} {'v2':>6s} {'v1':>6s} {'#v1':>3s} " + " ".join(f"{ab[k]:>5s}" for k in WEIGHTS)
    print(hdr)
    rank_v1 = {n: i + 1 for i, (n, _) in enumerate(sorted(out.items(), key=lambda kv: -kv[1]["score_v1"]))}
    for i, (n, s) in enumerate(rows, 1):
        flag = "" if s["valid"] else " !"
        terms = " ".join(f"{s['terms'].get(k, float('nan')):5.2f}" for k in WEIGHTS) if a.compare else ""
        print(f"{i:>2} {n:34s} {s['score']:6.4f} {s['score_v1']:6.4f} {rank_v1[n]:>3d} {terms}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
