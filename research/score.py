#!/usr/bin/env python3
"""Score compuesto para los experimentos de autoresearch de Dyna1.

Convierte el ``results.json`` que produce ``scripts/rsl_rl/eval.py`` en un unico numero
comparable entre experimentos. Este archivo lo edita el HUMANO (define que es "mejor");
el agente de autoresearch NO debe modificarlo: cambiar el criterio a mitad de la
investigacion hace que los scores dejen de ser comparables.

Diseno del score
----------------
Las metricas de eval.py viven en escalas muy distintas (velocity_tracking ~0.21,
orientation_stability ~0.04, movement_smoothness ~0.98 saturada). Sumarlas con pesos
directamente hace que unas dominen y otras no discriminen nada.

Por eso cada metrica se mapea con una referencia tomada de la corrida ``baseline``:

    termino = ref / (ref + x)      para cantidades donde menos es mejor (aceleracion, impacto)
    termino = x / (x + ref)        para cantidades donde mas es mejor (seguimiento de velocidad)

Ambas formas valen **0.5 exactamente en la baseline**, tienden a 1.0 en el optimo y a 0.0 en
el peor caso. Lectura directa del score total:

    ~0.5  = igual que la baseline
    >0.5  = mejor que la baseline
    <0.5  = peor que la baseline

Gate de locomocion
------------------
Medido empiricamente (21/08, con una version del codigo anterior a la actual): una politica SIN
ENTRENAR, que deja las cuatro patas apoyadas el 99.5% del tiempo, saco mejor estabilidad, suavidad,
impacto e incluso mejor seguimiento de velocidad que una corrida entrenada CUYO results.json
resulto estar desactualizado (train.py de una version vieja del codigo, antes de que cambiaran los
pesos de reward). La baseline entrenada con el codigo actual (`baseline_ar`, 21/08/2026) camina
bien de entrada: tracking 0.972, zancada 3.07 Hz, duty factor 0.47. El gate se deja igual porque
sigue siendo una red de seguridad correcta ante cualquier config futura que induzca el mismo
minimo local (quedarse quieto), no porque siga siendo necesario para la baseline actual.

Uso:
    python research/score.py logs/rsl_rl/anymal_d_flat/baseline/eval/results.json
    python research/score.py logs/rsl_rl/anymal_d_flat/*/eval/results.json --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# --------------------------------------------------------------------------------------
# Definicion del objetivo (editar aca para cambiar que se considera "mejor")
# --------------------------------------------------------------------------------------

#: Peso de cada termino del score. Suman 1.0.
WEIGHTS = {
    "velocity_tracking": 0.234,  # sigue el comando de velocidad (lo mas importante)
    "standstill": 0.135,  # quieto y sin temblar con comando cero (ver nota abajo)
    "slow_gait": 0.10,  # a baja velocidad da pasos largos y sigue caminando (ver nota abajo)
    "foot_clearance": 0.099,  # levanta las patas de verdad (ver nota abajo)
    "knee_clearance": 0.09,  # no arrastra la rodilla (arm_link), adelante o atras (ver nota abajo)
    "orientation_stability": 0.099,  # roll/pitch constantes: no cabecea ni se balancea
    "orientation_smoothness": 0.072,  # sin rotaciones bruscas del cuerpo
    "movement_smoothness": 0.072,  # aceleraciones articulares bajas (menos desgaste del servo)
    "impact": 0.063,  # pisadas suaves (protege el hardware real)
    "gait": 0.036,  # marcha en rango de frecuencia / duty factor razonable
}

# NOTA sobre slow_gait (agregado 30/10/2026 a pedido del usuario, tanda sea_delay_range): el robot
# da pasos cortitos, poco naturales. Medido por velocidad en exp_503: 2.7-2.9 Hz a cualquier
# velocidad, 131 mm de zancada a 0.35 m/s. `gait` no lo ve porque da nota plena de 1.5 a 3.5 Hz y
# el promedio global de largo de paso lo tapa la velocidad alta. Se mide con |cmd_xy| en 0.25-0.5
# m/s (speed_bin_slow_* de eval.py) y es el promedio de dos rampas: zancada, para que el paso se
# alargue, y v real/cmd, para que no se gane parando de caminar. Son rampas y no la forma ref/(ref+x)
# porque esa satura: duplicar la zancada moveria el score menos que el ruido entre seeds. Los otros
# pesos se escalaron x0.90.

# NOTA sobre standstill (agregado 29/10/2026 a pedido del usuario, tanda sea_delay_range): con
# comando cero el robot real temblaba en vez de quedarse quieto. Ninguna metrica lo veia: el
# seguimiento de velocidad solo mide la velocidad del torso, no el temblor de las patas. Es el
# promedio de cuatro sub-terminos medidos en los envs con comando cero ya en regimen (eval.py,
# standstill_*): RMS de velocidad articular (temblor visible), |delta accion| de la politica
# (temblor mandado al motor), deriva del torso y pisadas por segundo (marcar el paso en el lugar:
# medido 2.7 Hz por pata con la receta exp_414_more_comand0, igual que caminando). Los otros pesos
# se escalaron x0.85.

# NOTA sobre knee_clearance (agregado 26/08 a pedido del usuario): yendo hacia atras el robot
# tiende a plegar la pata y el segmento medio (arm_link) pasa muy cerca del piso, casi "gateando",
# sin necesariamente disparar el sensor de contacto de undesired_contacts. Se puntua con el PEOR
# caso (altura minima) entre comando hacia atras Y hacia adelante -- no solo atras, porque no hay
# motivo para dejar de vigilar el caso adelante -- y no la media, porque lo que importa es si en
# algun momento raspa el piso. Si el eval no incluyo ninguna de las dos direcciones de comando,
# este termino queda ausente de `terms` (no puntua, pero tampoco invalida la corrida): ver
# `knee_height_min_backward_m` / `knee_height_min_forward_m`.

# NOTA sobre foot_clearance (agregado 21/08 a pedido del usuario): duty_factor y
# stride_frequency solo miran el sensor de contacto, asi que un pie que despega 2 mm produce
# exactamente los mismos numeros que uno que despega 5 cm. Medido en baseline_ar: despeje pico
# de 22.9 mm y medio de 1.9 mm con la base a 300 mm, y la pata trasera izquierda con despeje
# medio NEGATIVO (-2.7 mm), o sea arrastrandose. Sin este termino en el score, el loop
# descartaria los experimentos que arreglan el problema.

# --------------------------------------------------------------------------------------
# Referencias: valores de la corrida 'baseline_ar' (logs/rsl_rl/anymal_d_flat/baseline_ar,
# 21/08/2026), entrenada con el protocolo actual del runner (1500 iters x 4096 envs, seed 42)
# y los defaults del codigo TAL COMO ESTA HOY. Cada termino vale 0.5 cuando la metrica iguala
# su referencia. Si algun dia se re-define la baseline, actualizar estos numeros y re-scorear
# todo el historico con:  python research/run_experiment.py --rebuild-table
# --------------------------------------------------------------------------------------
REF_VELOCITY_TRACKING = 0.9718  # velocity_tracking_accuracy_0to1 (mas es mejor)
REF_ORIENTATION_VARIANCE = 0.001118  # varianza de roll/pitch en rad^2 (menos es mejor)
REF_ANGULAR_ACC = 7.5271  # aceleracion angular media de la base, rad/s^2 (menos es mejor)
REF_JOINT_ACC = 0.013605  # aceleracion articular media, rad/paso^2 (menos es mejor)
REF_IMPACT_FORCE = 74.77  # fuerza media de pisada en N (menos es mejor)
REF_FOOT_CLEARANCE = 0.0229  # despeje pico (percentil 95) en m (mas es mejor)
# Calibrado 26/08/2026 re-corriendo eval.py sobre el checkpoint de baseline_ar (sin delay, mismo
# protocolo original: 1000 envs x 1000 pasos, seed 42). Verificado reproducible: velocity_tracking
# y foot_clearance_peak_m dieron identicos al results.json historico. knee_height_min_backward_m
# = 0.0579, knee_height_min_forward_m = 0.0609; se usa el peor caso (menor), igual que el criterio
# de min(...) aplicado mas abajo en _terms_from_results.
REF_KNEE_CLEARANCE_MIN = 0.0579  # m, knee_height_min_m de baseline_ar yendo para atras (mas es mejor)

# Referencias de quietud: valores de `baseline_sea` (tanda sea_delay_range, 29/10/2026, SEA +
# rel_standing_envs 0.1 + delay 5..8). Cada sub-termino vale 0.5 en la baseline.
REF_STANDSTILL_JOINT_VEL_RMS = 0.8917  # rad/s
REF_STANDSTILL_ACTION_RATE = 0.08381  # |a_t - a_(t-1)| medio
REF_STANDSTILL_BASE_SPEED = 0.04048  # m/s
REF_STANDSTILL_FOOTSTEP_RATE = 2.706  # pisadas por pata por segundo

#: Rampa de zancada en el rango lento, m/s 0.25-0.5. Baseline_sea 141 mm. El tope sale de una
#: estimacion por similitud dinamica para 30 cm de altura de cadera a ~0.36 m/s, no de una medicion.
SLOW_STEP_LENGTH_ZERO_M = 0.10
SLOW_STEP_LENGTH_FULL_M = 0.24
#: Rampa de v real/cmd en el rango lento. Baseline_sea 0.928.
SLOW_SPEED_RATIO_ZERO = 0.60
SLOW_SPEED_RATIO_FULL = 0.95

#: Banda objetivo de frecuencia de zancada por pata, en Hz (ni arrastrar las patas ni vibrar).
STRIDE_BAND_HZ = (1.5, 3.5)

#: Banda objetivo de duty factor (fraccion del tiempo con la pata apoyada). ~0.5 = trote.
DUTY_BAND = (0.35, 0.65)

#: Gate de locomocion. El score se multiplica por este factor, que vale 1.0 mientras el robot
#: camine y decae linealmente a 0.0 en el caso degenerado (patas siempre apoyadas / sin pasos).
DUTY_GATE_FULL = 0.70  # duty factor hasta el cual no hay penalizacion
DUTY_GATE_ZERO = 0.90  # duty factor a partir del cual el score se anula
STRIDE_GATE_FULL_HZ = 1.0  # frecuencia de zancada a partir de la cual no hay penalizacion
STRIDE_GATE_ZERO_HZ = 0.2  # frecuencia por debajo de la cual el score se anula

#: Referencia medida (smoke test de 5 iteraciones): seguimiento de velocidad de una politica que
#: se queda quieta. Cualquier politica util tiene que superarlo; sirve para leer si un experimento
#: realmente camina mejor. Muy por debajo de la baseline actual (0.972), asi que en la practica el
#: gate de locomocion no deberia activarse salvo que algo salga mal.
STANDSTILL_VELOCITY_TRACKING = 0.257

#: Penalizacion lineal por caidas: score -= FALL_PENALTY * fall_rate_per_episode.
FALL_PENALTY = 2.0

#: Restricciones duras: si se violan, el experimento se marca invalido. Se registra igual,
#: pero no compite por ser el mejor.
MAX_FALL_RATE = 0.15  # caidas por episodio
MAX_IMPACT_MEAN = 250.0  # N
MAX_DUTY_FACTOR = 0.85  # por encima de esto el robot no esta caminando
MIN_STRIDE_HZ = 0.8  # por debajo de esto casi no da pasos


def _lower_is_better(value: float, ref: float) -> float:
    """ref / (ref + x): vale 0.5 en la referencia, 1.0 en el optimo (x=0), 0.0 cuando x -> inf."""
    if not math.isfinite(value) or value < 0:
        return 0.0
    return float(ref / (ref + value))


def _higher_is_better(value: float, ref: float) -> float:
    """x / (x + ref): vale 0.5 en la referencia, tiende a 1.0 cuando x crece."""
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return float(value / (value + ref))


def _invert_smoothness(smoothness: float) -> float:
    """Recupera la cantidad fisica x a partir de una metrica del tipo 1/(1+x) de eval.py."""
    if smoothness <= 0:
        return math.inf
    return 1.0 / smoothness - 1.0


def _ramp(value: float, zero_at: float, full_at: float) -> float:
    """Rampa lineal en [0, 1]: 0.0 en zero_at, 1.0 en full_at (funciona en ambas direcciones)."""
    if zero_at == full_at:
        return 1.0
    fraction = (value - zero_at) / (full_at - zero_at)
    return float(min(1.0, max(0.0, fraction)))


def _locomotion_gate(raw: dict) -> float:
    """Factor en [0, 1] que anula el score de politicas que en realidad no caminan."""
    gate = 1.0
    if "duty_factor" in raw:
        gate *= _ramp(raw["duty_factor"], DUTY_GATE_ZERO, DUTY_GATE_FULL)
    if "stride_hz" in raw:
        gate *= _ramp(raw["stride_hz"], STRIDE_GATE_ZERO_HZ, STRIDE_GATE_FULL_HZ)
    return gate


def _band_score(value: float, low: float, high: float) -> float:
    """1.0 dentro de la banda [low, high], decayendo suavemente fuera de ella."""
    if low <= value <= high:
        return 1.0
    width = high - low
    distance = low - value if value < low else value - high
    return float(1.0 / (1.0 + distance / width))


def _terms_from_results(results: dict) -> tuple[dict[str, float], dict[str, float], list[str]]:
    """Normaliza las metricas crudas de eval.py a terminos en [0, 1].

    Devuelve (terminos, cantidades fisicas subyacentes, metricas ausentes).
    """
    terms: dict[str, float] = {}
    raw: dict[str, float] = {}
    missing: list[str] = []

    if "velocity_tracking_accuracy_0to1" in results:
        value = float(results["velocity_tracking_accuracy_0to1"])
        raw["velocity_tracking"] = value
        terms["velocity_tracking"] = _higher_is_better(value, REF_VELOCITY_TRACKING)
    else:
        missing.append("velocity_tracking_accuracy_0to1")

    # eval.py: stability = 1/(1 + var*10)  ->  var = (1/stability - 1)/10
    if "orientation_stability_0to1" in results:
        variance = _invert_smoothness(float(results["orientation_stability_0to1"])) / 10.0
        raw["orientation_variance_rad2"] = variance
        terms["orientation_stability"] = _lower_is_better(variance, REF_ORIENTATION_VARIANCE)
    else:
        missing.append("orientation_stability_0to1")

    # eval.py: smoothness = 1/(1 + |aceleracion angular|)
    if "orientation_smoothness_0to1" in results:
        angular_acc = _invert_smoothness(float(results["orientation_smoothness_0to1"]))
        raw["angular_acc_rad_s2"] = angular_acc
        terms["orientation_smoothness"] = _lower_is_better(angular_acc, REF_ANGULAR_ACC)
    else:
        missing.append("orientation_smoothness_0to1")

    # eval.py: smoothness = 1/(1 + |aceleracion articular|)
    if "movement_smoothness" in results:
        joint_acc = _invert_smoothness(float(results["movement_smoothness"]))
        raw["joint_acc"] = joint_acc
        terms["movement_smoothness"] = _lower_is_better(joint_acc, REF_JOINT_ACC)
    else:
        missing.append("movement_smoothness")

    if "impact_force_mean" in results:
        impact = float(results["impact_force_mean"])
        raw["impact_force_n"] = impact
        terms["impact"] = _lower_is_better(impact, REF_IMPACT_FORCE)
    else:
        missing.append("impact_force_mean")

    # Despeje de pie: se usa el pico (percentil 95) y no la media, porque la media puede ser
    # negativa cuando el pie se arrastra y no mapea bien a un termino en [0, 1].
    if "foot_clearance_peak_m" in results:
        clearance = float(results["foot_clearance_peak_m"])
        raw["foot_clearance_peak_m"] = clearance
        raw["foot_clearance_mean_m"] = float(results.get("foot_clearance_mean_m", 0.0))
        terms["foot_clearance"] = _higher_is_better(clearance, REF_FOOT_CLEARANCE)
    else:
        missing.append("foot_clearance_peak_m")

    # Rodilla (arm_link) rozando el piso: se usa el minimo (no la media) de CADA direccion de
    # comando y despues el peor de los dos, porque el problema puede aparecer en cualquiera de
    # las dos (se detecto yendo hacia atras, pero no hay motivo para no vigilar tambien adelante).
    # Si ambos campos estan presentes pero en None, este eval no incluyo esa direccion de comando:
    # no se puntua el termino, pero tampoco se marca "missing" (no es que falte la metrica).
    if "knee_height_min_backward_m" in results and "knee_height_min_forward_m" in results:
        knee_min_backward = results["knee_height_min_backward_m"]
        knee_min_forward = results["knee_height_min_forward_m"]
        candidates = [float(v) for v in (knee_min_backward, knee_min_forward) if v is not None]
        if candidates:
            knee_min = min(candidates)
            raw["knee_clearance_min_m"] = knee_min
            if knee_min_backward is not None:
                raw["knee_clearance_min_backward_m"] = float(knee_min_backward)
            if knee_min_forward is not None:
                raw["knee_clearance_min_forward_m"] = float(knee_min_forward)
            terms["knee_clearance"] = _higher_is_better(knee_min, REF_KNEE_CLEARANCE_MIN)
    else:
        missing.append("knee_height_min_backward_m/knee_height_min_forward_m")

    # Quietud con comando cero: promedio de temblor articular, temblor de la accion y deriva.
    standstill_keys = (
        "standstill_joint_vel_rms_rad_s", "standstill_action_rate_mean", "standstill_base_speed_mps",
        "standstill_footstep_rate_hz",
    )
    if all(results.get(key) is not None for key in standstill_keys):
        joint_vel_rms, action_rate, base_speed, footstep_rate = (float(results[key]) for key in standstill_keys)
        raw["standstill_joint_vel_rms_rad_s"] = joint_vel_rms
        raw["standstill_action_rate"] = action_rate
        raw["standstill_base_speed_mps"] = base_speed
        raw["standstill_footstep_rate_hz"] = footstep_rate
        terms["standstill"] = (
            _lower_is_better(joint_vel_rms, REF_STANDSTILL_JOINT_VEL_RMS)
            + _lower_is_better(action_rate, REF_STANDSTILL_ACTION_RATE)
            + _lower_is_better(base_speed, REF_STANDSTILL_BASE_SPEED)
            + _lower_is_better(footstep_rate, REF_STANDSTILL_FOOTSTEP_RATE)
        ) / 4.0
    else:
        missing.append("standstill_*")

    # Marcha lenta: largo de zancada y si sigue caminando con comando bajo (ver nota de slow_gait).
    if "speed_bin_slow_step_length_m" in results and "speed_bin_slow_speed_ratio" in results:
        slow_step = float(results["speed_bin_slow_step_length_m"])
        slow_ratio = float(results["speed_bin_slow_speed_ratio"])
        raw["slow_step_length_m"] = slow_step
        raw["slow_speed_ratio"] = slow_ratio
        terms["slow_gait"] = (
            _ramp(slow_step, SLOW_STEP_LENGTH_ZERO_M, SLOW_STEP_LENGTH_FULL_M)
            + _ramp(slow_ratio, SLOW_SPEED_RATIO_ZERO, SLOW_SPEED_RATIO_FULL)
        ) / 2.0
    else:
        missing.append("speed_bin_slow_*")

    # Marcha: frecuencia de zancada y duty factor dentro de bandas razonables.
    # Ojo: los results.json anteriores a la version actual de eval.py traen 'movement_frequency_hz',
    # que NO es equivalente (baseline dice 4.8 y baseline_mass_random 0.05 para marchas parecidas).
    # No se usa como alias: esos runs quedan marcados como no comparables, que es lo honesto.
    stride = results.get("stride_frequency_hz_mean")
    duty = results.get("duty_factor_mean")
    gait_parts = []
    if stride is not None:
        raw["stride_hz"] = float(stride)
        gait_parts.append(_band_score(float(stride), *STRIDE_BAND_HZ))
    else:
        missing.append("stride_frequency_hz_mean")
    if duty is not None:
        raw["duty_factor"] = float(duty)
        gait_parts.append(_band_score(float(duty), *DUTY_BAND))
    if gait_parts:
        terms["gait"] = float(sum(gait_parts) / len(gait_parts))

    return terms, raw, missing


def score_results(results: dict) -> dict:
    """Calcula el score compuesto y su desglose a partir de un dict de results.json."""
    terms, raw, missing = _terms_from_results(results)

    # Los pesos se renormalizan sobre los terminos disponibles para que el numero siga siendo
    # legible, pero un run al que le falten metricas se marca invalido: no es comparable.
    total_weight = sum(WEIGHTS[name] for name in terms)
    contributions = (
        {name: WEIGHTS[name] / total_weight * value for name, value in terms.items()} if total_weight > 0 else {}
    )
    base_score = sum(contributions.values())

    # el gate multiplica ANTES de la penalizacion por caidas: una politica que no camina
    # no puede compensar con estabilidad ni con pisadas suaves
    gate = _locomotion_gate(raw)
    fall_rate = float(results.get("fall_rate_per_episode", 0.0))
    fall_penalty = FALL_PENALTY * fall_rate
    score = base_score * gate - fall_penalty

    violations = []
    if missing:
        violations.append(f"faltan metricas en results.json: {', '.join(missing)}")
    if fall_rate > MAX_FALL_RATE:
        violations.append(f"fall_rate_per_episode={fall_rate:.3f} > {MAX_FALL_RATE}")
    impact_mean = float(results.get("impact_force_mean", 0.0))
    if impact_mean > MAX_IMPACT_MEAN:
        violations.append(f"impact_force_mean={impact_mean:.1f} N > {MAX_IMPACT_MEAN} N")
    if "duty_factor" in raw and raw["duty_factor"] > MAX_DUTY_FACTOR:
        violations.append(f"duty_factor={raw['duty_factor']:.3f} > {MAX_DUTY_FACTOR}: no esta caminando")
    if "stride_hz" in raw and raw["stride_hz"] < MIN_STRIDE_HZ:
        violations.append(f"stride_frequency={raw['stride_hz']:.2f} Hz < {MIN_STRIDE_HZ} Hz: casi no da pasos")

    return {
        "score": float(score),
        "base_score": float(base_score),
        "locomotion_gate": float(gate),
        "fall_penalty": float(fall_penalty),
        "valid": len(violations) == 0,
        "terms": terms,
        "raw_quantities": raw,
        "contributions": contributions,
        "missing_metrics": missing,
        "violations": violations,
    }


def format_breakdown(name: str, results: dict, scored: dict) -> str:
    """Arma el desglose legible del score de un experimento."""
    lines = [name, f"  score = {scored['score']:.4f}" + ("" if scored["valid"] else "   [INVALIDO]")]
    for term in WEIGHTS:
        if term in scored["terms"]:
            lines.append(
                f"    {term:<24} norm={scored['terms'][term]:.3f}  aporte={scored['contributions'][term]:+.4f}"
            )
    gate = scored["locomotion_gate"]
    if gate < 1.0:
        lines.append(
            f"    {'gate de locomocion':<24} x{gate:.3f}  (duty={scored['raw_quantities'].get('duty_factor', float('nan')):.3f},"
            f" zancada={scored['raw_quantities'].get('stride_hz', float('nan')):.2f} Hz)"
        )
    lines.append(
        f"    {'fall_rate (penalizacion)':<24} raw={results.get('fall_rate_per_episode', 0.0):.4f}"
        f"  aporte={-scored['fall_penalty']:+.4f}"
    )
    for violation in scored["violations"]:
        lines.append(f"    [violacion] {violation}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calcula el score compuesto de uno o mas results.json")
    parser.add_argument("results", nargs="+", type=Path, help="Rutas a results.json generados por eval.py")
    parser.add_argument("--json", action="store_true", help="Salida en JSON en vez de texto")
    args = parser.parse_args()

    output = {}
    for path in args.results:
        if not path.exists():
            print(f"[ERROR] No existe: {path}", file=sys.stderr)
            continue
        with open(path) as f:
            results = json.load(f)
        # logs/rsl_rl/<experiment>/<run>/eval/results.json -> <run>
        name = path.parent.parent.name
        scored = score_results(results)
        output[name] = scored
        if not args.json:
            print(format_breakdown(name, results, scored))
            print()

    if args.json:
        print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
