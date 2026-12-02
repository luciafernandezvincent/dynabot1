"""Eval por DIRECCION de comando: adelante vs atras vs lateral, cada uno lento y rapido.

Pedido del usuario (01/12/2026): la politica camina bien para atras y gira bien, pero para adelante
camina raro, y eval.py no lo puede mostrar porque promedia todas las direcciones juntas. Este script
corre la politica igual que eval.py (mismo entorno, mismo delay estratificado, mismo --experiment_config)
y reparte cada paso de cada env en un balde segun el comando, para comparar adelante contra atras.

NO reemplaza a eval.py ni entra al score: eval.py y score.py son el juez de la investigacion y no se
tocan. Esto es diagnostico.

Baldes (comando de velocidad en el marco del cuerpo, |cmd_xy| = rapidez pedida):
    fwd_slow / fwd_fast   vx domina y es > 0, |cmd_xy| en [0.25, 0.6) / [0.6, inf)
    bwd_slow / bwd_fast   vx domina y es < 0, idem
    lateral               vy domina, |cmd_xy| >= 0.25
Se descartan los pasos con |wz| pedido > MAX_YAW_CMD (giros fuertes: ahi las pisadas no vienen de
avanzar) y los primeros SETTLE_STEPS pasos despues de entrar a un balde o de un reset (transitorio).

Uso (mismo protocolo que el eval del research):
    python scripts/rsl_rl/eval_direction.py --task=Dyna1-Flat-v0 --headless \
        --experiment_name=anymal_d_flat/delay_range --load_run='^mi_run$' \
        --num_envs=1000 --num_steps=1000 --seed=42 --experiment_config=<yaml> \
        --action-delay-range=5,8 --action-delay-stratified

OJO --load_run es una regex: anclarla con ^...$ si el nombre es prefijo de otro run.
Para comparar varios resultados: python research/compare_direction.py <json> <json> ...
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip
from delay_args import add_delay_args, maybe_wrap_with_delay  # isort: skip
from experiment_config import apply_experiment_config  # isort: skip

parser = argparse.ArgumentParser(description="Eval de una politica RSL-RL separado por direccion de comando.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
add_delay_args(parser)
parser.add_argument("--num_steps", type=int, default=1000, help="Pasos de simulacion a correr.")
parser.add_argument("--experiment_config", type=str, default=None, help="YAML de overrides (ver eval.py).")
parser.add_argument(
    "--out", type=str, default=None,
    help="Ruta del JSON de salida. Default: research/runs/direction_eval/<nombre del run>.json",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import importlib.metadata as metadata
import json
import math
import os

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import dynabot1.tasks  # noqa: F401

installed_version = metadata.version("rsl-rl-lib")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

#: punta del pie en el frame de hand_link (el origen de hand_link es la rodilla). Mismo valor que eval.py.
FOOT_TIP_OFFSET_IN_HAND_FRAME = (0.1863, -0.0413, 0.0)
BUCKETS = ("fwd_slow", "fwd_fast", "bwd_slow", "bwd_fast", "lateral")
MIN_SPEED = 0.25
FAST_SPEED = 0.6
MAX_YAW_CMD = 0.5
SETTLE_STEPS = 25
#: std del reward track_lin_vel_xy_exp, para que el tracking se lea en la misma escala que el reward
TRACK_STD = 0.5


def classify(cmd: torch.Tensor) -> torch.Tensor:
    """Balde de cada env segun su comando (num_envs, 3) -> (num_envs,) con -1 = fuera de todo balde."""
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    speed = torch.linalg.norm(cmd[:, :2], dim=1)
    fast = speed >= FAST_SPEED
    longitudinal = vx.abs() >= vy.abs()
    out = torch.full_like(vx, -1, dtype=torch.long)
    out[longitudinal & (vx > 0) & ~fast] = 0
    out[longitudinal & (vx > 0) & fast] = 1
    out[longitudinal & (vx < 0) & ~fast] = 2
    out[longitudinal & (vx < 0) & fast] = 3
    out[~longitudinal] = 4
    out[(speed < MIN_SPEED) | (wz.abs() > MAX_YAW_CMD)] = -1
    return out


class Accumulator:
    """Sumas y cuentas por balde. Cada metrica es un promedio sobre las muestras (env, paso) del balde."""

    def __init__(self):
        self.sums = {b: {} for b in BUCKETS}
        self.counts = {b: {} for b in BUCKETS}

    def add(self, name: str, values: torch.Tensor, bucket: torch.Tensor, valid: torch.Tensor):
        """values: (E,) o (E, F). Suma solo los envs validos de cada balde."""
        for i, b in enumerate(BUCKETS):
            m = valid & (bucket == i)
            if not m.any():
                continue
            v = values[m].double()
            self.sums[b][name] = self.sums[b].get(name, 0.0) + v.sum(dim=0).cpu()
            self.counts[b][name] = self.counts[b].get(name, 0) + int(m.sum())

    def add_events(self, name: str, values: torch.Tensor, weights: torch.Tensor, bucket: torch.Tensor, valid: torch.Tensor):
        """Promedio ponderado por evento (p.ej. altura del swing por pisada): values y weights (E, F)."""
        for i, b in enumerate(BUCKETS):
            m = valid & (bucket == i)
            if not m.any():
                continue
            w = weights[m].double()
            self.sums[b][name] = self.sums[b].get(name, 0.0) + (values[m].double() * w).sum(dim=0).cpu()
            self.counts[b][name] = self.counts[b].get(name, 0.0) + w.sum(dim=0).cpu()

    def mean(self, b: str, name: str):
        if name not in self.sums[b]:
            return None
        s, c = self.sums[b][name], self.counts[b][name]
        if isinstance(c, torch.Tensor):
            return (s / c.clamp(min=1)).tolist()
        r = s / max(c, 1)
        return r.tolist() if isinstance(r, torch.Tensor) else float(r)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if args_cli.experiment_config is not None:
        apply_experiment_config(env_cfg, agent_cfg, args_cli.experiment_config)
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    run_name = os.path.basename(os.path.dirname(resume_path))
    env_cfg.log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = maybe_wrap_with_delay(env, env_cfg, args_cli)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = getattr(runner.alg, "policy", None) or getattr(runner.alg, "actor_critic", None)

    uenv = env.unwrapped
    device = uenv.device
    num_envs = uenv.num_envs
    dt = uenv.step_dt
    robot = uenv.scene.articulations["robot"]
    contact = uenv.scene.sensors["contact_forces"]
    terms = uenv.termination_manager

    # ids del sensor y de la articulacion estan en ordenes distintos (ver eval.py): se resuelven por nombre
    foot_sensor_ids, foot_names = contact.find_bodies(".*hand_link")
    foot_body_ids, _ = robot.find_bodies(foot_names, preserve_order=True)
    num_feet = len(foot_names)
    tip_offset = torch.tensor(FOOT_TIP_OFFSET_IN_HAND_FRAME, device=device).repeat(num_envs, num_feet, 1)
    short = [n.replace("_hand_link", "") for n in foot_names]

    def pair(a, b):
        return short.index(a), short.index(b)

    diag_pairs = [pair("front_left", "back_right"), pair("front_right", "back_left")]
    side_pairs = [pair("front_left", "back_left"), pair("front_right", "back_right")]
    fb_pairs = [pair("front_left", "front_right"), pair("back_left", "back_right")]

    acc = Accumulator()
    falls = {b: 0 for b in BUCKETS}
    fall_exposure = {b: 0 for b in BUCKETS}
    settle = torch.zeros(num_envs, dtype=torch.long, device=device)
    prev_bucket = torch.full((num_envs,), -1, dtype=torch.long, device=device)
    swing_peak = torch.zeros(num_envs, num_feet, device=device)
    prev_actions = None
    default_q = robot.data.default_joint_pos

    obs = env.get_observations()
    for _ in range(args_cli.num_steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            else:
                policy_nn.reset(dones)

            dones = dones.bool()
            # caidas: se cargan al balde en que estaba el env en el paso anterior (tras el reset el
            # comando ya es el nuevo). Exposicion = pasos-env en ese balde, para dar una tasa.
            fell = terms.get_term("base_contact") | terms.get_term("shoulder_contact")
            for i, b in enumerate(BUCKETS):
                in_b = prev_bucket == i
                falls[b] += int((fell & in_b).sum())
                fall_exposure[b] += int(in_b.sum())

            cmd = uenv.command_manager.get_command("base_velocity")
            bucket = classify(cmd)
            same = (bucket == prev_bucket) & ~dones & (bucket >= 0)
            settle = torch.where(same, settle + 1, torch.zeros_like(settle))
            prev_bucket = bucket
            valid = settle > SETTLE_STEPS

            # --- seguimiento
            v = robot.data.root_lin_vel_b[:, :2]
            c = cmd[:, :2]
            c_speed = torch.linalg.norm(c, dim=1).clamp(min=1e-6)
            c_dir = c / c_speed.unsqueeze(1)
            along = (v * c_dir).sum(dim=1)
            across = v[:, 0] * c_dir[:, 1] - v[:, 1] * c_dir[:, 0]
            err_sq = ((c - v) ** 2).sum(dim=1)
            acc.add("cmd_speed", c_speed, bucket, valid)
            acc.add("speed_along_cmd", along, bucket, valid)
            acc.add("drift_across_cmd_abs", across.abs(), bucket, valid)
            acc.add("lin_vel_err", err_sq.sqrt(), bucket, valid)
            acc.add("track_exp", torch.exp(-err_sq / TRACK_STD**2), bucket, valid)
            acc.add("yaw_rate_err_abs", (cmd[:, 2] - robot.data.root_ang_vel_b[:, 2]).abs(), bucket, valid)

            # --- postura del torso (projected gravity: pitch > 0 = nariz abajo, roll > 0 = lado derecho abajo)
            g = robot.data.projected_gravity_b
            pitch = torch.atan2(g[:, 0], -g[:, 2]) * 180.0 / math.pi
            roll = torch.atan2(-g[:, 1], -g[:, 2]) * 180.0 / math.pi
            acc.add("pitch_deg", pitch, bucket, valid)
            acc.add("pitch_deg_sq", pitch**2, bucket, valid)
            acc.add("roll_deg", roll, bucket, valid)
            acc.add("roll_deg_sq", roll**2, bucket, valid)
            acc.add("base_height", robot.data.root_pos_w[:, 2], bucket, valid)
            acc.add("base_vz_abs", robot.data.root_lin_vel_b[:, 2].abs(), bucket, valid)
            acc.add("ang_vel_xy_sq", (robot.data.root_ang_vel_b[:, :2] ** 2).sum(dim=1), bucket, valid)

            # --- marcha por pata
            in_contact = contact.data.current_contact_time[:, foot_sensor_ids] > 0.0
            first_contact = contact.compute_first_contact(dt)[:, foot_sensor_ids]
            acc.add("duty", in_contact.float(), bucket, valid)
            acc.add("touchdowns_per_s", first_contact.float() / dt, bucket, valid)
            hand_pos = robot.data.body_pos_w[:, foot_body_ids]
            hand_quat = robot.data.body_quat_w[:, foot_body_ids]
            foot_z = (hand_pos + math_utils.quat_apply(hand_quat, tip_offset))[..., 2]
            knee_z = hand_pos[..., 2]
            acc.add("knee_height", knee_z, bucket, valid)
            # altura maxima de la punta del pie en cada swing, cargada al apoyar
            swing_peak = torch.where(in_contact & ~first_contact, torch.zeros_like(swing_peak),
                                     torch.maximum(swing_peak, foot_z))
            acc.add_events("swing_peak_height", swing_peak, first_contact.float(), bucket, valid)
            swing_peak = torch.where(first_contact, torch.zeros_like(swing_peak), swing_peak)
            forces = torch.linalg.norm(contact.data.net_forces_w[:, foot_sensor_ids], dim=-1)
            acc.add_events("impact_force", forces, first_contact.float(), bucket, valid)
            # sincronia de contacto entre pares: trote = diagonales iguales, paso de ambladura = mismo
            # lado, galope/salto = delanteras juntas y traseras juntas
            for name, pairs in (("sync_diagonal", diag_pairs), ("sync_same_side", side_pairs), ("sync_front_back", fb_pairs)):
                s = sum((in_contact[:, a] == in_contact[:, b]).float() for a, b in pairs) / len(pairs)
                acc.add(name, s, bucket, valid)

            # --- articulaciones / esfuerzo
            acc.add("joint_dev", (robot.data.joint_pos - default_q).abs().mean(dim=1), bucket, valid)
            sat = ((robot.data.computed_torque - robot.data.applied_torque).abs() > 1e-4).float().mean(dim=1)
            acc.add("torque_sat_rate", sat, bucket, valid)
            acc.add("torque_abs", robot.data.applied_torque.abs().mean(dim=1), bucket, valid)
            if prev_actions is not None:
                acc.add("action_rate", (actions - prev_actions).abs().mean(dim=1), bucket, valid)
            prev_actions = actions.clone()

    results = {
        "run": run_name,
        "checkpoint": resume_path,
        "experiment_config": args_cli.experiment_config,
        "num_envs": num_envs,
        "num_steps": args_cli.num_steps,
        "foot_names": short,
        "buckets": {},
    }
    for b in BUCKETS:
        n = acc.counts[b].get("cmd_speed", 0)
        if n == 0:
            results["buckets"][b] = {"samples": 0}
            continue
        m = {k: acc.mean(b, k) for k in acc.sums[b]}
        cmd_speed = m.pop("cmd_speed")
        along = m.pop("speed_along_cmd")
        stride_hz = m.pop("touchdowns_per_s")
        mean_hz = sum(stride_hz) / len(stride_hz)
        entry = {
            "samples": n,
            "seconds": n * dt,
            "cmd_speed": cmd_speed,
            "speed_along_cmd": along,
            "speed_ratio": along / cmd_speed if cmd_speed > 0 else None,
            "stride_hz_mean": mean_hz,
            "step_length_m": along / mean_hz if mean_hz > 0 else None,
            "stride_hz_per_foot": dict(zip(short, stride_hz)),
            "pitch_deg_std": math.sqrt(max(m.pop("pitch_deg_sq") - m["pitch_deg"] ** 2, 0.0)),
            "roll_deg_std": math.sqrt(max(m.pop("roll_deg_sq") - m["roll_deg"] ** 2, 0.0)),
            "falls": falls[b],
            "falls_per_min": falls[b] / max(fall_exposure[b] * dt / 60.0, 1e-9),
        }
        for k in ("duty", "knee_height", "swing_peak_height", "impact_force"):
            per_foot = m.pop(k)
            entry[f"{k}_per_foot"] = dict(zip(short, per_foot))
            entry[f"{k}_mean"] = sum(per_foot) / len(per_foot)
        entry.update(m)
        results["buckets"][b] = entry

    out = args_cli.out or os.path.join(REPO_ROOT, "research", "runs", "direction_eval", f"{run_name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Guardado en: {out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
