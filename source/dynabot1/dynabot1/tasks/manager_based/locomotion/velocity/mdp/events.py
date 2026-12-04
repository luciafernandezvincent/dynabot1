"""Eventos propios (domain randomization) para la tarea de locomocion."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from dynabot1.actuators import SeriesElasticActuator

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_encoder_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    offset_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Sortea el error de calibracion del encoder de cada motor, en rad.

    Modela un cero de encoder mal calibrado: el error es independiente por junta, uniforme en
    ``offset_range``, y queda fijo hasta el proximo sorteo. Con ``mode="reset"`` eso es un error
    distinto por episodio, de modo que la politica aprende a caminar con cualquier calibracion del
    rango. Solo se modifican los entornos de ``env_ids``: el resto conserva su error.

    El error se guarda en ``SeriesElasticActuator.encoder_offset``, que lo aplica al objetivo del
    servo, y ``mdp.motor_pos_rel`` lo suma a la observacion.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    low, high = offset_range
    for actuator in asset.actuators.values():
        if isinstance(actuator, SeriesElasticActuator):
            offsets = actuator.encoder_offset
            ids = env_ids.to(offsets.device)
            offsets[ids] = torch.empty(len(ids), actuator.num_joints, device=offsets.device).uniform_(low, high)
