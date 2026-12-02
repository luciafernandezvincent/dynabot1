from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def foot_impact_penalty(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Penaliza pisar fuerte: la fuerza de contacto del pie EN EL INSTANTE del apoyo (touchdown).

    Pedido del usuario (08/09/2026): "que no haga movimientos con mucha fuerza en la pisada". Hasta
    ahora ningun reward miraba la fuerza de contacto -- `undesired_contacts` solo cuenta contactos
    del arm_link, y `dof_torques_l2` mide el torque de los actuadores, que no es lo mismo que el
    golpe contra el piso.

    Se mide igual que el juez: `eval.py` calcula `impact_force_mean` como la norma de
    `net_forces_w` sobre los pies en los pasos donde `compute_first_contact` es verdadero. Esta
    penalizacion usa exactamente esa cantidad, asi que optimizarla mueve la metrica que se puntua.

    Forma: solo se cobra el EXCESO por encima de `threshold` (`clamp(F - threshold, min=0)`), asi
    que apoyar suave no cuesta nada y el gradiente aparece unicamente cuando la pisada es dura. Es
    lineal y no cuadratica a proposito: con fuerzas de ~100 N un termino cuadratico daria valores
    de 1e4 que aplastarian al resto de los rewards.

    Devuelve la suma sobre las cuatro patas, en newtons. Se usa con peso NEGATIVO y chico
    (del orden de -0.005 a -0.02): con un exceso tipico de ~50 N por pisada, -0.01 aporta -0.5 en
    el paso del apoyo, comparable a los terminos de tarea.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    forces = torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    excess = torch.clamp(forces - threshold, min=0.0)
    return torch.sum(excess * first_contact.float(), dim=1)


def stand_still_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    joint_vel_scale: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penaliza moverse cuando el comando de velocidad es chico o cero: el robot tiene que quedarse quieto.

    Pedido del usuario (11/09/2026): "si la velocidad pedida es bastante chica o cercana a cero sea
    cercana a cero tambien o directamente cero". Ningun termino cubria el caso: los de tracking
    premian seguir el comando pero no castigan marcar el paso en el lugar, y `feet_air_time` y
    `gait` solo se apagan con comando exactamente cero.

    Mide dos formas de moverse, las dos en cuadratico (L2) como `lin_vel_z_l2` y `joint_vel_l2`:
      - desplazarse: velocidad del torso en el plano (vx, vy) y de giro (wz);
      - marcar el paso: velocidad de las articulaciones, escalada por `joint_vel_scale` para que
        quede en el mismo orden que la del torso (marchando, sum(qd^2) es del orden de 100-1000).

    Compuerta suave sobre la norma del comando [vx, vy, wz]: vale 1 con comando cero y baja
    linealmente hasta 0 en `threshold`. Por encima de `threshold` el termino no existe, asi que no
    interfiere con la marcha normal.

    Se usa con peso NEGATIVO.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    gate = torch.clamp(1.0 - cmd_norm / threshold, min=0.0, max=1.0)
    base_motion = torch.sum(torch.square(asset.data.root_lin_vel_b[:, :2]), dim=1) + torch.square(
        asset.data.root_ang_vel_b[:, 2]
    )
    joint_motion = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    return gate * (base_motion + joint_vel_scale * joint_motion)


# Punta del pie en el frame de hand_link (malla de colision de dyna1_gazebo3.usd, igual en las 4 patas).
# El origen de hand_link es la RODILLA (pivote arm_to_hand), no el pie. Mismo valor que eval.py.
FOOT_TIP_OFFSET_IN_HAND_FRAME = (0.1863, -0.0413, 0.0)


def foot_tip_pos_w(asset, body_ids) -> torch.Tensor:
    """Posicion en mundo de la punta del pie de cada hand_link, (num_envs, num_feet, 3)."""
    pos = asset.data.body_pos_w[:, body_ids]
    quat = asset.data.body_quat_w[:, body_ids]
    offset = torch.tensor(FOOT_TIP_OFFSET_IN_HAND_FRAME, device=pos.device).expand_as(pos)
    return pos + math_utils.quat_apply(quat, offset)


def foot_landing_velocity_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, height_window: float
) -> torch.Tensor:
    """Penaliza que la punta del pie llegue RAPIDO al piso (velocidad vertical de bajada al cuadrado).

    Pedido del usuario (03/11/2026): bajar el impacto de las pisadas. ``foot_impact_penalty`` mira la
    fuerza en un solo instante (el primer contacto), asi que la senal es rala y se esquiva pisando
    menos veces (exp_627/628: cadencia 1.36-1.49 Hz, impacto apenas -3 N). Este termino ataca la
    causa: el golpe es proporcional a la velocidad con que el pie llega al suelo. Da senal en todos
    los pasos de control del final de la bajada, y no depende de cuantas pisadas haya.

    Forma: sum_pies gate * clamp(-v_z, min=0)^2, con gate = clamp(1 - h / height_window, 0, 1) donde
    h es la altura de la punta del pie sobre el piso (terreno plano, z=0). Solo cuenta la bajada
    (v_z < 0) y crece linealmente al acercarse al piso, asi que levantar alto (foot_clearance 70 mm)
    no cuesta nada: lo que cuesta es caer rapido en los ultimos centimetros.

    La velocidad es la de la PUNTA del pie (origen del link + w x r), no la del origen de hand_link,
    que es la rodilla (ver fix 21/09/2026 en ``foot_tip_pos_w``).

    Escala: con v_z de llegada ~0.5-1 m/s el termino vale ~0.1-0.5 por pie en los 1-2 pasos finales
    de la bajada. Peso negativo del orden de -1 a -5.
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.body_quat_w[:, asset_cfg.body_ids]
    offset = torch.tensor(FOOT_TIP_OFFSET_IN_HAND_FRAME, device=quat.device).expand(*quat.shape[:-1], 3)
    r = math_utils.quat_apply(quat, offset)
    tip_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2] + r[..., 2]
    lin_vel = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids]
    tip_vel_z = lin_vel[..., 2] + torch.cross(ang_vel, r, dim=-1)[..., 2]
    gate = torch.clamp(1.0 - tip_z / height_window, min=0.0, max=1.0)
    descent = torch.clamp(-tip_vel_z, min=0.0)
    return torch.sum(gate * torch.square(descent), dim=1)


def forward_command_gate(env: ManagerBasedRLEnv, command_name: str, gate_start: float, gate_full: float) -> torch.Tensor:
    """Compuerta lineal sobre el comando vx: 0 con vx <= gate_start, 1 con vx >= gate_full.

    Base de los terminos *_forward (pedido del usuario, 01/12/2026): hacia ATRAS la marcha ya esta
    bien, hacia adelante rebota y golpea con las patas delanteras (research/runs/direction_eval,
    baseline_sea a ~0.9 m/s: |vz| 0.111 vs 0.075 m/s, pisada delantera 135-143 vs 82-106 N). Los
    terminos globales equivalentes (exp_606 lin_vel_z_l2, exp_641 foot_landing_vel) tambien castigan
    las direcciones que ya estaban bien y costaban tracking. Esta compuerta los limita a ir adelante.
    """
    vx = env.command_manager.get_command(command_name)[:, 0]
    return torch.clamp((vx - gate_start) / (gate_full - gate_start), min=0.0, max=1.0)


def track_lin_vel_xy_exp_directional(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    backward_scale: float,
    blend: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``track_lin_vel_xy_exp`` que paga menos cuando el comando es hacia ATRAS.

    Pedido del usuario (01/12/2026): hacia atras la marcha ya esta bien y hacia adelante no, asi que
    seguir el comando hacia atras tiene que valer menos, para que el entrenamiento ponga el esfuerzo
    en ir adelante. NO es lo mismo que recortar el rango de comando (exp_414_more_comand0_less_back):
    aca el robot sigue practicando atras en todo el rango, solo que esa practica paga menos.

    Misma formula que el termino de Isaac Lab: exp(-|cmd_xy - v_xy|^2 / std^2), multiplicada por un
    factor que vale 1 con vx >= 0 y baja linealmente hasta `backward_scale` en vx = -blend (asi no hay
    salto en vx = 0). Lateral puro y comando cero pagan completo. Reemplaza a track_lin_vel_xy_exp
    (ponerle peso 0 a ese), con el mismo peso.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    error = torch.sum(torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    backwardness = torch.clamp(-cmd[:, 0] / blend, min=0.0, max=1.0)
    scale = 1.0 - (1.0 - backward_scale) * backwardness
    return scale * torch.exp(-error / std**2)


def lin_vel_z_l2_forward(
    env: ManagerBasedRLEnv,
    command_name: str,
    gate_start: float = 0.1,
    gate_full: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``lin_vel_z_l2`` (rebote del torso, vz^2 en el marco del cuerpo) solo con comando hacia adelante.

    Se suma al ``lin_vel_z_l2`` global, no lo reemplaza. Peso negativo, del orden del global (-2).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    gate = forward_command_gate(env, command_name, gate_start, gate_full)
    return gate * torch.square(asset.data.root_lin_vel_b[:, 2])


def foot_landing_velocity_penalty_forward(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    height_window: float,
    gate_start: float = 0.1,
    gate_full: float = 0.3,
) -> torch.Tensor:
    """``foot_landing_velocity_penalty`` solo con comando hacia adelante.

    Con asset_cfg apuntando a las patas delanteras ataca el golpe medido yendo adelante. Peso
    negativo del orden de -1 a -5, igual que el termino global.
    """
    gate = forward_command_gate(env, command_name, gate_start, gate_full)
    return gate * foot_landing_velocity_penalty(env, asset_cfg, height_window)


def foot_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground.

    A duration-based air-time reward (ver ``feet_air_time``) no le da al agente ninguna senal
    sobre cuanto se levanta el pie: alcanza con satisfacer un tiempo minimo sin contacto, sin
    importar la altura. Este termino, adaptado de la config de Spot en Isaac Lab, penaliza el
    error respecto de una altura objetivo, pesado por la velocidad lateral del pie (para que solo
    aplique durante el swing, no en apoyo).
    """
    # fix 21/09/2026: antes se usaba el origen de hand_link, que es la rodilla. Ahora es la punta del pie.
    asset = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(foot_tip_pos_w(asset, asset_cfg.body_ids)[..., 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def knee_clearance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_height: float, std: float, tanh_mult: float
) -> torch.Tensor:
    """Recompensa que el segmento medio de la pata (``arm_link``, la "rodilla") se mantenga por
    encima de una altura minima sobre el piso, mientras se esta moviendo horizontalmente.

    Medido con eval.py (26/08): yendo hacia atras el arm_link puede pasar a pocos cm del piso
    (casi "gateando") sin llegar a disparar el sensor de contacto de ``undesired_contacts``.

    Historial (26/08): v1 (exp_036/037) penalty x^2 sin acotar, empeoraba al subir el peso. v2
    (esta, exp_038/039/040) exp(-error/std) pesado por velocidad del segmento, mismo patron que
    ``foot_clearance_reward`` -- con std bien calibrado (0.005) mejora knee_height_min_backward_m
    y es el mejor resultado medido hasta ahora (exp_040, combinado con otros factores). Se probo
    una v3 filtrando por direccion del comando en vez de por velocidad del segmento (hipotesis:
    concentrar la señal solo en el caso "para atras"), pero salio PEOR que v2 aislada (exp_041:
    0.4820 vs exp_039: 0.5284) -- se descarto y se volvio a v2.
    """
    # fix 21/09/2026: la rodilla real es el origen de hand_link (pivote arm_to_hand). El origen de
    # arm_link, que se usaba antes, es la cadera: siempre a la altura del torso, asi que este termino
    # nunca tuvo senal. La config ahora apunta a .*hand_link.
    asset = env.scene[asset_cfg.name]
    knee_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    violation_sq = torch.square(torch.clamp(min_height - knee_z, min=0.0))
    knee_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = violation_sq * knee_velocity_tanh
    return torch.exp(-torch.sum(reward, dim=1) / std)


def foot_lateral_offset(asset, foot_ids, hip_ids) -> torch.Tensor:
    """Cuanto esta cada pie hacia AFUERA de su cadera, en metros, en el marco yaw del torso.

    Referencia = origen de ``*_shoulder_link`` (pivote de base_to_*_shoulder, fijo al torso en
    y = +-0.0985 m segun el USD). Positivo = pie por fuera de la linea de la cadera, negativo = por
    dentro (patas que se juntan hacia el centro). Se usa el marco yaw (no el del torso completo) para
    que un rolido del cuerpo no cuente como pie metido. (num_envs, num_feet).
    """
    foot = foot_tip_pos_w(asset, foot_ids)
    hip = asset.data.body_pos_w[:, hip_ids]
    yaw_q = math_utils.yaw_quat(asset.data.root_quat_w).unsqueeze(1).expand(-1, foot.shape[1], -1)
    foot_y = math_utils.quat_apply_inverse(yaw_q, foot - asset.data.root_pos_w.unsqueeze(1))[..., 1]
    hip_y = math_utils.quat_apply_inverse(yaw_q, hip - asset.data.root_pos_w.unsqueeze(1))[..., 1]
    return (foot_y - hip_y) * torch.sign(hip_y)


def stance_width_penalty(
    env: ManagerBasedRLEnv, foot_cfg: SceneEntityCfg, hip_cfg: SceneEntityCfg, min_offset: float
) -> torch.Tensor:
    """Penaliza los pies que se meten hacia el centro (apoyo angosto / patas que se juntan).

    Pedido del usuario (03/11/2026, tanda sea_natural): en los videos el robot junta las patas.
    Ningun termino lo cubria: ``joint_deviation_shoulder`` ancla el angulo de base_to_*_shoulder,
    pero el pie puede igual meterse hacia adentro con el resto de la cadena o con rolido.

    Unilateral y lineal: cobra ``sum(max(0, min_offset - offset))`` en metros, con ``offset`` de
    :func:`foot_lateral_offset`. Abrir las patas no se castiga; meterlas mas alla de ``min_offset``
    si. Lineal (no cuadratico) para que 1-3 cm de error den una senal legible con pesos de orden 10.
    Calibrar ``min_offset`` con ``stance_lateral_offset_*`` de eval.py (valor de la pose normal
    menos 1-2 cm de tolerancia). foot_cfg y hip_cfg deben listar las patas en el mismo orden.
    """
    asset = env.scene[foot_cfg.name]
    offset = foot_lateral_offset(asset, foot_cfg.body_ids, hip_cfg.body_ids)
    return torch.sum(torch.clamp(min_offset - offset, min=0.0), dim=1)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the reward
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground.

    Adaptado de la config de Spot en Isaac Lab. Sirve para corregir marchas asimetricas: medido en
    exp_001, la delantera izquierda despegaba 71 mm y la trasera derecha 19 mm (casi 4x). Ninguna
    otra metrica ni reward penalizaba esa diferencia.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


def stance_time_reward(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, target_contact_time: float, std: float
) -> torch.Tensor:
    """Recompensa que el tiempo de apoyo (contacto) de cada pata se acerque a un valor objetivo.

    Pedido del usuario (27/08): un termino que mida el tiempo en el piso de la pata para que el
    movimiento sea mas uniforme entre patas (todas tienden al mismo tiempo de apoyo, en vez de solo
    penalizar la varianza como ``air_time_variance_penalty``, que en exp_042/058 no funciono) y
    mas lento (target_contact_time mayor que el duty factor actual alarga la zancada). Mismo
    patron que ``foot_clearance_reward``: ``exp(-error/std)`` acotado en (0, 1].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    error = torch.square(contact_time - target_contact_time)
    return torch.exp(-torch.sum(error, dim=1) / std)


def swing_time_target_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    slow_speed: float,
    slow_swing_time: float,
    fast_speed: float,
    fast_swing_time: float,
    std: float,
    min_command: float,
) -> torch.Tensor:
    """Recompensa que la duracion del swing siga un objetivo que depende de la velocidad pedida.

    Pedido del usuario (30/10/2026): pasos muy cortitos, poco naturales. Medido en exp_503: el swing
    queda en 170-185 ms de 0.35 a 0.93 m/s, asi que a baja velocidad solo se acorta el paso. El
    objetivo interpola entre (slow_speed, slow_swing_time) y (fast_speed, fast_swing_time), recortado
    a esos extremos. Se evalua sobre el ultimo swing de cada pata en todos los pasos, y no solo al
    pisar, para que pisar mas seguido no sume mas reward. Promedio por pata, acotado en (0, 1].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    command_speed = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    fraction = torch.clamp((command_speed - slow_speed) / (fast_speed - slow_speed), min=0.0, max=1.0)
    target = slow_swing_time + fraction * (fast_swing_time - slow_swing_time)
    error = torch.square(last_air_time - target.unsqueeze(1))
    reward = torch.mean(torch.exp(-error / std**2), dim=1)
    return reward * (command_speed > min_command)


class GaitReward(ManagerTermBase):
    """Premia una marcha con pares de patas sincronizados (trote) para cuadrupedos.

    Copiado de la config de Spot en Isaac Lab. Penaliza la diferencia de timing de contacto entre
    los pares indicados en ``synced_feet_pair_names``: fuerza a que las diagonales pisen juntas y
    a que un par este en el aire mientras el otro apoya. Es lo que le da forma de marcha en vez de
    cuatro patas moviendose cada una por su cuenta.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.std: float = cfg.params["std"]
        self.max_err: float = cfg.params["max_err"]
        self.velocity_threshold: float = cfg.params["velocity_threshold"]
        self.contact_sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        self.asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        synced_feet_pair_names = cfg.params["synced_feet_pair_names"]
        if (
            len(synced_feet_pair_names) != 2
            or len(synced_feet_pair_names[0]) != 2
            or len(synced_feet_pair_names[1]) != 2
        ):
            raise ValueError("This reward only supports gaits with two pairs of synchronized feet, like trotting.")
        synced_feet_pair_0 = self.contact_sensor.find_bodies(synced_feet_pair_names[0])[0]
        synced_feet_pair_1 = self.contact_sensor.find_bodies(synced_feet_pair_names[1])[0]
        self.synced_feet_pairs = [synced_feet_pair_0, synced_feet_pair_1]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        max_err: float,
        velocity_threshold: float,
        synced_feet_pair_names,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        # para patas sincronizadas, los tiempos de aire/contacto deben coincidir
        sync_reward_0 = self._sync_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[0][1])
        sync_reward_1 = self._sync_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[1][1])
        sync_reward = sync_reward_0 * sync_reward_1
        # para patas asincronicas, el contacto de una debe coincidir con el aire de la otra
        async_reward_0 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][0])
        async_reward_1 = self._async_reward_func(self.synced_feet_pairs[0][1], self.synced_feet_pairs[1][1])
        async_reward_2 = self._async_reward_func(self.synced_feet_pairs[0][0], self.synced_feet_pairs[1][1])
        async_reward_3 = self._async_reward_func(self.synced_feet_pairs[1][0], self.synced_feet_pairs[0][1])
        async_reward = async_reward_0 * async_reward_1 * async_reward_2 * async_reward_3
        # solo aplica si el comando de velocidad supera el umbral
        cmd = torch.norm(env.command_manager.get_command("base_velocity")[:, :2], dim=1)
        body_vel = torch.linalg.norm(self.asset.data.root_lin_vel_b[:, :2], dim=1)
        return torch.where(
            torch.logical_or(cmd > 0.0, body_vel > self.velocity_threshold), sync_reward * async_reward, 0.0
        )

    def _sync_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        se_air = torch.clip(torch.square(air_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        se_contact = torch.clip(torch.square(contact_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_air + se_contact) / self.std)

    def _async_reward_func(self, foot_0: int, foot_1: int) -> torch.Tensor:
        air_time = self.contact_sensor.data.current_air_time
        contact_time = self.contact_sensor.data.current_contact_time
        se_act_0 = torch.clip(torch.square(air_time[:, foot_0] - contact_time[:, foot_1]), max=self.max_err**2)
        se_act_1 = torch.clip(torch.square(contact_time[:, foot_0] - air_time[:, foot_1]), max=self.max_err**2)
        return torch.exp(-(se_act_0 + se_act_1) / self.std)
