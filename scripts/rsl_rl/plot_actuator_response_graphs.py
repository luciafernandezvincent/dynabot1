import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = "actuator_response_results"
OUTPUT_DIR = os.path.join(BASE, "compare_sim_real")
XLIM = (-0.05, 1)
FONT_SIZE = 18  # labels, ticks, titulos y leyenda
LABEL_PAD = 12      # separacion entre el nombre del eje y los numeros
TICK_PAD = 8        # separacion entre los numeros y el eje

# (sim_joint_name, real_joint_key, real_csv_key)
JOINT_MAP = [
    ("base_to_front_right_shoulder", "FRshoulder", "FRshoulder"),
    ("front_right_shoulder_to_arm",  "FRarm",      "FRarm"),
    ("front_right_arm_to_hand", "FRfoot",     "FRfoot"),
]


def center_ylim_on_zero(ax):
    ymin, ymax = ax.get_ylim()
    bound = max(abs(ymin), abs(ymax))
    ax.set_ylim(-bound, bound)


def set_ylim_to_curves(ax, series, xlim, margin=0.0):
    """Set ylim to the actual min/max the curves take within the visible x-range."""
    xmin, xmax = xlim
    values = []
    for x, y in series:
        mask = (x >= xmin) & (x <= xmax)
        if np.any(mask):
            values.append(y[mask])
    ymin, ymax = np.concatenate(values).min(), np.concatenate(values).max()
    ax.set_ylim(ymin - margin, ymax + margin)


def find_step_index(values: np.ndarray, threshold_frac: float = 0.1) -> int:
    """Return the first index where the signal changes abruptly (step onset)."""
    diffs = np.abs(np.diff(values))
    total_range = np.ptp(values)
    threshold = threshold_frac * total_range if total_range > 1e-6 else 0.05
    candidates = np.where(diffs > threshold)[0]
    return int(candidates[0]) if len(candidates) > 0 else 0


def sim_step_time(df: pd.DataFrame, time: np.ndarray, targets: np.ndarray) -> float:
    """Momento del escalon segun la accion: ultima fila antes de que cambie (igual que en load_real).

    No se usa joint_pos_target porque con delay cambia mas tarde y se borraria el delay.
    Si la accion es constante en todo el csv, el csv ya arranca en el momento del escalon.
    """
    action_col = f"action_{int(df['joint_id'].iloc[0])}"
    if action_col not in df:
        return time[find_step_index(targets)]
    actions = df[action_col].to_numpy(dtype=float)
    changes = np.where(np.abs(np.diff(actions)) > 1e-9)[0]
    return time[changes[0]] if len(changes) > 0 else time[0]


def load_sim(sim_joint: str, sim_joint_graph, t0: float | None = None):
    df = pd.read_csv(f"actuator_response_results/sim_dyna/{sim_joint}/actuator_response_{sim_joint}.csv")
    #df = pd.read_csv(f"actuator_response_results/initial_sim/actuator_response_{sim_joint}.csv")
    df = df[df["joint"] == sim_joint_graph].reset_index(drop=True)

    time = df["time"].to_numpy(dtype=float)
    targets = df["joint_pos_target"].to_numpy(dtype=float)

    if t0 is None:
        t0 = sim_step_time(df, time, targets)
    step_idx = int(np.argmin(np.abs(time - t0)))
    pos0 = df["joint_pos"].iloc[step_idx]
    target0 = targets[step_idx]

    return {
        "time":   time - t0,
        "pos":    np.rad2deg(df["joint_pos"].to_numpy(dtype=float) - pos0),
        "target": np.rad2deg(targets - target0),
    }, t0


def load_real(real_key: str, csv_key: str, t0: float | None = None):
    df = pd.read_csv(f"actuator_response_results/real_dyna/log_step_curve_{csv_key}.csv")

    req_df  = df[["timestamp_request",  f"{real_key}_request"]].dropna()
    meas_df = df[["timestamp_measured", f"{real_key}_measured"]].dropna()

    t_req   = req_df["timestamp_request"].to_numpy(dtype=float)
    req_deg = req_df[f"{real_key}_request"].to_numpy(dtype=float)

    t_meas   = meas_df["timestamp_measured"].to_numpy(dtype=float)
    meas_deg = meas_df[f"{real_key}_measured"].to_numpy(dtype=float)

    if t0 is None:
        step_idx = find_step_index(req_deg)
        t0 = t_req[step_idx]
    req_step_idx = int(np.argmin(np.abs(t_req - t0)))
    req0_deg = req_deg[req_step_idx]
    meas_step_idx = int(np.argmin(np.abs(t_meas - t0)))
    meas0_deg = meas_deg[meas_step_idx]

    return {
        "time_req":  t_req  - t0,
        "time_meas": t_meas - t0,
        "req": req_deg  - req0_deg,
        "meas": meas_deg - meas0_deg,
    }, t0


def plot_moved_joint(ax, sim_joint: str, real_key: str, csv_key: str, legend: bool = True,
                     title: bool = True, font_size: float | None = None):
    """Draw the sim vs real response of the joint that was actually stepped."""
    sim,  t0_sim  = load_sim(sim_joint, sim_joint)
    real, t0_real = load_real(real_key, csv_key)
    ax.plot(sim["time"], sim["target"], color="tab:blue",   linestyle="--", label="Sim — objetivo")
    ax.plot(sim["time"], sim["pos"],    color="tab:blue",                   label="Sim — posición")
    ax.plot(real["time_req"],  real["req"],  color="tab:orange", linestyle="--", label="Real — comando")
    ax.plot(real["time_meas"], real["meas"], color="tab:orange",                 label="Real — medido")

    ax.set_xlabel("Tiempo relativo al escalón [s]", fontsize=font_size, labelpad=LABEL_PAD)
    ax.set_ylabel("Cambio de posición [°]", fontsize=font_size, labelpad=LABEL_PAD)
    if title:
        ax.set_title(f"Respuesta del actuador — {sim_joint}", fontsize=font_size)
    if font_size is not None:
        ax.tick_params(labelsize=font_size, pad=TICK_PAD)
    ax.autoscale(tight=True)
    ax.set_xlim(*XLIM)
    set_ylim_to_curves(ax, [
        (sim["time"],      sim["target"]),
        (sim["time"],      sim["pos"]),
        (real["time_req"],  real["req"]),
        (real["time_meas"], real["meas"]),
    ], XLIM, margin=5.0)
    if legend:
        ax.legend(fontsize=font_size)
    ax.grid(True)

    return t0_sim, t0_real


def plot_joint_position(sim_joint: str, real_key: str, csv_key: str, other_joints=True):

    plot_size = 1
    if other_joints:
        plot_size = 3

    fig, axs = plt.subplots(plot_size, 1, figsize=(13, 10), squeeze=False)
    axs = axs[:, 0]
    # Moved joint
    t0_sim, t0_real = plot_moved_joint(axs[0], sim_joint, real_key, csv_key,
                                       title=False, font_size=FONT_SIZE)

    # Other joints
    if other_joints:
        filtered_joint_map = [joint for joint in JOINT_MAP if sim_joint not in joint]
        i = 1
        for other_sim_joint, other_real_key, _ in filtered_joint_map:
            sim,  _ = load_sim(sim_joint, other_sim_joint, t0=t0_sim)
            real, _ = load_real(other_real_key, csv_key, t0=t0_real)
            axs[i].plot(sim["time"], sim["target"], color="tab:blue",   linestyle="--", label="Sim — objetivo")
            axs[i].plot(sim["time"], sim["pos"],    color="tab:blue",                   label="Sim — posición")
            axs[i].plot(real["time_req"],  real["req"],  color="tab:orange", linestyle="--", label="Real — comando")
            axs[i].plot(real["time_meas"], real["meas"], color="tab:orange",                 label="Real — medido")

            # la leyenda va solo en el primer panel; los ejes se nombran una vez para toda la figura
            axs[i].tick_params(labelsize=FONT_SIZE, pad=TICK_PAD)
            axs[i].autoscale(tight=True)
            axs[i].set_xlim(*XLIM)
            center_ylim_on_zero(axs[i])
            axs[i].grid(True)
            i += 1

    # Un solo nombre de eje para toda la figura
    for ax in axs:
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.supxlabel("Tiempo relativo al escalón [s]", fontsize=FONT_SIZE)
    fig.supylabel("Cambio de posición [°]", fontsize=FONT_SIZE)

    # Save graph
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{sim_joint}_compare.png")
    fig.savefig(out_path, dpi=300)
    #plt.show()
    plt.close(fig)
    print(f"[SAVED] {out_path}")

def plot_all_moved_joints():
    """One figure with the three stepped joints side by side."""
    fig, axs = plt.subplots(1, len(JOINT_MAP), figsize=(6 * len(JOINT_MAP), 4.5), squeeze=False)
    axs = axs[0, :]

    for i, (sim_joint, real_key, csv_key) in enumerate(JOINT_MAP):
        plot_moved_joint(axs[i], sim_joint, real_key, csv_key, legend=(i == 0),
                         title=False, font_size=FONT_SIZE)
        if i > 0:
            axs[i].set_ylabel("")

    # Save graph
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "all_joints_compare.png")
    fig.savefig(out_path, dpi=300)
    #plt.show()
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def main():
    other_joints = True
    for sim_joint, real_key, csv_key in JOINT_MAP:
        plot_joint_position(sim_joint, real_key, csv_key, other_joints=other_joints)

    plot_all_moved_joints()

    # plot_joint_position("base_to_front_right_shoulder", "FRshoulder", "FRshoulder")
    # plot_joint_position("front_right_shoulder_to_arm",  "FRarm",      "FRarm")
    # plot_joint_position("front_right_arm_to_hand", "FRfoot",     "FRfoot")


if __name__ == "__main__":
    main()
