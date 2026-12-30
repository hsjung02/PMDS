"""ToolPMDS synthetic example: continuous spindle slowdown and cumulative-angle regulation.

NOTE: Both the arm trajectory and the continuous spindle angular velocity signal
are synthetically generated to illustrate ToolPMDS without a robot.

Demonstrates two regimes of a continuous tool (dt = 10 ms, control_dt = 1 ms,
k = 5, k_s = 5 s^-1, projection_eps = 1e-8):
1. Active turning (mvf_q^2 >= projection_eps): the spindle runs at half of its
   commanded angular velocity. Tool phase rate drops to alpha_q(t) / 2, and
   bidirectional coupling slows arm progression until the spindle finishes.
2. Zero demonstrated velocity (mvf_q^2 < projection_eps): an injected cumulative
   angle disturbance is regulated back toward q_d(s_q) while s_q advances at alpha_q.

Usage:
    python examples/spindle_slowdown.py
    python examples/spindle_slowdown.py --save assets/spindle_slowdown.png --no-show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pmds import ToolPMDS
from pmds.geometry import MatrixExp6

DT = 0.01
CONTROL_DT = 0.001
REACH, WAIT, CARRY = 1.0, 1.0, 1.0
TURN = 0.6
K = 5.0
K_S = 5.0
PROJECTION_EPS = 1e-8


def min_jerk(count: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, count)
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def make_synthetic_spindle_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic SE(3) poses (N, 4, 4), spindle velocity (N,) [rad/s], and times (N,)."""
    first = np.array([0.3, 0.1, 0.0, 0.0, 0.0, 0.4])
    second = np.array([0.0, 0.2, 0.1, 0.2, 0.0, 0.0])
    reach = [MatrixExp6(u * first) for u in min_jerk(round(REACH / DT) + 1)]
    wait = [reach[-1]] * round(WAIT / DT)
    carry = [reach[-1] @ MatrixExp6(u * second) for u in min_jerk(round(CARRY / DT) + 1)[1:]]
    poses = np.stack(reach + wait + carry)

    times = np.arange(len(poses), dtype=float) * DT
    turning = REACH + np.linspace(0.0, TURN, round(TURN / DT) + 1)
    angle = 2.0 * np.interp(times, turning, min_jerk(len(turning)))
    spindle = np.append(np.diff(angle) / DT, 0.0)
    return poses, spindle, times


def simulate_spindle_slowdown() -> dict[str, np.ndarray | float]:
    """Run half-speed spindle execution during active turning, plus zero-signal regulation check."""
    poses, spindle, times = make_synthetic_spindle_demo()
    field = ToolPMDS(poses, spindle, dt=DT, k=K, k_s=K_S, projection_eps=PROJECTION_EPS)
    field.reset(poses[0])

    # Single-step exact rate check at mid-turn: actual = cmd / 2 => s_q_dot = alpha_q / 2
    field.reset(poses[round((REACH + TURN / 2.0) / DT)])
    T_mid = field.reference
    _, cmd_mid = field.gvf(T_mid)
    _, alpha_q_mid = field.rates
    sq_before = field.tool_phase
    field.update_phase(T_mid, np.zeros(6), CONTROL_DT, signal=0.5 * float(cmd_mid))
    measured_sq_dot = (field.tool_phase - sq_before) / CONTROL_DT
    expected_sq_dot = 0.5 * alpha_q_mid

    # Full run with half-speed spindle whenever demonstrated velocity is active
    field.reset(poses[0])
    total_time = float(times[-1]) + 1.0
    steps = round(total_time / CONTROL_DT)
    T = poses[0].copy()

    t_hist = np.empty(steps, dtype=float)
    s_hist = np.empty(steps, dtype=float)
    sq_hist = np.empty(steps, dtype=float)
    cmd_hist = np.empty(steps, dtype=float)
    act_hist = np.empty(steps, dtype=float)
    q_hist = np.empty(steps, dtype=float)
    qd_hist = np.empty(steps, dtype=float)

    for step in range(steps):
        t = step * CONTROL_DT
        V_cmd, sigma_cmd = field.gvf(T)
        # Spindle runs at half speed when actively turning; add a brief drift perturbation at t in [0.2, 0.3] s.
        if 0.2 <= t < 0.3:
            sigma_actual = 1.5  # external angular velocity disturbance while demonstrated velocity is 0
        elif field.tool_signal is not None and field.tool_signal**2 >= PROJECTION_EPS:
            sigma_actual = 0.5 * float(sigma_cmd)
        else:
            sigma_actual = float(sigma_cmd)

        t_hist[step] = t
        s_hist[step] = field.phase
        sq_hist[step] = field.tool_phase
        cmd_hist[step] = float(sigma_cmd)
        act_hist[step] = sigma_actual
        q_hist[step] = float(field.tool_variable)
        qd_hist[step] = float(field.tool_reference)

        field.update_phase(T, V_cmd, CONTROL_DT, signal=sigma_actual)
        T = T @ MatrixExp6(V_cmd * CONTROL_DT)

    return {
        "time": t_hist,
        "phase": s_hist,
        "tool_phase": sq_hist,
        "command": cmd_hist,
        "actual": act_hist,
        "q": q_hist,
        "qd": qd_hist,
        "measured_sq_dot": measured_sq_dot,
        "expected_sq_dot": expected_sq_dot,
    }


def plot_spindle_slowdown(
    result: dict[str, np.ndarray | float],
    *,
    save: Path | None = None,
    show: bool = True,
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result["time"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.4, 6.2), constrained_layout=True)

    # Panel 1: spindle velocity command vs actual
    axes[0].axvspan(0.2, 0.3, color="#10B981", alpha=0.16, label="Angle drift disturbance (zero-velocity dwell)")
    axes[0].plot(t, result["command"], color="#2563EB", linewidth=2.0, label="Commanded $\\sigma_{\\mathrm{cmd}}$")
    axes[0].plot(t, result["actual"], color="#DC2626", linestyle="--", linewidth=1.8, label="Actual $\\sigma_{\\mathrm{actual}}$")
    axes[0].set_ylabel("Spindle vel.\n(rad/s)")
    axes[0].set_title("ToolPMDS Continuous Spindle Slowdown & Cumulative-Angle Regulation")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel 2: cumulative angle q vs reference q_d(s_q)
    axes[1].axvspan(0.2, 0.3, color="#10B981", alpha=0.16)
    axes[1].plot(t, result["qd"], color="#2563EB", linewidth=2.0, label="Reference angle $q_d(s_q)$")
    axes[1].plot(t, result["q"], color="#DC2626", linestyle="--", linewidth=1.8, label="Actual angle $q(t)$")
    axes[1].set_ylabel("Angle (rad)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 3: arm and tool phases
    axes[2].axvspan(0.2, 0.3, color="#10B981", alpha=0.16)
    axes[2].plot(t, result["phase"], color="#2563EB", linewidth=2.0, label="Arm phase $s(t)$")
    axes[2].plot(t, result["tool_phase"], color="#DC2626", linestyle="--", linewidth=1.8, label="Tool phase $s_q(t)$")
    axes[2].set_xlabel("Elapsed time $t$ (s)")
    axes[2].set_ylabel("Phase (s)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200)
        print(f"Saved figure to {save}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="ToolPMDS continuous spindle slowdown example.")
    parser.add_argument("--save", type=Path, default=None, help="Save figure to path.")
    parser.add_argument("--no-show", action="store_true", help="Run without displaying a GUI window.")
    args = parser.parse_args()

    res = simulate_spindle_slowdown()
    print(
        f"Half-speed spindle check: measured s_q_dot = {res['measured_sq_dot']:.6f}, "
        f"expected alpha_q / 2 = {res['expected_sq_dot']:.6f}"
    )
    print(
        f"Angle drift recovery (at t = 0.9 s): |q - q_d| = "
        f"{abs(res['q'][900] - res['qd'][900]):.6f} rad (peak at 0.3 s: {abs(res['q'][300] - res['qd'][300]):.4f} rad)"
    )
    print(
        f"Final state (t = {res['time'][-1]:.1f} s): s = {res['phase'][-1]:.3f} s, "
        f"s_q = {res['tool_phase'][-1]:.3f} s, q = {res['q'][-1]:.4f} rad (target 2.0000 rad)"
    )
    plot_spindle_slowdown(res, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
