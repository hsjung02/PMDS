"""ToolPMDS synthetic example: discrete gripper response delay.

NOTE: Both the arm trajectory and the binary gripper signal in this example are
synthetically generated to illustrate bidirectional phase coupling without a robot.

Demonstration schedule (dt = 10 ms, duration = 3.0 s):
  - [0.0, 1.0] s: arm reaches toward target pose
  - [1.0, 2.0] s: arm pauses while gripper closes at s_q = 1.8 s
  - [2.0, 3.0] s: arm carries while gripper opens at s_q = 2.6 s

Disturbance scenario:
  - The controller commands close (1) around t = 1.8 s, but the gripper keeps
    reporting open (0) until t = 2.3 s.
  - Tool phase s_q freezes near 1.8 s; coupling reduces arm nominal rate alpha(t)
    so the arm waits (s - s_q approaches 1 / k_s = 0.2 s) instead of moving on
    before the grasp is confirmed.
  - At t = 2.3 s, once the gripper reports closed (1), both phases resume.

Usage:
    python examples/gripper_delay.py
    python examples/gripper_delay.py --save assets/gripper_delay.png --no-show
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
CLOSE_PHASE, OPEN_PHASE = 1.8, 2.6
K = 5.0
K_S = 5.0
PROJECTION_EPS = 1e-8


def min_jerk(count: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, count)
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def make_synthetic_demo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic SE(3) poses (N, 4, 4), discrete gripper signal (N,), and times (N,)."""
    first = np.array([0.3, 0.1, 0.0, 0.0, 0.0, 0.4])
    second = np.array([0.0, 0.2, 0.1, 0.2, 0.0, 0.0])
    reach = [MatrixExp6(u * first) for u in min_jerk(round(REACH / DT) + 1)]
    wait = [reach[-1]] * round(WAIT / DT)
    carry = [reach[-1] @ MatrixExp6(u * second) for u in min_jerk(round(CARRY / DT) + 1)[1:]]
    poses = np.stack(reach + wait + carry)

    times = np.arange(len(poses), dtype=float) * DT
    grip = ((times > CLOSE_PHASE - DT / 2.0) & (times < OPEN_PHASE - DT / 2.0)).astype(float)
    return poses, grip, times


def simulate_gripper_delay(delay_until: float = 2.3) -> dict[str, np.ndarray]:
    """Simulate ToolPMDS when the gripper reports open (0) until ``delay_until`` seconds."""
    poses, grip, times = make_synthetic_demo()
    model = ToolPMDS(
        poses,
        grip,
        discrete=True,
        dt=DT,
        k=K,
        k_s=K_S,
        projection_eps=PROJECTION_EPS,
    )
    model.reset(poses[0])

    total_time = float(times[-1]) + 1.0
    steps = round(total_time / CONTROL_DT)
    T = poses[0].copy()

    t_hist = np.empty(steps, dtype=float)
    s_hist = np.empty(steps, dtype=float)
    sq_hist = np.empty(steps, dtype=float)
    cmd_hist = np.empty(steps, dtype=float)
    act_hist = np.empty(steps, dtype=float)
    alpha_hist = np.empty(steps, dtype=float)

    for step in range(steps):
        t = step * CONTROL_DT
        V_cmd, tool_cmd = model.gvf(T)
        # Actual reported gripper state stays 0 (open) until t = delay_until.
        tool_actual = 0.0 if t < delay_until else float(tool_cmd)
        alpha, _ = model.rates

        t_hist[step] = t
        s_hist[step] = model.phase
        sq_hist[step] = model.tool_phase
        cmd_hist[step] = float(tool_cmd)
        act_hist[step] = tool_actual
        alpha_hist[step] = alpha

        model.update_phase(T, V_cmd, CONTROL_DT, signal=tool_actual)
        T = T @ MatrixExp6(V_cmd * CONTROL_DT)

    return {
        "time": t_hist,
        "phase": s_hist,
        "tool_phase": sq_hist,
        "command": cmd_hist,
        "reported": act_hist,
        "alpha": alpha_hist,
        "delay_until": delay_until,
    }


def plot_gripper_delay(
    result: dict[str, np.ndarray],
    *,
    save: Path | None = None,
    show: bool = True,
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result["time"]
    s = result["phase"]
    sq = result["tool_phase"]
    cmd = result["command"]
    rep = result["reported"]
    delay_until = float(result["delay_until"])

    idx_resume = int(round(delay_until / CONTROL_DT))
    s_resume = float(s[idx_resume])
    sq_resume = float(sq[idx_resume])

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8.4, 5.2),
        gridspec_kw={"height_ratios": [1.0, 1.45]},
        constrained_layout=True,
    )

    # Shaded delay interval
    for ax in (ax_top, ax_bot):
        ax.axvspan(CLOSE_PHASE, delay_until, color="#F59E0B", alpha=0.16, zorder=0)
        ax.axvline(delay_until, color="#D97706", linestyle=":", linewidth=1.2, zorder=1)
        ax.grid(True, alpha=0.25)

    # Top panel: commanded vs reported discrete gripper state
    ax_top.step(t, cmd, where="post", color="#2563EB", linewidth=2.1, label="Commanded state $\\sigma_{\\mathrm{cmd}}$")
    ax_top.step(
        t,
        rep,
        where="post",
        color="#DC2626",
        linestyle="--",
        linewidth=2.0,
        label="Reported state $\\sigma_{\\mathrm{actual}}$",
    )
    ax_top.set_ylim(-0.15, 1.25)
    ax_top.set_yticks([0.0, 1.0])
    ax_top.set_yticklabels(["Open (0)", "Closed (1)"])
    ax_top.set_ylabel("Gripper state")
    ax_top.set_title("ToolPMDS Bidirectional Phase Coupling Under Gripper Response Delay")
    ax_top.legend(frameon=False, fontsize=9, loc="upper left")
    ax_top.text(
        0.5 * (CLOSE_PHASE + delay_until),
        0.52,
        "Delayed\nresponse",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#92400E",
        fontweight="bold",
    )

    # Bottom panel: arm phase s(t) and tool phase s_q(t)
    ax_bot.plot(t, s, color="#2563EB", linewidth=2.2, label="Arm phase $s(t)$")
    ax_bot.plot(t, sq, color="#DC2626", linestyle="--", linewidth=2.0, label="Tool phase $s_q(t)$")
    ax_bot.scatter([delay_until], [s_resume], color="#2563EB", s=36, zorder=5)
    ax_bot.scatter([delay_until], [sq_resume], color="#DC2626", s=36, zorder=5)
    ax_bot.annotate(
        f"$t = {delay_until:.1f}$ s\n$s = {s_resume:.3f}$ s, $s_q = {sq_resume:.3f}$ s",
        xy=(delay_until, 0.5 * (s_resume + sq_resume)),
        xytext=(delay_until + 0.30, 1.15),
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#4B5563", "linewidth": 1.1},
    )
    ax_bot.set_xlim(0.0, float(t[-1]))
    ax_bot.set_ylim(-0.05, 3.15)
    ax_bot.set_xlabel("Elapsed time $t$ (s)")
    ax_bot.set_ylabel("Phase (s)")
    ax_bot.legend(frameon=False, fontsize=9, loc="upper left")

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=220)
        print(f"Saved figure to {save}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="ToolPMDS discrete gripper response delay example.")
    parser.add_argument("--save", type=Path, default=None, help="Save figure to path.")
    parser.add_argument("--no-show", action="store_true", help="Run without displaying a GUI window.")
    args = parser.parse_args()

    res = simulate_gripper_delay(delay_until=2.3)
    idx = int(round(2.3 / CONTROL_DT))
    print(f"At t = 2.300 s (gripper confirms closed):")
    print(f"  arm phase  s   = {res['phase'][idx]:.6f} s")
    print(f"  tool phase s_q = {res['tool_phase'][idx]:.6f} s")
    print(f"  phase lead     = {res['phase'][idx] - res['tool_phase'][idx]:.6f} s (bound 1/k_s = {1.0 / K_S:.3f} s)")
    print(f"  final arm s    = {res['phase'][-1]:.3f} s, final tool s_q = {res['tool_phase'][-1]:.3f} s")

    plot_gripper_delay(res, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
