"""Demonstrate external holds, reversals, and demonstrated pauses in PMDS.

Compares two situations where the end effector is stationary:
1. External hold & reversal on THREETURN (moving segment, <mvf, mvf>_W >= eps):
   - Holding the arm freezes phase s(t).
   - Pushing the arm backward along the tangent decreases s(t).
   - Releasing resumes smoothly from the current phase.
2. Demonstrated pause on STOPGO (stationary dwell, <mvf, mvf>_W < eps):
   - Even while the arm stays still, phase s(t) continues advancing at unit rate
     so the robot preserves the recorded dwell duration and then resumes motion.

Usage:
    python examples/intervention.py
    python examples/intervention.py --save assets/intervention.png --no-show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pmds import DEFAULT_SE3_WEIGHT, PMDS
from pmds.geometry import MatrixExp6

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demonstrations"


def _load(name: str) -> tuple[np.ndarray, float]:
    data = np.load(DEMO_DIR / f"{name}.npz")
    return data["points"], float(data["dt"])


def run_threeturn_intervention() -> dict[str, np.ndarray]:
    """Hold THREETURN still (4.0-6.0 s), reverse it (9.0-11.0 s), then release."""
    points, dt = _load("threeturn")
    model = PMDS(points, dt=dt, k=1.0, weight=DEFAULT_SE3_WEIGHT)
    model.reset(points[0])

    total_time = float(model.duration) + 6.5
    steps = int(round(total_time / dt))
    T = points[0].copy()

    times = np.empty(steps, dtype=float)
    phases = np.empty(steps, dtype=float)
    speeds = np.empty(steps, dtype=float)

    for i in range(steps):
        t = i * dt
        V_cmd = model.gvf(T)
        if 4.0 <= t < 6.0:
            V_actual = np.zeros(6)
        elif 9.0 <= t < 11.0:
            V_actual = -0.6 * model.mvf(T)
        else:
            V_actual = V_cmd

        times[i] = t
        phases[i] = model.phase
        speeds[i] = float(np.linalg.norm(V_actual[:3]))

        model.update_phase(T, V_actual, dt)
        T = T @ MatrixExp6(V_actual * dt)

    return {"times": times, "phases": phases, "speeds": speeds, "duration": model.duration}


def run_stopgo_dwell() -> dict[str, np.ndarray]:
    """Replay STOPGO without intervention to observe phase advancing through the dwell."""
    points, dt = _load("stopgo")
    model = PMDS(points, dt=dt, k=1.0, weight=DEFAULT_SE3_WEIGHT)
    model.reset(points[0])

    steps = len(points)
    T = points[0].copy()

    times = np.empty(steps, dtype=float)
    phases = np.empty(steps, dtype=float)
    lin_speeds = np.empty(steps, dtype=float)
    mvf_sq = np.empty(steps, dtype=float)

    for i in range(steps):
        mvf = model.mvf(T)
        V_cmd = model.gvf(T)
        times[i] = i * dt
        phases[i] = model.phase
        lin_speeds[i] = float(np.linalg.norm(V_cmd[:3]))
        mvf_sq[i] = float(mvf.T @ model.weight @ mvf)

        if i < steps - 1:
            model.update_phase(T, V_cmd, dt)
            T = T @ MatrixExp6(V_cmd * dt)

    return {
        "times": times,
        "phases": phases,
        "lin_speeds": lin_speeds,
        "mvf_sq": mvf_sq,
        "eps": model.projection_eps,
        "duration": model.duration,
    }


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    """Return (start, end_inclusive) of the longest contiguous True run in mask."""
    padded = np.concatenate(([False], mask, [False]))
    changes = np.diff(padded.astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if starts.size == 0:
        return None
    best = int(np.argmax(ends - starts))
    return int(starts[best]), int(ends[best] - 1)


def plot_intervention(
    tt: dict[str, np.ndarray],
    sg: dict[str, np.ndarray],
    *,
    save: Path | None = None,
    show: bool = True,
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)

    # Left: THREETURN external hold & reverse
    ax = axes[0]
    ax.axvspan(4.0, 6.0, color="#F59E0B", alpha=0.18, label="External hold ($V = 0$)")
    ax.axvspan(9.0, 11.0, color="#EF4444", alpha=0.16, label="Reverse push ($V = -0.6\\,\\mathrm{mvf}$)")
    ax.plot(tt["times"], tt["phases"], color="#2563EB", linewidth=2.0, label="Phase $s(t)$")
    ax.set_xlabel("Elapsed time $t$ (s)")
    ax.set_ylabel("Phase $s(t)$ (s)")
    ax.set_title("THREETURN: Hold Freezes & Push Reverses Phase")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: STOPGO demonstrated dwell
    ax2 = axes[1]
    dwell_mask = (sg["mvf_sq"] < sg["eps"]) & (sg["times"] > 1.0) & (sg["times"] < sg["duration"] - 1.0)
    run = _longest_true_run(dwell_mask)
    if run is not None:
        i0, i1 = run
        ax2.axvspan(
            sg["times"][i0],
            sg["times"][i1],
            color="#10B981",
            alpha=0.18,
            label="Demonstrated pause ($\\|\\mathrm{mvf}\\|_W^2 < \\varepsilon$)",
        )
    ax2.plot(sg["times"], sg["phases"], color="#2563EB", linewidth=2.0, label="Phase $s(t)$")
    ax2.set_xlabel("Elapsed time $t$ (s)")
    ax2.set_ylabel("Phase $s(t)$ (s)", color="#2563EB")
    ax2.tick_params(axis="y", labelcolor="#2563EB")
    ax2.set_title("STOPGO: Phase Continues Through Demonstrated Pause")
    ax2.grid(True, alpha=0.25)

    ax2_v = ax2.twinx()
    ax2_v.plot(sg["times"], sg["lin_speeds"], color="#374151", linewidth=1.2, alpha=0.8, label="Linear speed (m/s)")
    ax2_v.set_ylabel("Linear speed (m/s)", color="#374151")
    ax2_v.tick_params(axis="y", labelcolor="#374151")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_v.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.0, loc="upper left")

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200)
        print(f"Saved figure to {save}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="External hold/reversal vs demonstrated pause.")
    parser.add_argument("--save", type=Path, default=None, help="Save figure to path.")
    parser.add_argument("--no-show", action="store_true", help="Run without displaying a GUI window.")
    args = parser.parse_args()

    tt = run_threeturn_intervention()
    sg = run_stopgo_dwell()

    # Summarize key checks
    hold_mask = (tt["times"] >= 4.0) & (tt["times"] < 6.0)
    rev_mask = (tt["times"] >= 9.0) & (tt["times"] < 11.0)
    print(
        f"THREETURN hold (4.0-6.0 s): s stayed at {tt['phases'][hold_mask][0]:.3f} -> "
        f"{tt['phases'][hold_mask][-1]:.3f} s (delta = {tt['phases'][hold_mask][-1] - tt['phases'][hold_mask][0]:.5f} s)"
    )
    print(
        f"THREETURN reverse (9.0-11.0 s): s moved {tt['phases'][rev_mask][0]:.3f} -> "
        f"{tt['phases'][rev_mask][-1]:.3f} s (delta = {tt['phases'][rev_mask][-1] - tt['phases'][rev_mask][0]:.3f} s)"
    )
    print(f"THREETURN final phase: {tt['phases'][-1]:.3f} / {tt['duration']:.3f} s")

    dwell_mask = (sg["mvf_sq"] < sg["eps"]) & (sg["times"] > 1.0) & (sg["times"] < sg["duration"] - 1.0)
    run = _longest_true_run(dwell_mask)
    if run is not None:
        i0, i1 = run
        t0, t1 = sg["times"][i0], sg["times"][i1]
        s0, s1 = sg["phases"][i0], sg["phases"][i1]
        print(
            f"STOPGO interior dwell ({t0:.2f}-{t1:.2f} s): s advanced {s0:.2f} -> {s1:.2f} s "
            f"(max linear speed = {sg['lin_speeds'][i0:i1 + 1].max():.4f} m/s)"
        )

    plot_intervention(tt, sg, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
