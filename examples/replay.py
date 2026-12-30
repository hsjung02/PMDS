"""Replay recorded Franka Panda SE(3) demonstrations with PMDS.

Usage:
    python examples/replay.py --demo threeturn
    python examples/replay.py --demo all --no-show
    python examples/replay.py --demo threeturn --save assets/threeturn_replay.png --no-show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pmds import DEFAULT_SE3_WEIGHT, PMDS
from pmds.geometry import MatrixExp6

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demonstrations"
DEMO_NAMES = ("spiral", "threeturn", "stopgo", "return")


def load_demo(name: str) -> tuple[np.ndarray, float]:
    path = DEMO_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Demonstration file not found: {path}")
    data = np.load(path)
    return data["points"], float(data["dt"])


def replay_demo(
    points: np.ndarray,
    dt: float,
    *,
    k: float = 1.0,
    weight=DEFAULT_SE3_WEIGHT,
) -> dict[str, np.ndarray | float]:
    """Run an ideal-execution numerical replay of a demonstration."""
    model = PMDS(points, dt=dt, k=k, weight=weight)
    model.reset(points[0])

    n = len(points)
    T = points[0].copy()
    times = np.arange(n, dtype=float) * dt
    poses = np.empty((n, 4, 4), dtype=float)
    commands = np.empty((n, 6), dtype=float)
    phases = np.empty(n, dtype=float)

    for i in range(n):
        V_cmd = model.gvf(T)
        poses[i] = T
        commands[i] = V_cmd
        phases[i] = model.phase
        if i < n - 1:
            # Ideal execution: realized body twist equals commanded twist.
            model.update_phase(T, V_cmd, dt)
            T = T @ MatrixExp6(V_cmd * dt)

    pos_err_mm = np.linalg.norm(poses[:, :3, 3] - points[:, :3, 3], axis=1) * 1000.0
    return {
        "times": times,
        "poses": poses,
        "commands": commands,
        "phases": phases,
        "pos_err_mm": pos_err_mm,
        "duration": float(model.duration),
        "final_phase": float(model.phase),
        "end_err_mm": float(pos_err_mm[-1]),
    }


def plot_replay(
    name: str,
    points: np.ndarray,
    result: dict[str, np.ndarray | float],
    *,
    save: Path | None = None,
    show: bool = True,
) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    poses = result["poses"]
    times = result["times"]
    phases = result["phases"]
    pos_err_mm = result["pos_err_mm"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), constrained_layout=True)

    # Left: x-y projection colored by phase + replayed dashed path
    ax = axes[0]
    xy = points[:, :2, 3]
    segments = np.stack([xy[:-1], xy[1:]], axis=1)
    lc = LineCollection(
        segments,
        cmap="viridis",
        norm=plt.Normalize(0.0, float(result["duration"])),
        linewidth=2.6,
        alpha=0.9,
    )
    lc.set_array(times[:-1])
    ax.add_collection(lc)
    ax.plot(
        poses[:, 0, 3],
        poses[:, 1, 3],
        "--",
        color="#111827",
        linewidth=1.1,
        label="PMDS replay",
    )
    ax.scatter(
        [points[0, 0, 3]],
        [points[0, 1, 3]],
        color="#2563EB",
        s=45,
        zorder=5,
        label="Start",
    )
    ax.scatter(
        [points[-1, 0, 3]],
        [points[-1, 1, 3]],
        color="#DC2626",
        marker="X",
        s=55,
        zorder=5,
        label="Goal",
    )
    cbar = fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Demonstrated phase $s$ (s)", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{name.upper()} — x–y Projection")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="best")

    # Right: phase evolution and position error
    ax2 = axes[1]
    ax2.plot(times, times, ":", color="#6B7280", linewidth=1.2, label="Elapsed time $t$")
    ax2.plot(times, phases, color="#2563EB", linewidth=2.0, label="PMDS phase $s(t)$")
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Phase $s(t)$ (s)", color="#2563EB")
    ax2.tick_params(axis="y", labelcolor="#2563EB")
    ax2.set_title(
        f"Phase & Tracking Error (endpoint: {result['end_err_mm']:.5f} mm)"
    )
    ax2.grid(True, alpha=0.25)

    ax2_err = ax2.twinx()
    ax2_err.plot(
        times,
        pos_err_mm,
        color="#DC2626",
        linewidth=1.3,
        alpha=0.85,
        label="Position error (mm)",
    )
    ax2_err.set_ylabel("Position error (mm)", color="#DC2626")
    ax2_err.tick_params(axis="y", labelcolor="#DC2626")
    err_max = max(float(np.max(pos_err_mm)) * 1.25, 1e-4)
    ax2_err.set_ylim(0.0, err_max)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_err.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper left")

    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=200)
        print(f"Saved figure to {save}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Panda demonstrations with PMDS.")
    parser.add_argument(
        "--demo",
        choices=(*DEMO_NAMES, "all"),
        default="threeturn",
        help="Demonstration to replay (default: threeturn).",
    )
    parser.add_argument("--k", type=float, default=1.0, help="Contracting gain k (default: 1.0).")
    parser.add_argument("--save", type=Path, default=None, help="Save figure to path.")
    parser.add_argument("--no-show", action="store_true", help="Run without displaying a GUI window.")
    args = parser.parse_args()

    targets = DEMO_NAMES if args.demo == "all" else (args.demo,)
    print(f"{'Demo':<10} {'Samples':>8} {'Duration (s)':>13} {'Final s (s)':>12} {'End err (mm)':>14}")
    print("-" * 62)

    for name in targets:
        points, dt = load_demo(name)
        res = replay_demo(points, dt, k=args.k, weight=DEFAULT_SE3_WEIGHT)
        print(
            f"{name.upper():<10} {len(points):>8d} {res['duration']:>13.3f} "
            f"{res['final_phase']:>12.3f} {res['end_err_mm']:>14.5f}"
        )
        if args.demo != "all":
            plot_replay(name, points, res, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
