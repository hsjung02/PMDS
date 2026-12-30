# Recorded SE(3) Demonstrations

This directory provides the four Franka Emika Panda end-effector demonstrations used in the PMDS benchmarks:

| File | Benchmark | Samples ($N$) | Sample interval `dt` (s) | Duration (s) | Behavior |
| --- | --- | ---: | ---: | ---: | --- |
| `spiral.npz` | **SPIRAL** | 7,454 | 0.002 | 14.906 | Smooth 3D spiral without spatial ambiguity |
| `threeturn.npz` | **THREETURN** | 10,000 | 0.002 | 19.998 | Three self-intersecting loops followed by an exit |
| `stopgo.npz` | **STOPGO** | 7,108 | 0.002 | 14.214 | Motion containing an intentional ~3 s stationary pause |
| `return.npz` | **RETURN** | 6,426 | 0.002 | 12.850 | Outward-and-return motion retracing the same positions |

## File Format and Units

Each `.npz` archive contains two keys:

- `points`: `float64` NumPy array of shape `(N, 4, 4)` representing homogeneous end-effector poses in $SE(3)$ with translation in **meters** and rotation matrices in $SO(3)$.
- `dt`: `float64` scalar sampling interval in **seconds** (~`0.002` s, 500 Hz).

Example loading snippet:

```python
import numpy as np

data = np.load("demonstrations/threeturn.npz")
points = data["points"]   # shape (10000, 4, 4), SE(3) poses (meters)
dt = float(data["dt"])    # ~0.002 s
```

## Generation and Provenance

The trajectories were recorded on a Franka Emika Panda manipulator at the Department of Mechanical Engineering, Pohang University of Science and Technology (POSTECH), for the IEEE RA-L 2026 paper *"Learning Spatially Ambiguous Trajectories from Demonstrations via Phase-Modulated Dynamical Systems"* (DOI: `10.1109/LRA.2026.3732892`).

Raw joint-space robot logs recorded at 1 kHz were downsampled by a factor of 2 (`use_every=2`, 500 Hz) and mapped to end-effector $SE(3)$ poses via Panda forward kinematics so that this public package can run with NumPy alone (without raw robot logs, URDF files, or Pinocchio).

Note that tool signals used in `examples/gripper_delay.py` and `examples/spindle_slowdown.py` are **synthetically generated** in Python and are not recorded from hardware.

## License

The demonstration files in this directory (`*.npz`) are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (<https://creativecommons.org/licenses/by/4.0/>).

If you reuse these trajectories in academic work or benchmarks, please attribute the authors and cite:

> H. Jung, J. Kim, and K. Kim, "Learning Spatially Ambiguous Trajectories From Demonstrations via Phase-Modulated Dynamical Systems," *IEEE Robotics and Automation Letters*, vol. 11, no. 11, pp. 12663–12670, 2026, doi: 10.1109/LRA.2026.3732892.
