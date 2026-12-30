# PMDS & ToolPMDS

[![Paper](https://img.shields.io/badge/IEEE%20RA--L%202026-10.1109%2FLRA.2026.3732892-blue)](https://doi.org/10.1109/LRA.2026.3732892)
[![Project Page](https://img.shields.io/badge/Project%20Page-hsjung02.github.io-green)](https://hsjung02.github.io/publications/pmds/)
[![Interactive Demo](https://img.shields.io/badge/Interactive%20Demo-Try%20in%20Browser-orange)](https://hsjung02.github.io/publications/pmds/#playground)
[![Release](https://img.shields.io/badge/Release-v1.0.0-lightgrey)](https://github.com/hsjung02/PMDS/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/Code-MIT-yellow)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-yellow)](demonstrations/README.md)

Official NumPy implementation of **Phase-Modulated Dynamical Systems (PMDS)** from our IEEE RA-L 2026 paper *"Learning Spatially Ambiguous Trajectories From Demonstrations via Phase-Modulated Dynamical Systems"*, together with **ToolPMDS**, a post-publication software extension for coordinating an end effector and a tool via bidirectional phase coupling.

- **Paper:** [IEEE Xplore (RA-L, 2026)](https://ieeexplore.ieee.org/document/11685323/) · DOI [`10.1109/LRA.2026.3732892`](https://doi.org/10.1109/LRA.2026.3732892)
- **Project Page:** <https://hsjung02.github.io/publications/pmds/>
- **Interactive Playground (No install):** <https://hsjung02.github.io/publications/pmds/#playground>

---

## Quickstart

Core execution requires only **NumPy** (no robot drivers, URDF, or Pinocchio needed). Add `[examples]` for Matplotlib plots or `[dev]` for pytest.

```bash
git clone https://github.com/hsjung02/PMDS.git
cd PMDS
pip install -e ".[examples]"
```

Or install the pinned `v1.0.0` package directly:

```bash
pip install "git+https://github.com/hsjung02/PMDS.git@v1.0.0"
```

Replay the recorded **THREETURN** demonstration (three self-intersecting loops on a Franka Emika Panda):

```bash
python examples/replay.py --demo threeturn
```

![THREETURN numerical replay with PMDS](assets/threeturn_replay.png)

---

## What Is Included

| Component | Scope | Relation to IEEE RA-L 2026 Paper |
| --- | --- | --- |
| `PMDS` (`pmds/pmds.py`) | $SE(3)$ single-demonstration vector field, closest-pose initialization, executed-motion phase update, optional `set_reference_stop` | Reference implementation of the RA-L paper |
| `ToolPMDS` (`pmds/tool_pmds.py`) | Independent arm/tool phases $(s(t), s_q(t))$, bidirectional coupling, discrete gripper & continuous spindle modes, no-tool mode | **Software extension** released after the paper (separate from the paper's experimental results) |
| `demonstrations/` | Four recorded Panda trajectories (`spiral.npz`, `threeturn.npz`, `stopgo.npz`, `return.npz`) as `(N, 4, 4)` poses and `dt` | Recorded robot poses extracted from the benchmark demonstrations |
| `examples/` & `tests/` | Replay, external hold/reversal vs. demonstrated pause, synthetic gripper delay & spindle slowdown, quickstart notebook (`pmds_quickstart.ipynb`), standalone pytest suite | Recorded Panda poses in `replay.py`/`intervention.py`; **synthetic** arm & tool signals in `gripper_delay.py`/`spindle_slowdown.py` |

---

## Try PMDS

### 1. Control Loop API (Your Own Trajectory)

PMDS operates on homogeneous pose arrays `points` of shape `(N, 4, 4)` sampled every `dt` seconds. Body twists follow the linear-first convention `V = [vx, vy, vz, wx, wy, wz]` in `[m/s, rad/s]`.

Each control step follows the four-stage loop `reset(T0)` → `gvf(T)` → execute motion → `update_phase(T, V_actual, dt_control)`:

```python
import numpy as np
from pmds import DEFAULT_SE3_WEIGHT, PMDS
from pmds.geometry import MatrixExp6

# Minimal custom demonstration: 200 poses translating along +x at 0.2 m/s
dt = 0.01
points = np.repeat(np.eye(4)[None], 201, axis=0)
points[:, 0, 3] = np.linspace(0.0, 0.4, 201)

field = PMDS(points, dt=dt, k=2.0, weight=DEFAULT_SE3_WEIGHT)
T = points[0].copy()
field.reset(T)

dt_control = 0.005
for _ in range(400):
    V_cmd = field.gvf(T)                # desired body twist at current pose T
    V_actual = V_cmd                    # replace with measured robot body twist
    field.update_phase(T, V_actual, dt_control)  # T is the pre-step pose
    T = T @ MatrixExp6(V_actual * dt_control)
```

Implementation notes:
- **`weight=None`** uses the $6 \times 6$ identity matrix. The benchmark replays explicitly pass `DEFAULT_SE3_WEIGHT = (1.0, 1.0, 1.0, 0.1, 0.1, 0.1)` ($`W = \mathrm{diag}(1,1,1,0.1,0.1,0.1)`$).
- **`projection_eps=1e-2`** (default) is compared against the **squared** weighted tangent speed $\langle \mathrm{mvf}(t), \mathrm{mvf}(t) \rangle_W$. It governs both the perpendicular projection in `cvf` and the zero-tangent unit-rate continuation branch in `update_phase` (allowing phase to advance through demonstrated stops while freezing when externally held during motion).

### 2. Replaying All Four Recorded Benchmarks, Interventions & Notebook

```bash
python examples/replay.py --demo all --no-show
python examples/intervention.py
```

For an end-to-end interactive walkthrough covering custom $SE(3)$ trajectories, all four recorded Panda benchmarks, interventions, and `ToolPMDS`, open [`examples/pmds_quickstart.ipynb`](examples/pmds_quickstart.ipynb) in Jupyter or Google Colab.

Ideal-execution numerical replay baseline (`dt = 2 ms`, $`k = 1`$, $`W = \mathrm{diag}(1,1,1,0.1,0.1,0.1)`$):

| Benchmark | Samples | Duration (s) | Endpoint position error (mm) |
| --- | ---: | ---: | ---: |
| `SPIRAL` | 7,454 | 14.906 | 0.00306 |
| `THREETURN` | 10,000 | 19.998 | 0.00395 |
| `STOPGO` | 7,108 | 14.214 | < 0.00001 |
| `RETURN` | 6,426 | 12.850 | < 0.00001 |

*These numbers verify numerical replay parity of the standalone package; they are not real-robot tracking metrics or a full reproduction of the paper's hardware experiments.*

---

## ToolPMDS: Bidirectional Arm–Tool Coordination

> **Scope note:** `ToolPMDS` is a software extension distributed with this release and was not part of the IEEE RA-L 2026 paper experiments.

`ToolPMDS` assigns separate phases to the end effector, $s(t)$, and the tool, $s_q(t)$ (both in demonstration seconds, clipped to $[0, T]$). With default nominal rates of $1$, their nominal progression rates are coupled bidirectionally:

$$
\begin{aligned}
\alpha(t) &= 1 - k_s\bigl(s(t) - s_q(t)\bigr), \\
\alpha_q(t) &= 1 + k_s\bigl(s(t) - s_q(t)\bigr),
\end{aligned}
$$

with default coupling gain $`k_s = 1.5\,\mathrm{s}^{-1}`$. When the arm leads the tool, $`\alpha(t)`$ decreases while $`\alpha_q(t)`$ increases, and vice versa.

- **Discrete tool** (`discrete=True`, e.g., a binary 0/1 gripper): commands $`\sigma_{\mathrm{cmd}}(t) = \sigma_d(s_q(t))`$. Tool phase advances at $`\dot{s}_q(t) = \alpha_q(t)`$ only when the reported actual state matches the command; otherwise $`\dot{s}_q(t) = 0`$.
- **Continuous tool** (`discrete=False`, e.g., a spindle angular velocity): when $`\sigma_d(s_q)^2 \ge \varepsilon`$, commands $`\sigma_{\mathrm{cmd}}(t) = \alpha_q(t)\,\sigma_d(s_q)`$ and updates $`\dot{s}_q(t) = \sigma_{\mathrm{actual}} / \sigma_d(s_q)`$. When $`\sigma_d(s_q)^2 < \varepsilon`$, regulates the cumulative variable $`q(t) = \int \sigma\,\mathrm{d}t`$ toward $`q_d(s_q)`$ via $`\sigma_{\mathrm{cmd}} = k\bigl(q_d(s_q) - q\bigr)`$ with $`\dot{s}_q(t) = \alpha_q(t)`$.
- **No-tool mode** (`signal=None`): reduces identically to `PMDS` and returns `None` for the tool command.
- **Full interface**: supports explicit `reset(phase=...)`, per-interval external `reference=(T_d, V_d)` (pass the identical reference to both `gvf` and `update_phase`), independent `nominal_rate` / `tool_nominal_rate`, and `full_contraction=True`.

**Important caveats:**
1. Phase coupling does not enforce an instantaneous hard stop: if the tool halts while the arm tracks its command ideally, the arm's phase lead $s(t) - s_q(t)$ asymptotically approaches $1 / k_s$ (before boundary clipping).
2. Always pass the **actual reported tool feedback** (`signal=signal_actual`) to `update_phase`. Feeding back the commanded signal masks tool delays or failures.

### Synthetic ToolPMDS Examples

Both scripts below use a synthetic reach–wait–carry trajectory (`dt = 10 ms`, `dt_control = 1 ms`, $k = 5$, $k_s = 5\,\mathrm{s}^{-1}$, `projection_eps = 1e-8`):

```python
from pmds import ToolPMDS

field = ToolPMDS(poses, grip_signal, discrete=True, dt=0.01, k=5.0, k_s=5.0, projection_eps=1e-8)
field.reset(poses[0])

V_cmd, tool_cmd = field.gvf(T)
# Execute V_cmd on the arm -> measure V_actual; send tool_cmd -> read tool_actual
field.update_phase(T, V_actual, dt_control, signal=tool_actual)
```

Run the discrete gripper response delay and continuous spindle slowdown examples:

```bash
python examples/gripper_delay.py
python examples/spindle_slowdown.py
```

![ToolPMDS gripper response delay](assets/gripper_delay.png)

In `examples/gripper_delay.py`, the close command is issued near $t = 1.8\,\mathrm{s}$ while the gripper continues reporting open (`0`) until $t = 2.3\,\mathrm{s}$. Tool phase freezes near $s_q = 1.801\,\mathrm{s}$ and arm phase slows down to $s = 1.985\,\mathrm{s}$ at $t = 2.3\,\mathrm{s}$, then both resume smoothly once closure is confirmed.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -q
```

---

## Citation

If you use PMDS, ToolPMDS, or the bundled demonstrations in your research, please cite the IEEE RA-L paper (and software version `v1.0.0`, see [CITATION.cff](CITATION.cff)):

```bibtex
@ARTICLE{11685323,
  author={Jung, Hyunseo and Kim, Jonghyeok and Kim, Keehoon},
  journal={IEEE Robotics and Automation Letters},
  title={Learning Spatially Ambiguous Trajectories From Demonstrations via Phase-Modulated Dynamical Systems},
  year={2026},
  volume={11},
  number={11},
  pages={12663-12670},
  doi={10.1109/LRA.2026.3732892}
}
```

## License

- **Source code** (`pmds/`, `examples/`, `tests/`): [MIT License](LICENSE).
- **Recorded demonstration data** (`demonstrations/*.npz`): [CC BY 4.0](demonstrations/README.md).
