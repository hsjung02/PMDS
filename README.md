# PMDS

[![Paper](https://img.shields.io/badge/IEEE%20RA--L%202026-10.1109%2FLRA.2026.3732892-blue)](https://doi.org/10.1109/LRA.2026.3732892)
[![Project Page](https://img.shields.io/badge/Project%20Page-hsjung02.github.io-green)](https://hsjung02.github.io/publications/pmds/)
[![Demo](https://img.shields.io/badge/Demo-Interactive-orange)](https://hsjung02.github.io/publications/pmds/#playground)
[![Release](https://img.shields.io/badge/Release-v1.0.0-lightgrey)](https://github.com/hsjung02/PMDS/releases/tag/v1.0.0)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-yellow)](demonstrations/README.md)

Official Implementation of "Learning Spatially Ambiguous Trajectories From Demonstrations via Phase-Modulated Dynamical Systems" (RA-L 2026).

## Install

```bash
pip install "git+https://github.com/hsjung02/PMDS.git@v1.0.0"
```

For examples and tests:

```bash
git clone https://github.com/hsjung02/PMDS.git
cd PMDS
pip install -e ".[dev]"
pytest -q
```

## Quickstart

```bash
python examples/replay.py --demo threeturn   # spiral | threeturn | stopgo | return | all
python examples/intervention.py
```

Notebook: [`examples/pmds_quickstart.ipynb`](examples/pmds_quickstart.ipynb)

![THREETURN replay](assets/threeturn_replay.png)

## PMDS

`PMDS` supports both SE(3) poses (`space="se3"`, default, shape `(N, 4, 4)`, body twists `[vx, vy, vz, wx, wy, wz]`) and $`d`$-dimensional Euclidean trajectories (`space="euclidean"`, shape `(N, d)`).

```python
import numpy as np
from pmds import DEFAULT_SE3_WEIGHT, PMDS
from pmds.geometry import MatrixExp6

# SE(3)
points = np.repeat(np.eye(4)[None], 201, axis=0)
points[:, 0, 3] = np.linspace(0.0, 0.4, 201)

model = PMDS(points, dt=0.01, k=2.0, weight=DEFAULT_SE3_WEIGHT, space="se3")
T = points[0].copy()
model.reset(T)

for _ in range(400):
    V_cmd = model.gvf(T)
    V_actual = V_cmd
    model.update_phase(T, V_actual, 0.005)
    T = T @ MatrixExp6(V_actual * 0.005)

# Euclidean R^d
points_2d = np.column_stack([np.linspace(0.0, 0.4, 201), np.zeros(201)])
model_euc = PMDS(points_2d, dt=0.01, k=2.0, space="euclidean")
x = points_2d[0].copy()
model_euc.reset(x)
v_cmd = model_euc.gvf(x)
model_euc.update_phase(x, v_cmd, 0.005)
```

## ToolPMDS

`ToolPMDS` extends PMDS to coordinate a robot arm with a tool—either a **discrete** binary actuator (e.g., an open/close gripper) or a **continuous** actuator (e.g., a spindle velocity). The arm and tool each evolve along their demonstrations with independent phases $`s(t)`$ and $`s_q(t)`$, coupled bidirectionally ($`k_s = 1.5\,\mathrm{s}^{-1}`$ default):

$$
\begin{aligned}
\alpha(t) &= 1 - k_s\bigl(s(t) - s_q(t)\bigr), \\
\alpha_q(t) &= 1 + k_s\bigl(s(t) - s_q(t)\bigr).
\end{aligned}
$$

Each phase updates from actual feedback (`V_actual`, `signal=tool_actual`). When the tool is delayed or slowed, $`s_q(t)`$ lags and slows the arm via $`\alpha(t)`$; when the arm is held, the tool waits via $`\alpha_q(t)`$. Passing `signal=None` reduces `ToolPMDS` to `PMDS`.

```python
from pmds import ToolPMDS

model = ToolPMDS(
    poses, grip_signal, discrete=True, dt=0.01, k=5.0, k_s=5.0, projection_eps=1e-8
)
model.reset(poses[0])
V_cmd, tool_cmd = model.gvf(T)
model.update_phase(T, V_actual, dt_control, signal=tool_actual)
```

```bash
python examples/gripper_delay.py
python examples/spindle_slowdown.py
```

## Citation & License

Code: [MIT](LICENSE) · Data (`demonstrations/`): [CC BY 4.0](demonstrations/README.md) · See [CITATION.cff](CITATION.cff).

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
