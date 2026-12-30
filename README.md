# PMDS & ToolPMDS

[![Paper](https://img.shields.io/badge/IEEE%20RA--L%202026-10.1109%2FLRA.2026.3732892-blue)](https://doi.org/10.1109/LRA.2026.3732892)
[![Project Page](https://img.shields.io/badge/Project%20Page-hsjung02.github.io-green)](https://hsjung02.github.io/publications/pmds/)
[![Demo](https://img.shields.io/badge/Interactive%20Demo-Browser-orange)](https://hsjung02.github.io/publications/pmds/#playground)
[![Release](https://img.shields.io/badge/Release-v1.0.0-lightgrey)](https://github.com/hsjung02/PMDS/releases/tag/v1.0.0)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-yellow)](demonstrations/README.md)

NumPy implementation of **PMDS** (IEEE RA-L 2026) and **ToolPMDS** (post-publication software extension for arm–tool phase coupling).

## Install & Quickstart

```bash
git clone https://github.com/hsjung02/PMDS.git
cd PMDS
pip install -e ".[examples]"   # core requires NumPy only; use [dev] for pytest
python examples/replay.py --demo threeturn
```

Or install the pinned `v1.0.0` package: `pip install "git+https://github.com/hsjung02/PMDS.git@v1.0.0"`.
For a full interactive walkthrough, open [`examples/pmds_quickstart.ipynb`](examples/pmds_quickstart.ipynb). Run tests with `pytest -q`.

![THREETURN numerical replay with PMDS](assets/threeturn_replay.png)

## PMDS Usage

`PMDS` takes SE(3) poses `(N, 4, 4)` (meters) sampled every `dt` seconds. Body twists use `[vx, vy, vz, wx, wy, wz]` (`m/s`, `rad/s`). Control loop: `reset(T0)` → `gvf(T)` → execute → `update_phase(T, V_actual, dt_control)` (`T` is the pre-step pose).

```python
import numpy as np
from pmds import DEFAULT_SE3_WEIGHT, PMDS
from pmds.geometry import MatrixExp6

points = np.repeat(np.eye(4)[None], 201, axis=0)
points[:, 0, 3] = np.linspace(0.0, 0.4, 201)

field = PMDS(points, dt=0.01, k=2.0, weight=DEFAULT_SE3_WEIGHT)
T = points[0].copy()
field.reset(T)

for _ in range(400):
    V_cmd = field.gvf(T)
    V_actual = V_cmd  # replace with measured body twist
    field.update_phase(T, V_actual, 0.005)
    T = T @ MatrixExp6(V_actual * 0.005)
```

- `weight=None` defaults to $`I_6`$; benchmarks below use `DEFAULT_SE3_WEIGHT` ($`W = \mathrm{diag}(1,1,1,0.1,0.1,0.1)`$) and $`k = 1`$.
- `projection_eps=1e-2` thresholds the **squared** weighted tangent speed $`\langle \mathrm{mvf}, \mathrm{mvf} \rangle_W`$.

### Recorded Benchmarks (`demonstrations/*.npz`)

```bash
python examples/replay.py --demo all --no-show
python examples/intervention.py
```

| Demo | Samples | Duration (s) | Endpoint error (mm) |
| --- | ---: | ---: | ---: |
| `SPIRAL` | 7,454 | 14.906 | 0.00306 |
| `THREETURN` | 10,000 | 19.998 | 0.00395 |
| `STOPGO` | 7,108 | 14.214 | < 0.00001 |
| `RETURN` | 6,426 | 12.850 | < 0.00001 |

*(Recorded Franka Panda poses, 500 Hz; numerical replay parity only, not hardware tracking metrics. See [`demonstrations/README.md`](demonstrations/README.md).)*

## ToolPMDS (Software Extension)

> Post-publication extension separate from the RA-L paper's experiments. Examples use **synthetic** arm and tool signals.

Couples arm phase $`s(t)`$ and tool phase $`s_q(t)`$ with default gain $`k_s = 1.5\,\mathrm{s}^{-1}`$:

$$
\begin{aligned}
\alpha(t) &= 1 - k_s\bigl(s(t) - s_q(t)\bigr), \\
\alpha_q(t) &= 1 + k_s\bigl(s(t) - s_q(t)\bigr).
\end{aligned}
$$

- **Discrete (`discrete=True`):** commands 0/1; $`s_q`$ advances at $`\alpha_q`$ only while reported state matches command.
- **Continuous (`discrete=False`):** commands $`\alpha_q \sigma_d(s_q)`$ with $`\dot{s}_q = \sigma_{\mathrm{actual}} / \sigma_d(s_q)`$ when $`\sigma_d^2 \ge \varepsilon`$, and regulates cumulative error $`q_d(s_q) - q`$ when $`\sigma_d^2 < \varepsilon`$.
- **Caveats:** coupling bounds the phase lead asymptotically by $`1/k_s`$ (not an instantaneous hard stop), and `update_phase(..., signal=signal_actual)` requires **actual** tool feedback. Pass `signal=None` for standard `PMDS`.

```python
from pmds import ToolPMDS

field = ToolPMDS(poses, grip_signal, discrete=True, dt=0.01, k=5.0, k_s=5.0, projection_eps=1e-8)
field.reset(poses[0])
V_cmd, tool_cmd = field.gvf(T)
field.update_phase(T, V_actual, dt_control, signal=tool_actual)
```

```bash
python examples/gripper_delay.py
python examples/spindle_slowdown.py
```

![ToolPMDS gripper response delay](assets/gripper_delay.png)

## Citation & License

Code: [MIT](LICENSE) · Recorded data (`demonstrations/*.npz`): [CC BY 4.0](demonstrations/README.md) · Software version `v1.0.0` ([CITATION.cff](CITATION.cff)).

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
