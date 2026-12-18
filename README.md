# Persistence Monitor (`v0.3.0`)

**Anytime-valid runtime drift and collapse monitoring for stochastic dynamical systems.**

`persistence-monitor` detects when a live trajectory drifts, loses rotational structure, or blows up—while guaranteeing a false-alarm rate at or below $\alpha = 0.05$ across arbitrary stopping times. It is designed for **stochastic** dynamical systems and high-dimensional latent trajectories, and explicitly flags its failure modes on **deterministic** neural rollouts and black-box pixel-to-latent world models.

---

## How It Works

1. **Subspace-projected split-flow diagnostics ($O(k^2)$):** Projects high-dimensional trajectories onto a calibration-fit PCA basis $U_k \in \mathbb{R}^{d \times k}$, decomposes local drift Jacobians into symmetric divergence ($\operatorname{Tr} S$) and antisymmetric vorticity ($\|\Omega\|_F$), computes Tomita–Tomita irreversible circulation, and tracks two-sided state norm, mean shift, rolling variance, speed, and orthogonal-complement residual norm.
2. **AR(1)-whitened conformal $e$-processes:** Applies split-conformal calibration to cross-window AR(1) innovation residuals and runs a nonnegative supermartingale $M_t = \prod_{s \le t} ((1-\gamma) + \gamma e_s)$ with an explicit empirical Ville acceptance check ($P(T_b \le N) \le \alpha$ and $D_{b,N} \ge 0$).
3. **Action-conditioned transition-field probing (`lewm_eval.py`):** Evaluates $F(z_t, a_t) = \mathcal{P}(z_t, a_t) - z_t$ on learned world models (`LeWorldModel`) against `SIGReg` $\mathcal{N}(0, I)$ drift and straight-path negative controls.

---

## Quick Usage

```python
from persistence_monitor import SubspaceProjector, extract_trajectory_features, InnovationVilleEProcess

proj = SubspaceProjector(max_components=8).fit(cal_trajs)
cal_feats = [extract_trajectory_features(t, dt=0.05, projector=proj) for t in cal_trajs]
mon = InnovationVilleEProcess(alpha=0.05).fit(cal_feats)
result = mon.run_trajectory(extract_trajectory_features(test_traj, dt=0.05, projector=proj))
# result["alarm_triggered"], result["alarm_step"], result["max_M"]
```

---

## Reproducible Benchmarks (`python3 run_benchmark.py`)

Fixed global hyperparameters across every suite: $\alpha = 0.05$ ($b = 20.0$), $\kappa = 0.5$, $\gamma = 0.5$. All baselines are **two-sided** and calibrated at the same trajectory-level $\alpha = 0.05$ budget.

| Suite | Unified Whitened AUROC / Recall / Null FAR | Baseline AUROC / Recall / Null FAR | Ville Check ($P_{\text{cross}} \le 0.05$, $D_{b,N} \ge 0$) |
| :--- | :---: | :---: | :---: |
| **Synthetic Unit Test: 2D Stochastic FHN** ($D=0.05$) | **1.0000** / **100.0%** / **0.0%** | 0.9685 / 39.0% / 2.0% *(Var)* | **PASS** ($0.00$, $+0.42001$) |
| **High-Dim Latent Scaling** ($d=192$, $k=8$ PCA) | **1.0000** / **100.0%** / **0.0%** | 1.0000 / 100.0% / 7.5% *(Var)* | **PASS** ($0.00$, $+0.51619$) |
| **Stress Test A: Pure Translation Drift** | **1.0000** / **100.0%** / **0.0%** | 0.5672 / 2.0% / 3.0% *(Var)* | **PASS** ($0.00$, $+0.51960$) |
| **Stress Test B: Oscillatory Blow-up** | **1.0000** / **100.0%** / **0.0%** | 1.0000 / 100.0% / 3.0% *(Var)* | **PASS** ($0.00$, $+0.51960$) |
| **External Neural Rollout (4D MLP, OOD Init)** | **0.8407** / **58.0%** / **11.0%** | 0.7837 / 24.0% / 6.0% *(Var)* | **FAIL** ($0.11$, $-4.52171$) |
| **Real `LeWorldModel` (`hf_pusht`, 192D, $k=12$)** | 0.6178 / 0.0% / **0.0%** | **0.7788** / **24.0%** / 4.0% *(SIGReg)* | **PASS** ($0.00$, $+0.16796$) |

### Negative Controls & Scope Boundaries
- **Healthy Goal-Directed Path Straightening:** **`1.0%`** false-alarm rate on synthetic straightened trajectories ($N=100$, $\alpha=0.05$ — **PASS**) and **`0.0%`** on real `LeWorldModel` straightened trajectories ($N=30$ — **PASS**).
- **Deterministic 4D MLP Rollout (Ville Gate Fail):** Beats two-sided variance in separation (`0.8407` vs. `0.7837` AUROC), **but fails the Ville acceptance gate** (`null_far = 0.11 > 0.05`, `D_{b,N} = -4.52171 < 0`) because deterministic trajectories retain nonlinear cross-window dependence even after AR(1) filtering. Do not deploy sequential product $e$-processes on deterministic rollouts without verifying $D_{b,N} \ge 0$ on held-out null trajectories.
- **Real `LeWorldModel` (`hf_pusht`) Open-Loop Rollouts (Branch C):** Preserves `0.0%` false-alarm rate and satisfies the Ville bound ($D_{b,N} = +0.16796$), **but trails the `SIGReg` norm-drift baseline** (`0.6178` vs. `0.7788` AUROC; `0.0%` vs. `24.0%` recall), isolating why deterministic pixel-to-latent world models require white-box Jacobian or reachability coupling rather than black-box windowing.

---

## Quickstart & Related Formal Core

```bash
pip install -e .
python3 -m unittest test_persistence_monitor.py -v
python3 run_benchmark.py
```

For single-GPU `LeWorldModel` evaluation (Colab/Kaggle T4), run `lewm_eval.py --latents-npz <rollouts.npz>`.

*Related Lean 4 formal core:* `JohnnyAReed/persistence-mechanics` (machine-checked continuous-time non-equilibrium thermodynamics and split-flow foundations).
