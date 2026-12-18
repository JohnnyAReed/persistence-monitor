# Persistence Monitor (v3)

**Subspace-projected split-flow geometry and AR(1)-whitened conformal e-processes for runtime drift and collapse monitoring.**

`persistence-monitor` combines:
1. **Subspace-projected split-flow diagnostics (`O(k^2)`):** Projects high-dimensional trajectories onto a calibration-fit PCA basis $U_k \in \mathbb{R}^{d \times k}$, decomposes local drift Jacobians into symmetric divergence ($\operatorname{Tr} S$) and antisymmetric vorticity ($\|\Omega\|_F$), computes Tomita–Tomita irreversible circulation, and tracks two-sided state norm, mean shift, rolling variance, speed, and orthogonal-complement residual norm.
2. **AR(1)-whitened conformal e-processes:** Applies split-conformal calibration to cross-window AR(1) innovation residuals and runs a nonnegative supermartingale $M_t = \prod_{s \le t} ((1-\gamma) + \gamma e_s)$ with an explicit empirical Ville acceptance check ($P(T_b \le N) \le \alpha$ and $D_{b,N} \ge 0$).
3. **Action-conditioned transition-field probing (`lewm_eval.py`):** Evaluates $F(z_t, a_t) = \mathcal{P}(z_t, a_t) - z_t$ on learned world models (`LeWorldModel`) against SIGReg $\mathcal{N}(0, I)$ drift and straight-path negative controls.

---

## Reproducible Local Results (`python3 run_benchmark.py`)

Fixed global hyperparameters across every suite: $\alpha = 0.05$ ($b = 20.0$), $\kappa = 0.5$, $\gamma = 0.5$. All baselines are **two-sided** and calibrated at the same trajectory-level $\alpha = 0.05$ budget.

| Suite | Unified Whitened AUROC / Recall / Null FAR | Two-Sided Variance AUROC / Recall / Null FAR | Ville Check ($P_{\text{cross}} \le 0.05$, $D_{b,N} \ge 0$) |
| :--- | :---: | :---: | :---: |
| **Synthetic Unit Test: 2D Stochastic FHN** ($D=0.05$) | **1.0000** / **100.0%** / **0.0%** | 0.9685 / 39.0% / 2.0% | **PASS** ($0.00$, $+0.42001$) |
| **High-Dim Latent Scaling** ($d=192$, $k=8$ PCA) | **1.0000** / **100.0%** / **0.0%** | 1.0000 / 100.0% / 7.5% | **PASS** ($0.00$, $+0.51619$) |
| **Stress Test A: Pure Translation Drift** | **1.0000** / **100.0%** / **0.0%** | 0.5672 / 2.0% / 3.0% | **PASS** ($0.00$, $+0.51960$) |
| **Stress Test B: Oscillatory Blow-up** | **1.0000** / **100.0%** / **0.0%** | 1.0000 / 100.0% / 3.0% | **PASS** ($0.00$, $+0.51960$) |
| **External Neural Rollout (4D MLP, OOD Init)** | **0.8407** / **58.0%** / **11.0%** | 0.7837 / 24.0% / 6.0% | **FAIL** ($0.11$, $-4.52171$) |

### Negative Control: Healthy Goal-Directed Path Straightening
- **False-alarm rate on straightened trajectories:** **`1.0%`** ($N=100$, $\alpha=0.05$ — **PASS**).

### Known Limitation Confirmed by the Acceptance Gate
On the **purely deterministic** 4D PyTorch MLP rollout, the unified whitened monitor beats two-sided variance in separation (`0.8407` vs. `0.7837` AUROC), **but fails the Ville acceptance gate** (`null_far = 0.11 > 0.05`, `D_{b,N} = -4.52171 < 0`) because deterministic trajectories retain nonlinear cross-window dependence even after AR(1) filtering. Do not deploy sequential product e-processes on unwhitened deterministic rollouts without verifying $D_{b,N} \ge 0$ on held-out null trajectories.

---

## Quickstart

```bash
pip install -e .
python3 -m unittest test_persistence_monitor.py -v
python3 run_benchmark.py
```

For single-GPU `LeWorldModel` evaluation (Colab/Kaggle T4), run `lewm_eval.py --latents-npz <rollouts.npz>`.
