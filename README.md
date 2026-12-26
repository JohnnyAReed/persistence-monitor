# Persistence Monitor (`v0.6.0`)

**Proof-carrying runtime drift, shift-diagnosis, and anytime-valid certification for stochastic dynamical systems and paired world-model rollouts.**

`persistence-monitor` detects dynamical drift, rotational collapse, and action-response shifts while enforcing a strict trajectory-level false-alarm bound ($\alpha = 0.05$, Ville threshold $b = 20.0$) and verifying non-negative supermartingale conservation ($D_{b,N} \ge 0$) via `LeanCertificateBridge`.

---

## Core Architecture

1. **Subspace-Projected Split-Flow Diagnostics ($O(k^2)$):** Projects high-dimensional trajectories onto a calibration-fit PCA basis $U_k \in \mathbb{R}^{d \times k}$, decomposes local drift Jacobians into symmetric divergence ($\operatorname{Tr} S$) and antisymmetric vorticity ($\|\Omega\|_F$), and tracks orthogonal-complement drift and Onsager–Machlup path-measure observables.
2. **Martingale-Safe Sequential E-Processes (`ons`, `mixture_linear`, `edo`):** Applies `AR(L)` innovation whitening, step-conditioned local conformal calibration, Huber single-step e-value gating, and Leave-One-Trajectory-Out (LOO) conditional normalization across three append-only ledgers:
   - `EvidenceTreeLedger` (`ons`): Online Newton Step adaptive betting.
   - `MixtureLinearBettingLedger` (`mixture_linear`): Convex mixture over fixed linear betting fractions.
   - `EDOBettingLedger` (`edo`): Finite-horizon Exponential-Decay-Optimal betting.
3. **Dual-Representation World-Model Diagnosis (`DualRepresentationDiagnostician`):** Separates encoded ($z_{\text{enc}}$) vs. predicted ($z_{\text{pred}}$) latents, scores transition residuals against a multi-hypothesis action-response bank (`nominal`, `inverted`, `damped`, `amplified`, `zero_action`), and pairs full-space `SIGReg` norm deviation with temporally centered `TC-SIGReg` residuals.
4. **Formal Verification & Certificates (`LeanCertificateBridge`, `ContinuousTUR_Bridge_v51.lean`):** Checks split-flow orthogonality, exact Ville conservation ($1 = b P_{\text{cross}} + V_{b,N} + D_{b,N} + R_{b,N}$ with $D_{b,N} \ge 0$), and exports outward-rounded IEEE-754 interval Lipschitz bounds (`torchlean-interval-lipschitz-cert.v2`).

---

## Empirical Results

### 1. Stochastic Dynamical Systems (Verified Core Domain)
Across the stochastic SDE benchmarks (`2D Stochastic FHN`, `192D Latent Scaling`, `Pure Translation Drift`, `Oscillatory Blow-up`), the monitor achieves **1.0000 AUROC**, **98–100% recall**, **0.0% null FAR**, and passes `LeanCertificateBridge.verify_ville_identity()` ($D_{b,N} \ge 0$).

### 2. Real `LeWorldModel` (`quentinll/lewm-pusht`, 192D `ViTModel`, `T=128`, `window=16`, `stride=4`)
Evaluated on paired `(z_enc, z_pred)` rollouts under an inverted-action dynamics shift (`-a_2d` in `model.predict`, recorded in `lewm_eval_v60_dual_t128.json`):

| Monitor / Baseline | AUROC | Recall (@ α=0.05) | Null FAR (`P_cross`) | Ville / Bridge (`D_bN >= 0`) |
| :--- | :---: | :---: | :---: | :--- |
| **PM v0.6.0 (`ons`)** | **0.7082** | 0.0000 | **0.0000** | `D_bN=+0.6705`, `lean_bridge_passed=true` |
| **PM v0.6.0 (`mixture_linear`)** | **0.7246** | **0.0200** | **0.0000** | `D_bN=+0.7350`, `lean_bridge_passed=true` |
| **PM v0.6.0 (`edo`)** | **0.7226** | **0.0400** | **0.0000** | `D_bN=+0.9167`, `lean_bridge_passed=true` |
| **ACI Sensing Clock** | **0.6792** | — | — | `null=0.0214`, `ood=0.0607` |
| **SIGReg Drift Baseline** | 0.4808 | 0.1200 | 0.1200 *(violates α=0.05)* | — |
| **Straightening Negative Control** | — | — | **0.0000** (`n=30`) | `control_passed=true` (`ons`, `ml`, `edo`) |

* **Shift Diagnosis:** Correctly identifies `"inverted"` on `36/50` OOD trajectories (`mean_enc_pred_l2_ratio = 1.573`).
* **Honest Scope Boundaries:** On **unpaired** random-action `lewm-pusht` rollouts (without `z_pred`), `sigreg_drift_baseline` retains higher AUROC (`0.7464–0.7620`). On paired `T=128` rollouts, recall at $b=20.0$ remains modest (`0.02–0.04`) due to conservative LOO wealth headroom ($D_{b,N} = +0.67$ to $+0.92$).

---

## Quickstart

```bash
pip install -e .
python3 -m unittest test_persistence_monitor.py -v
```

To evaluate saved `LeWorldModel` rollouts (`.npz`):
```bash
python3 lewm_eval.py --latents-npz lewm_pusht_v6_dual_t128.npz --out-json lewm_eval_v60_dual_t128.json
```

---

## Related Formal Core
- **`JohnnyAReed/persistence-mechanics`** (commit `41b061b`): **cLEANsheet v2.11.0 Verified Gold** — offline clean-room build and transitive axiom audit across 11 `.lean` files (914 LoC, 34 theorems/lemmas) using strictly `[propext, Classical.choice, Quot.sound]`.
- **`JohnnyAReed/ContinuousTUR`**: 26 sorry-free audited theorems for continuous-time Stratonovich TUR, bounded-drift Girsanov–Cramér–Rao bounds, and 1D periodic ring NESS witnesses.
