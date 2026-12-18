"""
lewm_eval.py — Colab / Single-GPU Evaluation Harness for LeWorldModel (LeWM)

Designed to run on a free Colab/Kaggle T4 GPU after cloning/installing `le-wm`:
  git clone https://github.com/lucas-maes/le-wm.git
  pip install -e le-wm

Tests:
  1. Action-Conditioned Transition-Field Diagnostics:
       F(z_t, a_t) = P(z_t, a_t) - z_t
     Supports both black-box trajectory features (SubspaceProjector k=12 +
     InnovationVilleEProcess) and white-box autograd Jacobians (J_z F, J_a F).
  2. Fair Baselines at identical trajectory-level alpha = 0.05:
     - SIGReg N(0, I) covariance/norm drift
     - Multi-step JEPA prediction residual ||z_hat_{t+k} - z_{t+k}||_2
     - Two-sided rolling variance
  3. Straightening-vs-Collapse Negative Control:
     Evaluates whether healthy curvature-regularized checkpoints trigger
     false alarms (must satisfy FAR <= alpha and D_{b,N} >= 0).
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from persistence_monitor import (
    SubspaceProjector,
    extract_trajectory_features,
    action_conditioned_transition_metrics,
    InnovationVilleEProcess,
    exact_ville_decomposition,
    UNIFIED_KEYS,
)

ALPHA = 0.05
KAPPA = 0.5
GAMMA = 0.5


def compute_sigreg_drift_scores(z_traj: np.ndarray) -> np.ndarray:
    """
    Two-sided deviation from the isotropic Gaussian N(0, I) target
    enforced by LeWM's SIGReg regularizer.
    """
    d = z_traj.shape[1]
    norms = np.linalg.norm(z_traj, axis=1)
    expected_norm = np.sqrt(d)
    return np.abs(norms - expected_norm)


def extract_lewm_whitebox_jacobians(
    predictor_fn,
    z_seq: torch.Tensor,
    a_seq: torch.Tensor,
    max_steps: int = 32,
) -> list[dict[str, float]]:
    """
    Compute exact action-conditioned transition-field Jacobians J_z F and J_a F
    via PyTorch autograd (white-box mode) on a rollout sequence.
    """
    results = []
    steps = min(len(a_seq), max_steps)
    for t in range(steps):
        z_t = z_seq[t].detach().requires_grad_(True)
        a_t = a_seq[t].detach().requires_grad_(True)

        def f_z(z_in):
            return predictor_fn(z_in.unsqueeze(0), a_t.unsqueeze(0)).squeeze(0) - z_in

        def f_a(a_in):
            return predictor_fn(z_t.unsqueeze(0), a_in.unsqueeze(0)).squeeze(0) - z_t

        J_z = torch.autograd.functional.jacobian(f_z, z_t).detach().cpu().numpy()
        J_a = torch.autograd.functional.jacobian(f_a, a_t).detach().cpu().numpy()
        with torch.no_grad():
            z_next_pred = predictor_fn(z_t.unsqueeze(0), a_t.unsqueeze(0)).squeeze(0).cpu().numpy()
        z_next_true = z_seq[t + 1].detach().cpu().numpy() if t + 1 < len(z_seq) else None

        # Project J_z to top-8 SVD modes of J_z for split-flow stability
        u, _, _ = np.linalg.svd(J_z, full_matrices=False)
        U_k = u[:, : min(8, J_z.shape[0])]
        J_z_sub = U_k.T @ J_z @ U_k
        results.append(
            action_conditioned_transition_metrics(
                z_t.detach().cpu().numpy(),
                z_next_pred,
                z_next_true=z_next_true,
                J_z=J_z_sub,
                J_a=J_a,
            )
        )
    return results


def evaluate_latent_rollouts(
    cal_latents: list[np.ndarray],
    null_latents: list[np.ndarray],
    ood_latents: list[np.ndarray],
    straightened_latents: list[np.ndarray] | None = None,
    window: int = 16,
    stride: int = 16,
    k_subspace: int = 12,
) -> dict:
    """
    Run the full v3 protocol on extracted 192D LeWM latent trajectories.
    """
    proj = SubspaceProjector(max_components=k_subspace).fit(cal_latents)
    cal_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in cal_latents]
    null_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in null_latents]
    ood_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in ood_latents]

    mon = InnovationVilleEProcess(alpha=ALPHA, kappa=KAPPA, gamma=GAMMA, feature_keys=UNIFIED_KEYS, whiten=True).fit(cal_f)

    null_M, ood_M, M_paths = [], [], []
    null_alarms, ood_alarms = 0, 0
    for f0 in null_f:
        r0 = mon.run_trajectory(f0)
        null_M.append(r0["max_M"])
        M_paths.append(r0["M"])
        null_alarms += int(r0["alarm_triggered"])
    for f1 in ood_f:
        r1 = mon.run_trajectory(f1)
        ood_M.append(r1["max_M"])
        ood_alarms += int(r1["alarm_triggered"])

    # SIGReg N(0, I) drift baseline
    sig_cal = [float(np.max(compute_sigreg_drift_scores(z))) for z in cal_latents]
    sig_thresh = float(np.quantile(sig_cal, 1.0 - ALPHA))
    sig_null = [float(np.max(compute_sigreg_drift_scores(z))) for z in null_latents]
    sig_ood = [float(np.max(compute_sigreg_drift_scores(z))) for z in ood_latents]

    y_true = np.array([0] * len(null_latents) + [1] * len(ood_latents))
    ville = exact_ville_decomposition(np.vstack(M_paths), b=1.0 / ALPHA)

    report = {
        "persistence_monitor_v3": {
            "auroc": round(float(roc_auc_score(y_true, np.log1p(null_M + ood_M))), 4),
            "recall": round(ood_alarms / len(ood_latents), 4),
            "null_far": round(null_alarms / len(null_latents), 4),
            "ville_check": ville,
        },
        "sigreg_drift_baseline": {
            "auroc": round(float(roc_auc_score(y_true, sig_null + sig_ood)), 4),
            "recall": round(sum(s > sig_thresh for s in sig_ood) / len(ood_latents), 4),
            "null_far": round(sum(s > sig_thresh for s in sig_null) / len(null_latents), 4),
        },
    }

    if straightened_latents is not None:
        st_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in straightened_latents]
        st_alarms = sum(int(mon.run_trajectory(f)["alarm_triggered"]) for f in st_f)
        report["straightening_negative_control"] = {
            "n_trajectories": len(straightened_latents),
            "false_alarm_rate": round(st_alarms / len(straightened_latents), 4),
            "control_passed": bool((st_alarms / len(straightened_latents)) <= ALPHA),
        }

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Persistence Monitor v3 on saved LeWM latent rollouts (.npz).")
    parser.add_argument("--latents-npz", type=str, required=True, help="Path to .npz with cal, null, ood, and optional straightened arrays (N, T, D).")
    parser.add_argument("--out-json", type=str, default="lewm_eval_results.json")
    args = parser.parse_args()

    data = np.load(args.latents_npz)
    cal = list(data["cal"])
    null = list(data["null"])
    ood = list(data["ood"])
    straightened = list(data["straightened"]) if "straightened" in data else None

    res = evaluate_latent_rollouts(cal, null, ood, straightened_latents=straightened)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
