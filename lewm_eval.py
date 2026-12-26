"""
lewm_eval_v60.py — Dual-Representation, Belief-Recovery & EDO Evaluation Harness (v0.6.0)

Supports both:
  - Single-stream action-conditioned rollouts (backward-compatible with v5 .npz files)
  - Paired dual-representation rollouts (cal_pred, null_pred, ood_pred) separating
    encoded vs. predicted latents (arXiv:2612.07580) + Multi-Hypothesis Belief Recovery
    (arXiv:2612.01237) + TC-SIGReg decoupling (arXiv:2607.26924).

Benchmarks ONS, Mixture-of-Linear (ML), and finite-horizon EDO betting against
SIGReg norm-drift and ACI sensing-clock baselines.
"""

from __future__ import annotations

import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score

from persistence_monitor import (
    SubspaceProjector,
    extract_trajectory_features,
    DualRepresentationDiagnostician,
    DUAL_REP_KEYS,
    SINGLE_STREAM_ACTION_KEYS,
    MartingaleSafeVilleEProcess,
    AdaptiveConformalDeadline,
    LeanCertificateBridge,
    exact_ville_decomposition,
    UNIFIED_KEYS,
)

ALPHA = 0.05


def compute_sigreg_drift_scores(z_traj: np.ndarray) -> np.ndarray:
    d = z_traj.shape[1]
    norms = np.linalg.norm(z_traj, axis=1)
    return np.abs(norms - np.sqrt(d))


def _run_monitor(mon: MartingaleSafeVilleEProcess, null_f, ood_f) -> dict:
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
    y_true = np.array([0] * len(null_f) + [1] * len(ood_f))
    ville = exact_ville_decomposition(np.vstack(M_paths), b=1.0 / ALPHA)
    ville_cert = LeanCertificateBridge.verify_ville_identity(ville)
    return {
        "auroc": round(float(roc_auc_score(y_true, np.log1p(null_M + ood_M))), 4),
        "recall": round(ood_alarms / len(ood_f), 4),
        "null_far": round(null_alarms / len(null_f), 4),
        "ville_check": {**ville, "lean_bridge_passed": ville_cert["passed"]},
    }


def _summarize_diagnosis(diag: DualRepresentationDiagnostician, null_f, ood_f) -> dict:
    ood_hyps = [int(f["best_hypothesis_idx"][0]) for f in ood_f]
    counts = {name: 0 for name in diag.HYPOTHESIS_NAMES}
    for h in ood_hyps:
        counts[diag.HYPOTHESIS_NAMES[h]] += 1
    dominant_hyp = max(counts, key=counts.get)

    null_sig = float(np.mean([np.mean(f["sigreg_norm_dev"]) for f in null_f]))
    ood_sig = float(np.mean([np.mean(f["sigreg_norm_dev"]) for f in ood_f]))
    null_tc_p = float(np.mean([np.mean(f["tc_persistent_shift"]) for f in null_f]))
    ood_tc_p = float(np.mean([np.mean(f["tc_persistent_shift"]) for f in ood_f]))
    null_bel = float(np.mean([np.mean(f["belief_ll_ratio"]) for f in null_f]))
    ood_bel = float(np.mean([np.mean(f["belief_ll_ratio"]) for f in ood_f]))
    null_ep = float(np.mean([np.mean(f["enc_pred_l2"]) for f in null_f]))
    ood_ep = float(np.mean([np.mean(f["enc_pred_l2"]) for f in ood_f]))

    return {
        "dominant_ood_action_hypothesis": dominant_hyp,
        "ood_hypothesis_counts": counts,
        "mean_sigreg_norm_dev_ratio": round(ood_sig / max(1e-6, null_sig), 3),
        "mean_tc_persistent_shift_ratio": round(ood_tc_p / max(1e-6, null_tc_p), 3),
        "mean_belief_ll_ratio_delta": round(ood_bel - null_bel, 4),
        "mean_enc_pred_l2_ratio": round(ood_ep / max(1e-6, null_ep), 3) if null_ep > 0 else None,
    }


def evaluate_world_model_rollouts(
    cal_latents: list[np.ndarray],
    null_latents: list[np.ndarray],
    ood_latents: list[np.ndarray],
    cal_actions: list[np.ndarray] | None = None,
    null_actions: list[np.ndarray] | None = None,
    ood_actions: list[np.ndarray] | None = None,
    cal_pred: list[np.ndarray] | None = None,
    null_pred: list[np.ndarray] | None = None,
    ood_pred: list[np.ndarray] | None = None,
    straightened_latents: list[np.ndarray] | None = None,
    straightened_actions: list[np.ndarray] | None = None,
    straightened_pred: list[np.ndarray] | None = None,
    window: int = 16,
    stride: int = 4,
    k_subspace: int = 12,
) -> dict:
    proj = SubspaceProjector(max_components=k_subspace).fit(cal_latents)
    has_actions = cal_actions is not None and null_actions is not None and ood_actions is not None
    has_dual = has_actions and cal_pred is not None and null_pred is not None and ood_pred is not None

    if has_actions:
        diag = DualRepresentationDiagnostician(proj).fit(cal_latents, cal_actions)
        if has_dual:
            cal_f = [diag.extract_features(z, a, zp, window=window, stride=stride) for z, a, zp in zip(cal_latents, cal_actions, cal_pred)]
            null_f = [diag.extract_features(z, a, zp, window=window, stride=stride) for z, a, zp in zip(null_latents, null_actions, null_pred)]
            ood_f = [diag.extract_features(z, a, zp, window=window, stride=stride) for z, a, zp in zip(ood_latents, ood_actions, ood_pred)]
            keys = DUAL_REP_KEYS
            mode_name = "dual_representation"
        else:
            cal_f = [diag.extract_features(z, a, None, window=window, stride=stride) for z, a in zip(cal_latents, cal_actions)]
            null_f = [diag.extract_features(z, a, None, window=window, stride=stride) for z, a in zip(null_latents, null_actions)]
            ood_f = [diag.extract_features(z, a, None, window=window, stride=stride) for z, a in zip(ood_latents, ood_actions)]
            keys = SINGLE_STREAM_ACTION_KEYS
            mode_name = "action_conditioned"
    else:
        diag = None
        cal_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in cal_latents]
        null_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in null_latents]
        ood_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in ood_latents]
        keys = UNIFIED_KEYS
        mode_name = "autonomous_latent"

    mon_ons = MartingaleSafeVilleEProcess(alpha=ALPHA, feature_keys=keys, betting_mode="ons", score_mode="topk").fit(cal_f)
    mon_ml = MartingaleSafeVilleEProcess(alpha=ALPHA, feature_keys=keys, betting_mode="mixture_linear", score_mode="topk").fit(cal_f)
    mon_edo = MartingaleSafeVilleEProcess(alpha=ALPHA, feature_keys=keys, betting_mode="edo", score_mode="topk").fit(cal_f)

    sig_cal = [float(np.max(compute_sigreg_drift_scores(z))) for z in cal_latents]
    sig_thresh = float(np.quantile(sig_cal, 1.0 - ALPHA))
    sig_null = [float(np.max(compute_sigreg_drift_scores(z))) for z in null_latents]
    sig_ood = [float(np.max(compute_sigreg_drift_scores(z))) for z in ood_latents]

    y_true = np.array([0] * len(null_latents) + [1] * len(ood_latents))

    report = {
        "mode": mode_name,
        "window": int(window),
        "stride": int(stride),
        "persistence_monitor_v60_ons": _run_monitor(mon_ons, null_f, ood_f),
        "persistence_monitor_v60_mixture_linear": _run_monitor(mon_ml, null_f, ood_f),
        "persistence_monitor_v60_edo": _run_monitor(mon_edo, null_f, ood_f),
        "sigreg_drift_baseline": {
            "auroc": round(float(roc_auc_score(y_true, sig_null + sig_ood)), 4),
            "recall": round(sum(s > sig_thresh for s in sig_ood) / len(ood_latents), 4),
            "null_far": round(sum(s > sig_thresh for s in sig_null) / len(null_latents), 4),
        },
    }

    if has_actions and diag is not None:
        report["diagnosis_summary"] = _summarize_diagnosis(diag, null_f, ood_f)

        def aci_score_fn(f):
            return (
                f["sigreg_norm_dev"] / max(1e-6, float(np.std(f["sigreg_norm_dev"]) + 1.0))
                + f["tc_persistent_shift"]
                + 0.5 * f["belief_ll_ratio"]
                + 0.5 * f["enc_pred_l2"]
                + 0.25 * f["om_action_density"]
            )

        aci = AdaptiveConformalDeadline(alpha=ALPHA, eta_aci=0.05).fit(np.concatenate([aci_score_fn(f) for f in cal_f]))
        aci_null = [aci.run_rollout(aci_score_fn(f)) for f in null_f]
        aci_ood = [aci.run_rollout(aci_score_fn(f)) for f in ood_f]
        report["aci_sensing_clock"] = {
            "auroc": round(
                float(roc_auc_score(y_true, [r["max_ratio"] for r in aci_null] + [r["max_ratio"] for r in aci_ood])),
                4,
            ),
            "null_exceedance_rate": round(float(np.mean([r["exceedance_rate"] for r in aci_null])), 4),
            "ood_exceedance_rate": round(float(np.mean([r["exceedance_rate"] for r in aci_ood])), 4),
        }

    if straightened_latents is not None:
        if has_actions and straightened_actions is not None and diag is not None:
            if has_dual and straightened_pred is not None:
                st_f = [diag.extract_features(z, a, zp, window=window, stride=stride) for z, a, zp in zip(straightened_latents, straightened_actions, straightened_pred)]
            else:
                st_f = [diag.extract_features(z, a, None, window=window, stride=stride) for z, a in zip(straightened_latents, straightened_actions)]
        else:
            st_f = [extract_trajectory_features(z, dt=1.0, window=window, stride=stride, projector=proj) for z in straightened_latents]
        st_ons_alarms = sum(int(mon_ons.run_trajectory(f)["alarm_triggered"]) for f in st_f)
        st_ml_alarms = sum(int(mon_ml.run_trajectory(f)["alarm_triggered"]) for f in st_f)
        st_edo_alarms = sum(int(mon_edo.run_trajectory(f)["alarm_triggered"]) for f in st_f)
        report["straightening_negative_control"] = {
            "n_trajectories": len(straightened_latents),
            "ons_false_alarm_rate": round(st_ons_alarms / len(straightened_latents), 4),
            "ml_false_alarm_rate": round(st_ml_alarms / len(straightened_latents), 4),
            "edo_false_alarm_rate": round(st_edo_alarms / len(straightened_latents), 4),
            "control_passed": bool(
                (st_ons_alarms / len(straightened_latents)) <= ALPHA
                and (st_ml_alarms / len(straightened_latents)) <= ALPHA
                and (st_edo_alarms / len(straightened_latents)) <= ALPHA
            ),
        }

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate Persistence Monitor v6.0 on saved LeWM rollouts (.npz).")
    parser.add_argument("--latents-npz", type=str, required=True)
    parser.add_argument("--out-json", type=str, default="lewm_eval_v60_results.json")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()

    data = np.load(args.latents_npz)
    res = evaluate_world_model_rollouts(
        cal_latents=list(data["cal"]),
        null_latents=list(data["null"]),
        ood_latents=list(data["ood"]),
        cal_actions=list(data["cal_actions"]) if "cal_actions" in data else None,
        null_actions=list(data["null_actions"]) if "null_actions" in data else None,
        ood_actions=list(data["ood_actions"]) if "ood_actions" in data else None,
        cal_pred=list(data["cal_pred"]) if "cal_pred" in data else None,
        null_pred=list(data["null_pred"]) if "null_pred" in data else None,
        ood_pred=list(data["ood_pred"]) if "ood_pred" in data else None,
        straightened_latents=list(data["straightened"]) if "straightened" in data else None,
        straightened_actions=list(data["straightened_actions"]) if "straightened_actions" in data else None,
        straightened_pred=list(data["straightened_pred"]) if "straightened_pred" in data else None,
        window=args.window,
        stride=args.stride,
    )
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
