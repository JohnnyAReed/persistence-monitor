"""
persistence_monitor.py — Subspace Split-Flow & Innovation E-Process Monitor (v3)

Implements:
  Layer 1: Subspace-Projected Split-Flow & Two-Sided Drift Diagnostics
    - Top-k PCA subspace projection U_k (fit strictly on null calibration data)
      for O(k^2) Jacobian estimation in high-dimensional latents (e.g. d=192).
    - Symmetric/Antisymmetric split: J = S + Omega
        S = 0.5 * (J + J^T)     -> divergence div(f) = Tr(S)
        Omega = 0.5 * (J - J^T) -> vorticity ||Omega||_F
    - Tomita-Tomita irreversible circulation ||E[(x-mu)dx^T - dx(x-mu)^T]||_F
    - Two-sided amplitude, translation, and orthogonal-complement residual norms:
        state_norm, mean_shift, rolling_var, mean_speed, orth_norm
    - Action-conditioned transition-field probe F(z_t, a_t) = P(z_t, a_t) - z_t
      for white-box PyTorch world models (LeWorldModel / JEPA).

  Layer 2: Anytime-Valid Innovation E-Process & Exact Ville Decomposition
    - Cross-window AR(1) innovation whitening: r_t = phi_t - (W phi_{t-1} + b)
      fit strictly on null calibration transitions to restore E[e_t | F_{t-1}] <= 1
      on autocorrelated neural/ODE rollouts.
    - Conformal rank e-variable e_t = kappa * p_t^(kappa - 1)
    - Nonnegative test supermartingale M_t = prod_t ((1 - gamma) + gamma * e_t)
    - Empirical Ville decomposition: P(T_b <= N) <= 1/b and D_{b,N} >= 0.

  Layer 3: Auditable Evidence Record
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Layer 1: Subspace Projection & Split-Flow Diagnostics
# ---------------------------------------------------------------------------

class SubspaceProjector:
    """
    Orthonormal PCA subspace U_k in R^{d x k} fit on null calibration trajectories.
    Reduces O(d^2) local Jacobian estimation to O(k^2) while tracking the
    orthogonal-complement residual ||(I - U_k U_k^T)(x - mu)||_2.
    """

    def __init__(self, max_components: int = 8):
        self.max_components = max_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None  # shape (d, k)
        self.d_: int = 0
        self.k_: int = 0

    def fit(self, trajectories: Sequence[np.ndarray]) -> "SubspaceProjector":
        stacked = np.vstack(trajectories)
        self.d_ = stacked.shape[1]
        self.mean_ = np.mean(stacked, axis=0)
        centered = stacked - self.mean_
        # Economy SVD on centered calibration samples
        # Subsample if very large to keep calibration fast on CPU
        if len(centered) > 8000:
            idx = np.linspace(0, len(centered) - 1, 8000, dtype=int)
            centered = centered[idx]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        self.k_ = min(self.max_components, self.d_, vt.shape[0])
        self.components_ = vt[: self.k_].T  # (d, k)
        return self

    def project(self, traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Call fit() before project()")
        centered = traj - self.mean_
        z_sub = centered @ self.components_
        recon = z_sub @ self.components_.T
        orth = centered - recon
        orth_norm = np.linalg.norm(orth, axis=1)
        return z_sub, orth_norm


def estimate_local_jacobian(
    traj_window: np.ndarray,
    dt: float,
    ridge: float = 1e-2,
    lag: int = 5,
) -> np.ndarray:
    """
    Estimate local linear drift Jacobian A in dx/dt ~ A x + b
    over a rolling trajectory window of shape (W, k) via multi-lag ridge regression.
    """
    if traj_window.ndim != 2 or traj_window.shape[0] < lag + 3:
        raise ValueError("traj_window too short for lag")
    X = traj_window[:-lag]
    dX = (traj_window[lag:] - traj_window[:-lag]) / (lag * dt)
    W_eff, k = X.shape

    X_c = X - X.mean(axis=0, keepdims=True)
    dX_c = dX - dX.mean(axis=0, keepdims=True)

    gram = X_c.T @ X_c + ridge * W_eff * np.eye(k)
    A_T = np.linalg.solve(gram, X_c.T @ dX_c)
    return A_T.T


def split_flow_metrics(J: np.ndarray) -> Dict[str, float]:
    """
    Decompose Jacobian J into symmetric strain S and antisymmetric vorticity Omega:
      S = 0.5 * (J + J^T),  Omega = 0.5 * (J - J^T).
    """
    S = 0.5 * (J + J.T)
    Omega = 0.5 * (J - J.T)
    div = float(np.trace(S))
    vorticity_norm = float(np.linalg.norm(Omega, ord="fro"))
    strain_norm = float(np.linalg.norm(S, ord="fro"))
    solenoidal_ratio = vorticity_norm / (vorticity_norm + strain_norm + 1e-8)
    return {
        "divergence": div,
        "vorticity_norm": vorticity_norm,
        "strain_norm": strain_norm,
        "solenoidal_ratio": solenoidal_ratio,
    }


def extract_trajectory_features(
    traj: np.ndarray,
    dt: float,
    window: int = 25,
    stride: int = 1,
    projector: Optional[SubspaceProjector] = None,
) -> Dict[str, np.ndarray]:
    """
    Slide a rolling window over trajectory `traj` (shape (T, d)) and compute
    subspace-projected split-flow diagnostics + two-sided amplitude/translation
    and orthogonal-complement features.
    """
    T_len, d = traj.shape
    indices = list(range(window, T_len + 1, stride))
    n = len(indices)

    if projector is not None:
        z_proj, orth_norms = projector.project(traj)
        cal_mean = projector.mean_
    else:
        z_proj = traj
        orth_norms = np.zeros(T_len)
        cal_mean = np.zeros(d)

    vorticity = np.zeros(n)
    divergence = np.zeros(n)
    solenoidal_ratio = np.zeros(n)
    circulation = np.zeros(n)
    state_norm = np.zeros(n)
    mean_shift = np.zeros(n)
    rolling_var = np.zeros(n)
    mean_speed = np.zeros(n)
    orth_norm = np.zeros(n)

    lag = min(5, max(1, window // 4))
    for k, end_idx in enumerate(indices):
        seg_full = traj[end_idx - window : end_idx]
        seg_sub = z_proj[end_idx - window : end_idx]

        J = estimate_local_jacobian(seg_sub, dt=dt, ridge=1e-2, lag=lag)
        sf = split_flow_metrics(J)
        vorticity[k] = sf["vorticity_norm"]
        divergence[k] = sf["divergence"]
        solenoidal_ratio[k] = sf["solenoidal_ratio"]

        Xc = seg_sub[:-lag] - seg_sub.mean(axis=0, keepdims=True)
        dX = (seg_sub[lag:] - seg_sub[:-lag]) / (lag * dt)
        L_mat = (Xc.T @ dX - dX.T @ Xc) / len(Xc)
        circulation[k] = float(np.linalg.norm(L_mat, ord="fro"))

        state_norm[k] = float(np.linalg.norm(seg_full[-1]))
        mean_shift[k] = float(np.linalg.norm(np.mean(seg_full, axis=0) - cal_mean))
        rolling_var[k] = float(np.mean(np.var(seg_full, axis=0)))
        mean_speed[k] = float(np.mean(np.linalg.norm(np.diff(seg_full, axis=0), axis=1)) / dt)
        orth_norm[k] = float(np.mean(orth_norms[end_idx - window : end_idx]))

    return {
        "step_idx": np.array(indices, dtype=int),
        "vorticity": vorticity,
        "divergence": divergence,
        "solenoidal_ratio": solenoidal_ratio,
        "circulation": circulation,
        "state_norm": state_norm,
        "mean_shift": mean_shift,
        "rolling_var": rolling_var,
        "mean_speed": mean_speed,
        "orth_norm": orth_norm,
    }


def action_conditioned_transition_metrics(
    z_t: np.ndarray,
    z_next_pred: np.ndarray,
    z_next_true: Optional[np.ndarray] = None,
    J_z: Optional[np.ndarray] = None,
    J_a: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute step-level diagnostics for an action-conditioned world model
    (e.g. LeWorldModel) with transition field F(z_t, a_t) = P(z_t, a_t) - z_t.
    Supports both black-box prediction residuals and white-box autograd Jacobians.
    """
    F = z_next_pred - z_t
    out: Dict[str, float] = {
        "transition_norm": float(np.linalg.norm(F)),
        "latent_norm": float(np.linalg.norm(z_t)),
    }
    if z_next_true is not None:
        out["pred_error"] = float(np.linalg.norm(z_next_pred - z_next_true))
    if J_z is not None:
        sf = split_flow_metrics(J_z)
        out["J_z_vorticity"] = sf["vorticity_norm"]
        out["J_z_divergence"] = sf["divergence"]
        out["J_z_solenoidal"] = sf["solenoidal_ratio"]
    if J_a is not None:
        svals = np.linalg.svd(J_a, compute_uv=False)
        out["J_a_min_sv"] = float(np.min(svals)) if len(svals) else 0.0
        out["J_a_max_sv"] = float(np.max(svals)) if len(svals) else 0.0
        out["J_a_cond"] = float(out["J_a_max_sv"] / (out["J_a_min_sv"] + 1e-8))
    return out


# ---------------------------------------------------------------------------
# Layer 2: Innovation-Whitened E-Process & Exact Ville Decomposition
# ---------------------------------------------------------------------------

UNIFIED_KEYS = (
    "vorticity",
    "divergence",
    "solenoidal_ratio",
    "circulation",
    "state_norm",
    "mean_shift",
    "rolling_var",
    "mean_speed",
    "orth_norm",
)

SPLIT_FLOW_ONLY_KEYS = (
    "vorticity",
    "divergence",
    "solenoidal_ratio",
    "circulation",
)


class InnovationVilleEProcess:
    """
    Anytime-valid sequential persistence monitor using AR(1) cross-window
    innovation whitening and two-sided standardized nonconformity scoring.

    Why AR(1) whitening:
      On deterministic or low-noise neural/ODE rollouts, raw window features
      phi_t remain strongly autocorrelated across consecutive blocks, violating
      E_H0[e_t | F_{t-1}] <= 1 and driving D_{b,N} < 0. Fitting a ridge AR(1)
      predictor phi_hat_t = W phi_{t-1} + b on null calibration transitions and
      scoring the innovation residual r_t = phi_t - phi_hat_t restores near-
      martingale behavior while preserving sensitivity to abrupt or sustained drift.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        kappa: float = 0.5,
        gamma: float = 0.5,
        feature_keys: Sequence[str] = UNIFIED_KEYS,
        whiten: bool = True,
        ar_ridge: float = 1e-2,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        if not (0.0 < kappa < 1.0):
            raise ValueError("kappa must be in (0, 1)")
        if not (0.0 < gamma <= 1.0):
            raise ValueError("gamma must be in (0, 1]")

        self.alpha = alpha
        self.threshold = 1.0 / alpha
        self.kappa = kappa
        self.gamma = gamma
        self.feature_keys = tuple(feature_keys)
        self.whiten = whiten
        self.ar_ridge = ar_ridge

        self.mu0_: Optional[np.ndarray] = None
        self.sig0_: Optional[np.ndarray] = None
        self.ar_W_: Optional[np.ndarray] = None
        self.ar_b_: Optional[np.ndarray] = None
        self.res_mu_: Optional[np.ndarray] = None
        self.res_sig_: Optional[np.ndarray] = None
        self.cal_scores_t0_: Optional[np.ndarray] = None
        self.cal_scores_tr_: Optional[np.ndarray] = None

    def _stack(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([features[k] for k in self.feature_keys])

    def fit(self, cal_features: List[Dict[str, np.ndarray]]) -> "InnovationVilleEProcess":
        # Split-conformal partition: first half fits AR(1) & scaling,
        # second half calibrates empirical rank p-values out-of-sample.
        if len(cal_features) >= 6:
            mid = len(cal_features) // 2
            fit_feats = cal_features[:mid]
            conf_feats = cal_features[mid:]
        else:
            fit_feats = cal_features
            conf_feats = cal_features

        X0_fit = np.vstack([self._stack(f)[0:1] for f in fit_feats])
        self.mu0_ = np.mean(X0_fit, axis=0)
        self.sig0_ = np.std(X0_fit, axis=0) + 1e-6

        if self.whiten:
            prev_list, next_list = [], []
            for f in fit_feats:
                M = self._stack(f)
                if len(M) >= 2:
                    prev_list.append(M[:-1])
                    next_list.append(M[1:])
            P = np.vstack(prev_list)
            N_mat = np.vstack(next_list)

            P_std = (P - self.mu0_) / self.sig0_
            N_std = (N_mat - self.mu0_) / self.sig0_
            P_aug = np.column_stack([P_std, np.ones(len(P_std))])
            m = P_std.shape[1]
            reg = self.ar_ridge * len(P_aug) * np.eye(m + 1)
            reg[-1, -1] = 1e-6
            WB = np.linalg.solve(P_aug.T @ P_aug + reg, P_aug.T @ N_std)
            self.ar_W_ = WB[:-1].T
            self.ar_b_ = WB[-1]

            pred_fit = P_std @ self.ar_W_.T + self.ar_b_
            res_fit = N_std - pred_fit
            self.res_mu_ = np.mean(res_fit, axis=0)
            self.res_sig_ = np.std(res_fit, axis=0) + 1e-6

            # Out-of-sample conformal calibration on conf_feats
            X0_conf = np.vstack([self._stack(f)[0:1] for f in conf_feats])
            c_prev, c_next = [], []
            for f in conf_feats:
                M = self._stack(f)
                if len(M) >= 2:
                    c_prev.append(M[:-1])
                    c_next.append(M[1:])
            Pc_std = (np.vstack(c_prev) - self.mu0_) / self.sig0_
            Nc_std = (np.vstack(c_next) - self.mu0_) / self.sig0_
            res_conf = Nc_std - (Pc_std @ self.ar_W_.T + self.ar_b_)

            self.cal_scores_t0_ = np.sort(self._score_t0(X0_conf))
            self.cal_scores_tr_ = np.sort(self._score_transitions(res_conf))
        else:
            all_X = np.vstack([self._stack(f) for f in cal_features])
            self.res_mu_ = np.mean(all_X, axis=0)
            self.res_sig_ = np.std(all_X, axis=0) + 1e-6
            scores_all = np.mean(np.abs((all_X - self.res_mu_) / self.res_sig_), axis=1)
            self.cal_scores_t0_ = np.sort(scores_all)
            self.cal_scores_tr_ = self.cal_scores_t0_

        return self

    def _score_t0(self, X0: np.ndarray) -> np.ndarray:
        z = np.abs((X0 - self.mu0_) / self.sig0_)
        # Combine mean and max two-sided z-deviation so single-channel drift (e.g. translation) is caught
        return 0.5 * np.mean(z, axis=1) + 0.5 * np.max(z, axis=1)

    def _score_transitions(self, res: np.ndarray) -> np.ndarray:
        z = np.abs((res - self.res_mu_) / self.res_sig_)
        return 0.5 * np.mean(z, axis=1) + 0.5 * np.max(z, axis=1)

    def run_trajectory(self, features: Dict[str, np.ndarray]) -> Dict[str, object]:
        if self.cal_scores_t0_ is None or self.cal_scores_tr_ is None:
            raise RuntimeError("Call fit() before run_trajectory()")

        X = self._stack(features)
        T_win = len(X)

        if self.whiten:
            s0 = self._score_t0(X[0:1])
            p0 = (1.0 + (len(self.cal_scores_t0_) - np.searchsorted(self.cal_scores_t0_, s0, side="left"))) / (
                len(self.cal_scores_t0_) + 1.0
            )
            if T_win >= 2:
                P_std = (X[:-1] - self.mu0_) / self.sig0_
                N_std = (X[1:] - self.mu0_) / self.sig0_
                res = N_std - (P_std @ self.ar_W_.T + self.ar_b_)
                str_vals = self._score_transitions(res)
                idx = np.searchsorted(self.cal_scores_tr_, str_vals, side="left")
                ptr = (1.0 + (len(self.cal_scores_tr_) - idx)) / (len(self.cal_scores_tr_) + 1.0)
                p_vals = np.concatenate([p0, ptr])
                raw_scores = np.concatenate([s0, str_vals])
            else:
                p_vals = p0
                raw_scores = s0
        else:
            raw_scores = np.mean(np.abs((X - self.res_mu_) / self.res_sig_), axis=1)
            idx = np.searchsorted(self.cal_scores_tr_, raw_scores, side="left")
            p_vals = (1.0 + (len(self.cal_scores_tr_) - idx)) / (len(self.cal_scores_tr_) + 1.0)

        e_vals = self.kappa * np.power(p_vals, self.kappa - 1.0)
        M = np.ones(T_win + 1)
        alarm_idx: Optional[int] = None
        for t, e_t in enumerate(e_vals, start=1):
            M[t] = M[t - 1] * ((1.0 - self.gamma) + self.gamma * e_t)
            if alarm_idx is None and M[t] >= self.threshold:
                alarm_idx = t - 1

        return {
            "M": M[1:],
            "e_vals": e_vals,
            "p_vals": p_vals,
            "raw_scores": raw_scores,
            "alarm_triggered": alarm_idx is not None,
            "alarm_feature_idx": alarm_idx,
            "alarm_step": int(features["step_idx"][alarm_idx]) if alarm_idx is not None else None,
            "max_M": float(np.max(M[1:])),
        }


def exact_ville_decomposition(
    M_paths: np.ndarray,
    b: float,
) -> Dict[str, object]:
    """
    Compute the empirical terms of the finite-horizon Ville decomposition:
      1 = b * P(T_b <= N) + V_{b,N} + D_{b,N} + R_{b,N}
    Non-trivial falsifiable checks:
      - P(T_b <= N) <= 1 / b  (Ville's inequality)
      - D_{b,N} >= 0           (supermartingale predictable decrease non-negative)
    """
    K, N = M_paths.shape
    crossed = M_paths >= b
    any_cross = np.any(crossed, axis=1)
    first_cross = np.argmax(crossed, axis=1)

    p_cross = float(np.mean(any_cross))
    overshoot = np.where(any_cross, M_paths[np.arange(K), first_cross] - b, 0.0)
    V_bN = float(np.mean(overshoot))
    R_bN = float(np.mean(np.where(~any_cross, M_paths[:, -1], 0.0)))
    D_bN = float(1.0 - (b * p_cross + V_bN + R_bN))

    return {
        "b": float(b),
        "N": int(N),
        "K": int(K),
        "P_cross": p_cross,
        "ville_bound_satisfied": bool(p_cross <= (1.0 / b) + 1e-12),
        "V_bN_overshoot": V_bN,
        "D_bN_predictable_decrease": D_bN,
        "D_bN_nonnegative": bool(D_bN >= -1e-9),
        "R_bN_remaining": R_bN,
    }


# ---------------------------------------------------------------------------
# Layer 3: Auditable Evidence Record
# ---------------------------------------------------------------------------

@dataclass
class AuditRecord:
    schema_version: str
    alpha_budget: float
    ville_threshold: float
    lean_certificate_anchors: Dict[str, str]
    calibration_digest: str
    suite_summaries: Dict[str, Dict[str, object]]


def build_audit_record(
    alpha: float,
    cal_digest_payload: str,
    suite_summaries: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    digest = hashlib.sha256(cal_digest_payload.encode("utf-8")).hexdigest()[:16]
    rec = AuditRecord(
        schema_version="persistence-monitor-audit.v3",
        alpha_budget=alpha,
        ville_threshold=1.0 / alpha,
        lean_certificate_anchors={
            "fhn_vorticity_exact": "PersistenceMechanics/FitzHughNagumo.lean::fhn_vorticity_at_three (-5/3 at c=3)",
            "cleansheet_stage2": "JohnnyAReed/persistence-mechanics@41b061b (cLEANsheet Verified Gold)",
        },
        calibration_digest=digest,
        suite_summaries=suite_summaries,
    )
    return asdict(rec)
