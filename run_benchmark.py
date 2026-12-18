"""
run_benchmark.py — Anti-Tautology Benchmark & Stress-Test Suite (v3)

Tests:
  1. Synthetic Unit Test: 2D Stochastic FitzHugh-Nagumo (SDE)
  2. External Neural Rollout Drift: PyTorch MLP on 4D Coupled Van der Pol (OOD Init)
     - Verifies whether AR(1) innovation whitening restores D_{b,N} >= 0 vs unwhitened
  3. High-Dimensional Latent Scaling (d=192): Subspace-projected split-flow (k=8)
     + orthogonal complement norm vs two-sided scalar baselines
  4. Straightening-vs-Collapse Negative Control: Healthy goal-directed trajectory
     straightening must NOT trigger false alarms (FAR <= alpha)
  5. Adversarial Stress Tests:
     - Pure Translation Drift (intact limit cycle, drifting mean)
     - High-Frequency Oscillatory Blow-up
"""

from __future__ import annotations

import json
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp
from sklearn.metrics import roc_auc_score

from persistence_monitor import (
    SubspaceProjector,
    extract_trajectory_features,
    InnovationVilleEProcess,
    UNIFIED_KEYS,
    SPLIT_FLOW_ONLY_KEYS,
    exact_ville_decomposition,
    build_audit_record,
)

# Fixed global hyperparameters across all experiments (no per-test tuning)
ALPHA = 0.05
KAPPA = 0.5
GAMMA = 0.5


class TwoSidedBaseline:
    """Fair two-sided scalar baseline calibrated at trajectory-level alpha."""

    def __init__(self, key: str, alpha: float = ALPHA):
        self.key = key
        self.alpha = alpha
        self.mu = 0.0
        self.sig = 1.0
        self.thresh = 0.0

    def fit(self, cal_features: list[dict[str, np.ndarray]]) -> "TwoSidedBaseline":
        vals = np.concatenate([f[self.key] for f in cal_features])
        self.mu = float(np.mean(vals))
        self.sig = float(np.std(vals) + 1e-6)
        max_z = [float(np.max(np.abs(f[self.key] - self.mu) / self.sig)) for f in cal_features]
        self.thresh = float(np.quantile(max_z, 1.0 - self.alpha))
        return self

    def score_trajectory(self, features: dict[str, np.ndarray]) -> tuple[float, bool]:
        z = np.abs(features[self.key] - self.mu) / self.sig
        m = float(np.max(z))
        return m, bool(m > self.thresh)


def _eval_eprocess(
    monitor: InnovationVilleEProcess,
    null_feats: list[dict[str, np.ndarray]],
    alt_feats: list[dict[str, np.ndarray]],
    onset_steps: list[int] | None = None,
) -> dict:
    null_M, alt_M, M_null_paths = [], [], []
    null_alarms, alt_alarms = 0, 0
    lead_times = []

    for f0 in null_feats:
        r0 = monitor.run_trajectory(f0)
        null_M.append(r0["max_M"])
        M_null_paths.append(r0["M"])
        if r0["alarm_triggered"]:
            null_alarms += 1

    for idx, f1 in enumerate(alt_feats):
        r1 = monitor.run_trajectory(f1)
        alt_M.append(r1["max_M"])
        if r1["alarm_triggered"]:
            alt_alarms += 1
            if onset_steps is not None:
                lead_times.append(int(r1["alarm_step"]) - int(onset_steps[idx]))

    n0, n1 = len(null_feats), len(alt_feats)
    y_true = np.array([0] * n0 + [1] * n1)
    ville = exact_ville_decomposition(np.vstack(M_null_paths), b=1.0 / ALPHA)

    out = {
        "auroc": round(float(roc_auc_score(y_true, np.log1p(null_M + alt_M))), 4),
        "recall": round(alt_alarms / n1, 4),
        "null_far": round(null_alarms / n0, 4),
        "ville_check": {
            "P_cross": round(float(ville["P_cross"]), 4),
            "ville_bound_satisfied": ville["ville_bound_satisfied"],
            "D_bN_predictable_decrease": round(float(ville["D_bN_predictable_decrease"]), 5),
            "D_bN_nonnegative": ville["D_bN_nonnegative"],
        },
    }
    if lead_times:
        out["median_delay_steps"] = float(np.median(lead_times))
    return out


def evaluate_suite(
    name: str,
    cal_feats: list[dict[str, np.ndarray]],
    null_feats: list[dict[str, np.ndarray]],
    alt_feats: list[dict[str, np.ndarray]],
    onset_steps: list[int] | None = None,
) -> dict:
    mon_unified = InnovationVilleEProcess(
        alpha=ALPHA, kappa=KAPPA, gamma=GAMMA, feature_keys=UNIFIED_KEYS, whiten=True
    ).fit(cal_feats)
    mon_sf = InnovationVilleEProcess(
        alpha=ALPHA, kappa=KAPPA, gamma=GAMMA, feature_keys=SPLIT_FLOW_ONLY_KEYS, whiten=True
    ).fit(cal_feats)
    mon_unwhitened = InnovationVilleEProcess(
        alpha=ALPHA, kappa=KAPPA, gamma=GAMMA, feature_keys=UNIFIED_KEYS, whiten=False
    ).fit(cal_feats)

    b_var = TwoSidedBaseline("rolling_var", alpha=ALPHA).fit(cal_feats)
    b_norm = TwoSidedBaseline("state_norm", alpha=ALPHA).fit(cal_feats)
    b_speed = TwoSidedBaseline("mean_speed", alpha=ALPHA).fit(cal_feats)

    def eval_baseline(b: TwoSidedBaseline) -> dict:
        s0, s1 = [], []
        far, rec = 0, 0
        for f0 in null_feats:
            sv, av = b.score_trajectory(f0)
            s0.append(sv)
            far += int(av)
        for f1 in alt_feats:
            sv, av = b.score_trajectory(f1)
            s1.append(sv)
            rec += int(av)
        y_true = np.array([0] * len(null_feats) + [1] * len(alt_feats))
        return {
            "auroc": round(float(roc_auc_score(y_true, s0 + s1)), 4),
            "recall": round(rec / len(alt_feats), 4),
            "null_far": round(far / len(null_feats), 4),
        }

    return {
        "benchmark": name,
        "n_null": len(null_feats),
        "n_alt": len(alt_feats),
        "alpha": ALPHA,
        "unified_whitened": _eval_eprocess(mon_unified, null_feats, alt_feats, onset_steps),
        "split_flow_whitened": _eval_eprocess(mon_sf, null_feats, alt_feats, onset_steps),
        "unified_unwhitened_ablation": _eval_eprocess(mon_unwhitened, null_feats, alt_feats, onset_steps),
        "two_sided_variance": eval_baseline(b_var),
        "two_sided_norm": eval_baseline(b_norm),
        "two_sided_speed": eval_baseline(b_speed),
    }


# ---------------------------------------------------------------------------
# 1. Synthetic Unit Test: 2D Stochastic FitzHugh-Nagumo
# ---------------------------------------------------------------------------

def simulate_fhn(
    rng: np.random.Generator,
    n_steps: int = 7200,
    dt: float = 0.025,
    D: float = 0.05,
    collapse: bool = False,
    onset_step: int = 2400,
) -> np.ndarray:
    a, b, I_ext, c0 = 0.7, 0.8, 0.5, 3.0
    traj = np.zeros((n_steps, 2))
    v, w = -1.0, -0.3
    sigma = np.sqrt(2.0 * D * dt)
    for t in range(n_steps):
        traj[t] = (v, w)
        if collapse and t >= onset_step:
            frac = min(1.0, (t - onset_step) / 800.0)
            c = c0 * (1.0 - frac) + 0.55 * frac
            I_eff = I_ext * (1.0 - 0.85 * frac)
        else:
            c = c0
            I_eff = I_ext
        dv = c * (v - (v ** 3) / 3.0 - w + I_eff) * dt + sigma * rng.standard_normal()
        dw = ((v + a - b * w) / c) * dt + sigma * rng.standard_normal()
        v += dv
        w += dw
    return traj


def run_fhn_unit_test(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    dt, window, stride = 0.025, 350, 350
    cal = [extract_trajectory_features(simulate_fhn(rng, collapse=False)[200:], dt=dt, window=window, stride=stride) for _ in range(80)]
    null_f = [extract_trajectory_features(simulate_fhn(rng, collapse=False)[200:], dt=dt, window=window, stride=stride) for _ in range(100)]
    alt_f = [extract_trajectory_features(simulate_fhn(rng, collapse=True, onset_step=2400)[200:], dt=dt, window=window, stride=stride) for _ in range(100)]
    return evaluate_suite(
        "Synthetic Unit Test: 2D Stochastic FitzHugh-Nagumo (D=0.05, c=3.0->0.55)",
        cal, null_f, alt_f, onset_steps=[2200] * 100
    )


# ---------------------------------------------------------------------------
# 2. External Validation: PyTorch MLP on 4D Coupled Van der Pol (OOD Init)
# ---------------------------------------------------------------------------

def coupled_vdp_rhs(t: float, y: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = y
    mu, eps = 1.5, 0.25
    return np.array([
        y1,
        mu * (1.0 - x1 ** 2) * y1 - x1 + eps * (x2 - x1),
        y2,
        mu * (1.0 - x2 ** 2) * y2 - x2 + eps * (x1 - x2),
    ])


class NeuralDynamicsMLP(nn.Module):
    def __init__(self, dim: int = 4, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_neural_rollout_benchmark(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dt = 0.05

    X_list, Y_list = [], []
    for _ in range(120):
        ang = rng.uniform(0, 2 * np.pi, size=2)
        rad = rng.uniform(1.2, 2.4, size=2)
        y0 = np.array([rad[0] * np.cos(ang[0]), rad[0] * np.sin(ang[0]),
                       rad[1] * np.cos(ang[1]), rad[1] * np.sin(ang[1])])
        sol = solve_ivp(coupled_vdp_rhs, (0.0, 12.0), y0, t_eval=np.arange(0.0, 12.0, dt))
        traj = sol.y.T
        X_list.append(traj[:-1])
        Y_list.append((traj[1:] - traj[:-1]) / dt)

    X_train = torch.tensor(np.vstack(X_list), dtype=torch.float32)
    Y_train = torch.tensor(np.vstack(Y_list), dtype=torch.float32)

    model = NeuralDynamicsMLP(dim=4, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()
    for _ in range(25):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), 512):
            idx = perm[i : i + 512]
            loss = loss_fn(model(X_train[idx]), Y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    def rollout_neural(y0: np.ndarray, n_steps: int = 900) -> np.ndarray:
        x = torch.tensor(y0, dtype=torch.float32).unsqueeze(0)
        traj = np.zeros((n_steps, 4))
        with torch.no_grad():
            for t in range(n_steps):
                traj[t] = x.squeeze(0).numpy()
                x = torch.clamp(x + model(x) * dt, -50.0, 50.0)
        return traj

    def sample_init(r_lo: float, r_hi: float) -> np.ndarray:
        ang = rng.uniform(0, 2 * np.pi, size=2)
        rad = rng.uniform(r_lo, r_hi, size=2)
        return np.array([rad[0] * np.cos(ang[0]), rad[0] * np.sin(ang[0]),
                         rad[1] * np.cos(ang[1]), rad[1] * np.sin(ang[1])])

    window, stride = 60, 60
    cal_f = [extract_trajectory_features(rollout_neural(sample_init(1.4, 2.2))[100:], dt=dt, window=window, stride=stride) for _ in range(80)]
    null_f = [extract_trajectory_features(rollout_neural(sample_init(1.4, 2.2))[100:], dt=dt, window=window, stride=stride) for _ in range(100)]
    alt_f = [extract_trajectory_features(rollout_neural(sample_init(3.2, 4.5))[100:], dt=dt, window=window, stride=stride) for _ in range(100)]
    return evaluate_suite(
        "External Neural Rollout Drift (PyTorch MLP on 4D Coupled Van der Pol, OOD Init)",
        cal_f, null_f, alt_f
    )


# ---------------------------------------------------------------------------
# 3. High-Dimensional Latent Scaling Test (d=192 -> Subspace k=8)
# ---------------------------------------------------------------------------

def run_high_dim_scaling_test(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    d = 192
    k_latent = 8
    dt, window, stride = 0.05, 50, 50
    Q, _ = np.linalg.qr(rng.standard_normal((d, k_latent)))

    def sim_hd(off_manifold: bool = False) -> np.ndarray:
        n_steps = 850
        z = rng.standard_normal(k_latent) * 0.5
        z[0:2] = [1.2, 0.0]
        traj = np.zeros((n_steps, d))
        sigma_lat = np.sqrt(2.0 * 0.03 * dt)
        for t in range(n_steps):
            noise_orth = 0.04 * rng.standard_normal(d)
            if off_manifold and t >= 300:
                # Off-manifold orthogonal drift + latent damping
                frac = min(1.0, (t - 300) / 250.0)
                noise_orth += (0.18 * frac) * rng.standard_normal(d)
                omega = 2.0 * (1.0 - 0.5 * frac)
            else:
                omega = 2.0
            traj[t] = z @ Q.T + noise_orth
            dz = np.zeros(k_latent)
            for j in range(0, k_latent, 2):
                x0, x1 = z[j], z[j + 1]
                r2 = x0 ** 2 + x1 ** 2
                dz[j] = -omega * x1 + 0.8 * (1.0 - r2) * x0
                dz[j + 1] = omega * x0 + 0.8 * (1.0 - r2) * x1
            z = z + dz * dt + sigma_lat * rng.standard_normal(k_latent)
        return traj

    cal_raw = [sim_hd(False)[50:] for _ in range(60)]
    proj = SubspaceProjector(max_components=8).fit(cal_raw)
    cal_f = [extract_trajectory_features(tr, dt=dt, window=window, stride=stride, projector=proj) for tr in cal_raw]
    null_f = [extract_trajectory_features(sim_hd(False)[50:], dt=dt, window=window, stride=stride, projector=proj) for _ in range(80)]
    alt_f = [extract_trajectory_features(sim_hd(True)[50:], dt=dt, window=window, stride=stride, projector=proj) for _ in range(80)]
    return evaluate_suite(
        "High-Dimensional Latent Scaling (d=192, k=8 PCA Subspace + Orth Residual)",
        cal_f, null_f, alt_f
    )


# ---------------------------------------------------------------------------
# 4. Straightening-vs-Collapse Negative Control + Adversarial Stress Tests
# ---------------------------------------------------------------------------

def run_controls_and_stress_tests(seed: int = 99) -> dict:
    rng = np.random.default_rng(seed)
    dt, window, stride = 0.05, 50, 50

    def sim_oscillator(mode: str) -> np.ndarray:
        n_steps = 1200
        x = np.array([1.0, 0.0])
        traj = np.zeros((n_steps, 2))
        sigma = np.sqrt(2.0 * 0.02 * dt)
        for t in range(n_steps):
            if mode == "translation_drift" and t >= 400:
                offset = np.array([0.08 * (t - 400) * dt, 0.0])
            else:
                offset = np.zeros(2)
            traj[t] = x + offset

            if mode == "oscillatory_blowup" and t >= 400:
                frac = (t - 400) / 800.0
                omega = 2.0 * (1.0 + 3.5 * frac)
                r_target = 1.0 + 2.5 * frac
            else:
                omega, r_target = 2.0, 1.0

            r2 = x[0] ** 2 + x[1] ** 2
            fx = -omega * x[1] + 0.8 * (r_target ** 2 - r2) * x[0]
            fy = omega * x[0] + 0.8 * (r_target ** 2 - r2) * x[1]
            x = x + np.array([fx, fy]) * dt + sigma * rng.standard_normal(2)
        return traj

    cal = [extract_trajectory_features(sim_oscillator("null")[100:], dt=dt, window=window, stride=stride) for _ in range(80)]
    null_f = [extract_trajectory_features(sim_oscillator("null")[100:], dt=dt, window=window, stride=stride) for _ in range(100)]
    trans_f = [extract_trajectory_features(sim_oscillator("translation_drift")[100:], dt=dt, window=window, stride=stride) for _ in range(100)]
    blowup_f = [extract_trajectory_features(sim_oscillator("oscillatory_blowup")[100:], dt=dt, window=window, stride=stride) for _ in range(100)]

    # Straightening negative control: healthy goal-reaching paths with varying initial curvature
    def sim_reaching(straightened: bool = False) -> np.ndarray:
        n_steps = 600
        x = rng.normal(loc=[2.0, 2.0], scale=0.25)
        target = np.zeros(2)
        traj = np.zeros((n_steps, 2))
        sigma = np.sqrt(2.0 * 0.015 * dt)
        curv_gain = 0.15 if straightened else 0.9
        for t in range(n_steps):
            traj[t] = x
            # Linear attraction + decaying swirl (lower swirl = straightened path)
            swirl = np.array([-x[1], x[0]]) * curv_gain * np.exp(-0.5 * t * dt)
            fx = -0.6 * (x - target) + swirl
            x = x + fx * dt + sigma * rng.standard_normal(2)
        return traj

    reach_cal = [extract_trajectory_features(sim_reaching(False), dt=dt, window=window, stride=stride) for _ in range(80)]
    reach_straight = [extract_trajectory_features(sim_reaching(True), dt=dt, window=window, stride=stride) for _ in range(100)]
    mon_reach = InnovationVilleEProcess(alpha=ALPHA, kappa=KAPPA, gamma=GAMMA, feature_keys=UNIFIED_KEYS, whiten=True).fit(reach_cal)
    straight_alarms = sum(int(mon_reach.run_trajectory(f)["alarm_triggered"]) for f in reach_straight)

    return {
        "stress_test_translation_drift": evaluate_suite(
            "Adversarial Stress Test A: Pure Translation Drift", cal, null_f, trans_f
        ),
        "stress_test_oscillatory_blowup": evaluate_suite(
            "Adversarial Stress Test B: High-Frequency Oscillatory Blow-up", cal, null_f, blowup_f
        ),
        "straightening_negative_control": {
            "benchmark": "Negative Control: Healthy Goal-Directed Path Straightening",
            "n_straightened": 100,
            "alpha": ALPHA,
            "false_alarm_rate_on_straightening": round(straight_alarms / 100.0, 4),
            "control_passed": bool((straight_alarms / 100.0) <= ALPHA),
        },
    }


def main():
    fhn_res = run_fhn_unit_test(seed=42)
    nn_res = run_neural_rollout_benchmark(seed=7)
    hd_res = run_high_dim_scaling_test(seed=2026)
    ctrl_res = run_controls_and_stress_tests(seed=99)

    audit = build_audit_record(
        alpha=ALPHA,
        cal_digest_payload=json.dumps({"fhn": fhn_res, "neural": nn_res, "hd": hd_res}, sort_keys=True),
        suite_summaries={
            "fhn_far": fhn_res["unified_whitened"]["null_far"],
            "neural_far": nn_res["unified_whitened"]["null_far"],
            "hd_192_far": hd_res["unified_whitened"]["null_far"],
            "straightening_far": ctrl_res["straightening_negative_control"]["false_alarm_rate_on_straightening"],
        },
    )

    full = {
        "fhn_unit_test": fhn_res,
        "neural_rollout_benchmark": nn_res,
        "high_dim_192_scaling": hd_res,
        "controls_and_stress_tests": ctrl_res,
        "audit_record": audit,
    }

    with open("benchmark_results.json", "w") as f:
        json.dump(full, f, indent=2)

    print(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
