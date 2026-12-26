"""
test_persistence_monitor_v60.py — Unit & Integration Tests for persistence-monitor v0.6.0
"""

import unittest
import numpy as np
import torch
import torch.nn as nn

from persistence_monitor import (
    SubspaceProjector,
    split_flow_metrics,
    extract_trajectory_features,
    DualRepresentationDiagnostician,
    DUAL_REP_KEYS,
    EvidenceTreeLedger,
    MixtureLinearBettingLedger,
    EDOBettingLedger,
    MartingaleSafeVilleEProcess,
    AdaptiveConformalDeadline,
    GradientFreeHJReachability,
    LeanCertificateBridge,
    export_torchlean_certificate,
    exact_ville_decomposition,
    UNIFIED_KEYS,
)


class TestV60Monitor(unittest.TestCase):
    def test_fhn_analytical_jacobian_and_lean_bridge(self):
        J_fhn = np.array([[0.0, 3.0], [-1.0 / 3.0, -0.8 / 3.0]])
        sf = split_flow_metrics(J_fhn)
        self.assertAlmostEqual(sf["vorticity_norm"], np.sqrt(2.0) * 5.0 / 3.0, places=6)
        self.assertAlmostEqual(sf["divergence"], -0.8 / 3.0, places=6)
        cert = LeanCertificateBridge.verify_split_flow(J_fhn)
        self.assertTrue(cert["passed"])
        self.assertLess(cert["frobenius_orthogonality_err"], 1e-12)

    def test_all_three_ledgers_including_edo(self):
        for ledger in (
            EvidenceTreeLedger(threshold=20.0, lam_init=0.5),
            MixtureLinearBettingLedger(threshold=20.0),
            EDOBettingLedger(threshold=20.0, horizon_hint=13),
        ):
            w1 = ledger.step(1, 0.5)
            self.assertLess(w1, 1.0)
            w2 = ledger.step(2, 300.0)
            self.assertGreaterEqual(w2, 20.0)
            self.assertEqual(ledger.stopped_step, 2)

    def test_overlapping_window_ville_identity_all_modes(self):
        rng = np.random.default_rng(2026)

        def make_null_traj():
            T = 128
            z = np.zeros((T, 24))
            for t in range(1, T):
                z[t] = 0.85 * z[t - 1] + 0.35 * rng.standard_normal(24)
            return z

        cal = [extract_trajectory_features(make_null_traj(), dt=1.0, window=16, stride=4) for _ in range(50)]
        nulls = [extract_trajectory_features(make_null_traj(), dt=1.0, window=16, stride=4) for _ in range(60)]
        for mode in ("ons", "mixture_linear", "edo"):
            mon = MartingaleSafeVilleEProcess(
                alpha=0.05, feature_keys=UNIFIED_KEYS, betting_mode=mode, score_mode="topk"
            ).fit(cal)
            M_paths = np.vstack([mon.run_trajectory(f)["M"] for f in nulls])
            ville = exact_ville_decomposition(M_paths, b=20.0)
            cert = LeanCertificateBridge.verify_ville_identity(ville)
            self.assertTrue(cert["passed"], f"Mode {mode} failed Ville identity: {ville}")
            self.assertTrue(ville["ville_bound_satisfied"])
            self.assertTrue(ville["D_bN_nonnegative"])

    def test_dual_representation_diagnosis_and_belief_recovery(self):
        rng = np.random.default_rng(7)
        d, k, da, T = 192, 12, 10, 64
        Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
        A_z = -0.15 * np.eye(k)
        B_a = rng.standard_normal((k, da)) * 0.35

        def sim_pair(invert_pred=False):
            z_enc = np.zeros((T, k))
            z_pred = np.zeros((T, k))
            a = rng.standard_normal((T - 1, da)) * 0.4
            for t in range(T - 1):
                z_enc[t + 1] = z_enc[t] + (A_z @ z_enc[t] + B_a @ a[t]) + 0.03 * rng.standard_normal(k)
                B_pred = -B_a if invert_pred else B_a
                z_pred[t + 1] = z_enc[t] + (A_z @ z_enc[t] + B_pred @ a[t]) + 0.03 * rng.standard_normal(k)
            return z_enc @ Q.T, a, z_pred @ Q.T

        cal_triples = [sim_pair(False) for _ in range(30)]
        cal_z, cal_a, cal_zp = zip(*cal_triples)
        proj = SubspaceProjector(max_components=k).fit(cal_z)
        diag = DualRepresentationDiagnostician(proj).fit(cal_z, cal_a)

        cal_f = [diag.extract_features(z, a, zp, window=16, stride=4) for z, a, zp in cal_triples]
        null_f = [diag.extract_features(*sim_pair(False), window=16, stride=4) for _ in range(25)]
        ood_f = [diag.extract_features(*sim_pair(True), window=16, stride=4) for _ in range(25)]

        for key in DUAL_REP_KEYS:
            self.assertIn(key, null_f[0])

        self.assertGreater(
            np.mean([np.mean(f["enc_pred_l2"]) for f in ood_f]),
            np.mean([np.mean(f["enc_pred_l2"]) for f in null_f]),
        )

        # In single-stream inverted dynamics, belief_ll_ratio identifies 'inverted'
        z_inv, a_inv, _ = sim_pair(False)
        f_inv_stream = diag.extract_features(z_inv, -a_inv, None, window=16, stride=4)
        self.assertEqual(diag.HYPOTHESIS_NAMES[int(f_inv_stream["best_hypothesis_idx"][0])], "inverted")
        self.assertGreater(np.mean(f_inv_stream["belief_ll_ratio"]), np.mean(null_f[0]["belief_ll_ratio"]))

        mon = MartingaleSafeVilleEProcess(
            alpha=0.05, feature_keys=DUAL_REP_KEYS, betting_mode="edo", score_mode="topk"
        ).fit(cal_f)
        null_alarms = sum(int(mon.run_trajectory(f)["alarm_triggered"]) for f in null_f)
        ood_alarms = sum(int(mon.run_trajectory(f)["alarm_triggered"]) for f in ood_f)
        self.assertLessEqual(null_alarms / len(null_f), 0.05)
        self.assertGreaterEqual(ood_alarms / len(ood_f), 0.80)

    def test_tur_cantelli_bridge_and_interval_torchlean_export(self):
        rng = np.random.default_rng(42)
        currents = 2.0 + 0.5 * rng.standard_normal(500)
        cert = LeanCertificateBridge.verify_tur_cantelli_floor(currents, sigma_dot=5.0, tau=10.0, eta=0.1)
        self.assertTrue(cert["passed"])

        mlp = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 4))
        tl_cert = export_torchlean_certificate(mlp, input_dim=4)
        self.assertEqual(tl_cert["schema"], "torchlean-interval-lipschitz-cert.v2")
        self.assertGreaterEqual(
            tl_cert["global_lipschitz_interval_upper"],
            tl_cert["global_lipschitz_upper_bound"],
        )


if __name__ == "__main__":
    unittest.main()
