"""
test_persistence_monitor.py — Unit Tests for persistence-monitor (v3)
Run with: python3 -m unittest test_persistence_monitor.py -v
"""

import unittest
import numpy as np

from persistence_monitor import (
    SubspaceProjector,
    estimate_local_jacobian,
    split_flow_metrics,
    extract_trajectory_features,
    action_conditioned_transition_metrics,
    InnovationVilleEProcess,
    exact_ville_decomposition,
    UNIFIED_KEYS,
)


class TestSplitFlowAndSubspace(unittest.TestCase):
    def test_fhn_analytical_jacobian_split(self):
        J_fhn = np.array([[0.0, 3.0], [-1.0 / 3.0, -0.8 / 3.0]])
        sf = split_flow_metrics(J_fhn)
        expected_vort = np.sqrt(2.0) * 5.0 / 3.0
        self.assertAlmostEqual(sf["vorticity_norm"], expected_vort, places=6)
        self.assertAlmostEqual(sf["divergence"], -0.8 / 3.0, places=6)

    def test_subspace_projector_dimensions_and_orth_norm(self):
        rng = np.random.default_rng(0)
        Q, _ = np.linalg.qr(rng.standard_normal((32, 4)))
        cal = [(rng.standard_normal((100, 4)) @ Q.T) for _ in range(5)]
        proj = SubspaceProjector(max_components=4).fit(cal)
        self.assertEqual(proj.k_, 4)

        on_manifold = rng.standard_normal((50, 4)) @ Q.T
        z_sub, orth_norm = proj.project(on_manifold)
        self.assertEqual(z_sub.shape, (50, 4))
        self.assertLess(float(np.mean(orth_norm)), 0.1)

        feats = extract_trajectory_features(on_manifold, dt=0.05, window=20, stride=20, projector=proj)
        self.assertEqual(len(feats["vorticity"]), 2)
        self.assertIn("orth_norm", feats)
        self.assertIn("mean_shift", feats)

    def test_action_conditioned_metrics(self):
        z_t = np.ones(8)
        z_pred = np.ones(8) * 1.1
        z_true = np.ones(8) * 1.05
        J_z = np.array([[0.0, 1.0], [-1.0, -0.2]])
        J_a = np.eye(2)
        m = action_conditioned_transition_metrics(z_t, z_pred, z_true, J_z, J_a)
        self.assertGreater(m["transition_norm"], 0.0)
        self.assertGreater(m["pred_error"], 0.0)
        self.assertAlmostEqual(m["J_a_cond"], 1.0, places=6)


class TestInnovationVilleEProcess(unittest.TestCase):
    def test_iid_null_ville_identity(self):
        rng = np.random.default_rng(123)
        def make_null():
            n = 15
            return {
                "step_idx": np.arange(1, n + 1) * 20,
                **{k: rng.standard_normal(n) for k in UNIFIED_KEYS},
            }
        cal = [make_null() for _ in range(60)]
        nulls = [make_null() for _ in range(120)]
        mon = InnovationVilleEProcess(alpha=0.05, kappa=0.5, gamma=0.5, whiten=True).fit(cal)
        M_paths = np.vstack([mon.run_trajectory(f)["M"] for f in nulls])
        ville = exact_ville_decomposition(M_paths, b=20.0)
        self.assertTrue(ville["ville_bound_satisfied"])
        self.assertTrue(ville["D_bN_nonnegative"])


if __name__ == "__main__":
    unittest.main()
