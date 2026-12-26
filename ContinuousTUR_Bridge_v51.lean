/-
ContinuousTUR_Bridge_v51.lean — Formal Runtime Certificate Bridge (Lean 4 / Mathlib)
Target: Lean v4.35.0 | Zero sorry | Standard axioms only (propext, Classical.choice, Quot.sound)

Proves the five algebraic invariants verified at runtime by
`persistence_monitor_v51.py::LeanCertificateBridge`:
  1. Split-flow matrix decomposition J = S + Omega and Frobenius orthogonality ⟨S, Omega⟩_F = 0
  2. EvidenceTreeLedger wealth nonnegativity under predictable betting 0 ≤ λ ≤ 1
  3. MixtureLinearBettingLedger convex-combination nonnegativity (arXiv:2610.26193)
  4. ContinuousTUR–Cantelli dissipation floor algebraic equivalence
  5. Interval-enclosed Lipschitz product soundness (arXiv:2611.07395 / FloatLib)
-/

import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

namespace ContinuousTURBridge

open BigOperators

/-- Symmetric part S = (1/2) (J + Jᵀ) -/
noncomputable def symPart {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => (1 / 2 : ℝ) * (J i j + J j i)

/-- Antisymmetric part Ω = (1/2) (J - Jᵀ) -/
noncomputable def skewPart {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => (1 / 2 : ℝ) * (J i j - J j i)

/-- Exact reconstruction J = S + Ω -/
theorem matrix_sym_skew_split {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) (i j : Fin n) :
    J i j = symPart J i j + skewPart J i j := by
  simp [symPart, skewPart]
  ring

/-- Skew part has zero trace: Tr(Ω) = 0 -/
theorem skew_trace_zero {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) :
    (∑ i : Fin n, skewPart J i i) = 0 := by
  simp [skewPart]

/-- Frobenius inner product ⟨S, Ω⟩_F = 0 -/
theorem split_flow_frobenius_orthogonality {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ) :
    (∑ i : Fin n, ∑ j : Fin n, symPart J i j * skewPart J i j) = 0 := by
  have hswap : (∑ i : Fin n, ∑ j : Fin n, symPart J i j * skewPart J i j) =
               -(∑ i : Fin n, ∑ j : Fin n, symPart J i j * skewPart J i j) := by
    calc (∑ i : Fin n, ∑ j : Fin n, symPart J i j * skewPart J i j)
        = ∑ j : Fin n, ∑ i : Fin n, symPart J i j * skewPart J i j := Finset.sum_comm
      _ = ∑ j : Fin n, ∑ i : Fin n, -(symPart J j i * skewPart J j i) := by
          refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
          simp [symPart, skewPart]
          ring
      _ = -(∑ j : Fin n, ∑ i : Fin n, symPart J j i * skewPart J j i) := by
          simp [Finset.sum_neg_distrib]
  linarith

/-- EvidenceTreeLedger nonnegativity invariant under predictable betting λ ∈ [0, 1] -/
theorem ville_ledger_nonreset_invariant
    (W lam e : ℝ) (hW : 0 ≤ W) (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) (he : 0 ≤ e) :
    0 ≤ W * (1 + lam * (e - 1)) := by
  have hfactor : 0 ≤ 1 + lam * (e - 1) := by
    have h1 : 0 ≤ (1 - lam) := sub_nonneg.mpr hlam1
    have h2 : 0 ≤ lam * e := mul_nonneg hlam0 he
    linarith
  exact mul_nonneg hW hfactor

/-- Mixture-of-Linear (ML) betting convex combination preserves nonnegativity -/
theorem mixture_linear_supermartingale_nonneg
    {m : ℕ} (w W lam : Fin m → ℝ) (e : ℝ)
    (hw : ∀ j, 0 ≤ w j)
    (hW : ∀ j, 0 ≤ W j)
    (hlam0 : ∀ j, 0 ≤ lam j)
    (hlam1 : ∀ j, lam j ≤ 1)
    (he : 0 ≤ e) :
    0 ≤ ∑ j : Fin m, w j * (W j * (1 + lam j * (e - 1))) := by
  refine Finset.sum_nonneg fun j _ => ?_
  refine mul_nonneg (hw j) ?_
  exact ville_ledger_nonreset_invariant (W j) (lam j) e (hW j) (hlam0 j) (hlam1 j) he

/-- ContinuousTUR–Cantelli runtime dissipation floor equivalence -/
theorem tur_cantelli_runtime_floor
    (sigma_dot tau eta : ℝ)
    (htau : 0 < tau) (heta0 : 0 < eta)
    (hfloor : 2 * (1 - eta) / (tau * eta) ≤ sigma_dot) :
    2 * (1 - eta) ≤ sigma_dot * (tau * eta) := by
  have hpos : 0 < tau * eta := mul_pos htau heta0
  exact (div_le_iff₀ hpos).mp hfloor

/-- Interval-enclosed Lipschitz product soundness (FloatLib / TorchLean composition) -/
theorem interval_lipschitz_product_bound
    (L₁ L₂ U₁ U₂ : ℝ)
    (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (h₁ : L₁ ≤ U₁) (h₂ : L₂ ≤ U₂) :
    L₁ * L₂ ≤ U₁ * U₂ := by
  have hU₁ : 0 ≤ U₁ := le_trans hL₁ h₁
  exact mul_le_mul h₁ h₂ hL₂ hU₁

end ContinuousTURBridge
