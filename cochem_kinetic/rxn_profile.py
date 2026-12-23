"""
CoChem-KINETIC Reaction-Profile Engine (`cochem-kinetic rxn-profile`)
---------------------------------------------------------------------
End-to-end charge-aware reaction-profile engine supporting both:
  - 5-stationary-point stepwise pathways (R -> TS1 -> Int_tet -> TS2 -> P), with
    either an explicit Int_tet.xyz or an auto-discovered midpoint intermediate.
  - 3-stationary-point elementary pathways (R -> TS -> P) from 2-endpoint student
    folders containing only reactant.xyz + product.xyz (or R.xyz + P.xyz).

Stages:
  1. Strict stoichiometry, atom-ordering, charge, spin, and clash validation.
  2. Charge-aware AIMNet2 (`aimnet`, Q = -1, 0, +1; H,C,N,O,F,S) geometry optimization,
     midpoint intermediate discovery (for 2-endpoint inputs), 11-image ASE Climbing-Image
     NEB (IDPP interpolation), and saddle-point polish (Sella internal-coordinate
     optimizer if installed, or Eckart-projected Partitioned Rational Function
     Optimization [P-RFO] eigenvector-following).
  3. Central-difference mass-weighted Eckart-projected Hessian analysis verifying
     N_imag == 0 on minima and N_imag == 1 on transition states, plus RRHO and
     Grimme qRRHO thermochemistry.
  4. Bidirectional mass-weighted IRC connectivity verification (IRCTracerEngine)
     confirming < 0.15 A heavy-atom RMSD and identical covalent bond graphs.
  5. PySCF / GPU4PySCF Method Matrix v4 DF-wB97M-V/def2-TZVPP (or def2-TZVPPD for
     anions; native nonlocal VV10, no Grimme D3/D4) + PCM/ddCOSMO single-point energies,
     wall-clock timing telemetry, CSV/Markdown tables, and SHA-256 manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from cochem_kinetic.chem312_specs import (
    ELEMENTARY_STATIONARY_STATES,
    STATIONARY_STATES,
    check_nuclear_clash,
    formula_from_symbols,
    masses_from_symbols,
    read_xyz,
    resolve_solvent_eps,
    validate_stationary_stoichiometry,
    write_multi_xyz,
    write_xyz,
)
from cochem_kinetic.math.thermodynamics import grimes_qrrho_entropy
from kinetic_core.irc_tracer import (
    IRCTracerEngine,
    build_connectivity_graph,
    heavy_atom_kabsch_hungarian_rmsd,
    heavy_atom_rmsd,
    kabsch_rmsd,
)
from kinetic_core.thermo import apply_implicit_solvation_correction

logger = logging.getLogger("CoChem_KINETIC_RxnProfile")

# Exact CODATA 2018 physical constants
HARTREE_TO_KCAL: float = 627.5094740631
HARTREE_TO_EV: float = 27.211386245988
EV_TO_KCAL: float = 23.06054783061903
EV_TO_HARTREE: float = 1.0 / HARTREE_TO_EV
KCAL_TO_HARTREE: float = 1.0 / HARTREE_TO_KCAL
ANG_TO_M: float = 1.0e-10
AMU_TO_KG: float = 1.66053906660e-27
EV_TO_J: float = 1.602176634e-19
PLANCK_H: float = 6.62607015e-34
KB_J_K: float = 1.380649e-23
AVOGADRO: float = 6.02214076e23
SPEED_OF_LIGHT_CM_S: float = 2.99792458e10
R_KCAL_MOL_K: float = 1.98720425864083e-3
R_J_MOL_K: float = 8.31446261815324
R_L_ATM_MOL_K: float = R_J_MOL_K / 101.325
CM1_TO_KCAL: float = (PLANCK_H * SPEED_OF_LIGHT_CM_S * AVOGADRO) / 4184.0
CM1_TO_HARTREE: float = CM1_TO_KCAL / HARTREE_TO_KCAL

VALID_STANDARD_STATES: frozenset[str] = frozenset({"1atm_gas", "1M_solution"})
GEOMETRY_PHASE_CAVEAT: str = (
    "gas-phase MLFF geometries + C-PCM SP teaching approximation; "
    "publication kinetics require implicit-solvent TS/IRC re-optimization"
)
OPEN_SHELL_QUALIFIED_AIMNET_MODELS: frozenset[str] = frozenset({"aimnet2_nse", "aimnet2-nse"})

# Eigenvalue conversion from eV / (amu * A^2) to (cm^-1)^2:
# omega^2 (s^-2) = lambda * (eV->J) / (amu->kg * A^2->m^2)
# nu_cm1 = sqrt(omega^2) / (2 * pi * c_cm_s)
EIG_EV_AMU_A2_TO_CM1_SQ: float = (
    EV_TO_J / (AMU_TO_KG * (ANG_TO_M**2))
) / ((2.0 * math.pi * SPEED_OF_LIGHT_CM_S) ** 2)


def sha256_file(path: Path) -> str:
    """Computes SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


STATE_FILENAME_ALIASES: dict[str, tuple[str, ...]] = {
    "R": ("R.xyz", "reactant.xyz", "Reactant.xyz"),
    "P": ("P.xyz", "product.xyz", "Product.xyz"),
    "Int_tet": ("Int_tet.xyz", "intermediate.xyz", "int_tet.xyz"),
    "TS1": ("TS1.xyz", "ts1.xyz", "TS1_guess.xyz", "ts1_guess.xyz"),
    "TS2": ("TS2.xyz", "ts2.xyz", "TS2_guess.xyz", "ts2_guess.xyz"),
    "TS": ("TS.xyz", "ts.xyz", "TS_guess.xyz", "ts_guess.xyz"),
}

ALL_CANDIDATE_STATES: tuple[str, ...] = ("R", "TS1", "Int_tet", "TS2", "TS", "P")


def resolve_state_xyz_path(input_dir: str | Path, state: str) -> Path | None:
    """Resolves a canonical state name (e.g. 'R', 'P', 'Int_tet') to an existing XYZ file."""
    base = Path(input_dir)
    candidates = STATE_FILENAME_ALIASES.get(state, (f"{state}.xyz",))
    for fname in candidates:
        p = base / fname
        if p.is_file():
            return p
    return None


def load_reaction_inputs(
    input_dir: str | Path,
    required_states: tuple[str, ...] = ("R", "P"),
    candidate_states: tuple[str, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Loads reaction XYZ geometries from `input_dir`, accepting both canonical names
    (`R.xyz`, `P.xyz`, `Int_tet.xyz`, `TS1.xyz`, `TS2.xyz`, `TS.xyz`) and student
    2-endpoint aliases (`reactant.xyz`, `product.xyz`).
    """
    base = Path(input_dir)
    loaded: dict[str, dict[str, Any]] = {}
    search_order: list[str] = list(
        candidate_states if candidate_states is not None else ALL_CANDIDATE_STATES
    )
    for st in required_states:
        if st not in search_order:
            search_order.append(st)

    for st in search_order:
        p = resolve_state_xyz_path(base, st)
        if p is not None:
            syms, coords, comment = read_xyz(p)
            loaded[st] = {
                "symbols": syms,
                "coords": coords,
                "comment": comment,
                "source": str(p),
                "source_filename": p.name,
            }
        elif st in required_states:
            aliases = STATE_FILENAME_ALIASES.get(st, (f"{st}.xyz",))
            alias_str = " or ".join(repr(a) for a in aliases)
            raise FileNotFoundError(
                f"Required input XYZ for state '{st}' ({alias_str}) not found in {base}."
            )
    return loaded


def detect_input_mode(loaded: dict[str, Any]) -> str:
    """
    Classifies loaded input geometries:
      - '5pt_explicit' when 'Int_tet' is present alongside endpoints.
      - '2pt_auto' when 'R' and 'P' are present without 'Int_tet'.
      - 'custom' otherwise (e.g. single monomer).
    """
    if "Int_tet" in loaded:
        return "5pt_explicit"
    if "R" in loaded and "P" in loaded:
        return "2pt_auto"
    return "custom"


def kabsch_align(coords: np.ndarray, ref_coords: np.ndarray) -> np.ndarray:
    """Rigidly rotates and translates `coords` onto `ref_coords` via proper Kabsch alignment."""
    a0 = np.asarray(ref_coords, dtype=np.float64)
    b0 = np.asarray(coords, dtype=np.float64)
    a_mean = np.mean(a0, axis=0)
    b_mean = np.mean(b0, axis=0)
    cov = (b0 - b_mean).T @ (a0 - a_mean)
    u_mat, _, vt_mat = np.linalg.svd(cov)
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot = vt_mat.T @ u_mat.T
    return (b0 - b_mean) @ rot.T + a_mean


def _min_interatomic_distance(coords: np.ndarray) -> float:
    """Returns minimum pairwise interatomic distance in Angstrom."""
    c = np.asarray(coords, dtype=np.float64)
    n = len(c)
    if n < 2:
        return float("inf")
    min_d = float("inf")
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(c[i] - c[j]))
            if d < min_d:
                min_d = d
    return min_d


# =============================================================================
# 1. Eckart Projection, Harmonic Frequencies & RRHO / Grimme qRRHO Thermo
# =============================================================================


def build_eckart_projector(coords: np.ndarray, masses: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Constructs orthogonal projector P (3N x 3N) in mass-weighted coordinates that
    removes rigid-body translation (3 modes) and rotation (3 modes, or 2 if linear).

    Returns:
        (projector_matrix, n_tr_modes)
    """
    c = np.asarray(coords, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    n_atoms = len(m)
    sqrt_m = np.sqrt(m)
    com = np.sum(c * m[:, np.newaxis], axis=0) / np.sum(m)
    r = c - com[np.newaxis, :]

    basis_vecs: list[np.ndarray] = []
    # 3 translational vectors in mass-weighted coordinates
    for axis in range(3):
        v = np.zeros((n_atoms, 3), dtype=np.float64)
        v[:, axis] = sqrt_m
        basis_vecs.append(v.reshape(-1))

    # 3 rotational vectors in mass-weighted coordinates: sqrt(m_i) * (e_axis x r_i)
    eye3 = np.eye(3, dtype=np.float64)
    for axis in range(3):
        cross = np.cross(eye3[axis][np.newaxis, :], r)
        v = cross * sqrt_m[:, np.newaxis]
        vec = v.reshape(-1)
        if np.linalg.norm(vec) > 1e-8:
            basis_vecs.append(vec)

    # Orthonormalize with Gram-Schmidt / SVD
    mat = np.column_stack(basis_vecs)
    u_mat, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
    keep = s_vals > 1e-6 * np.max(s_vals)
    q_tr = u_mat[:, keep]
    n_tr = int(q_tr.shape[1])
    projector = np.eye(3 * n_atoms, dtype=np.float64) - q_tr @ q_tr.T
    return projector, n_tr


def diagonalize_hessian_eckart(
    hessian_ev_a2: np.ndarray,
    coords: np.ndarray,
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Projects translational and rotational degrees of freedom from a Cartesian
    Hessian (eV / A^2) in mass-weighted coordinates and diagonalizes it.

    Returns:
        (freqs_cm1, cart_normal_modes, eigenvalues_ev_amu_a2)
        where freqs_cm1 has length (3N - n_tr), negative values denote imaginary
        frequencies, and cart_normal_modes has shape (n_vib, N, 3) (normalized).
    """
    n_atoms = len(masses)
    m = np.asarray(masses, dtype=np.float64)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(m), 3)

    h_sym = 0.5 * (hessian_ev_a2 + hessian_ev_a2.T)
    h_mw = (inv_sqrt_m[:, np.newaxis] * h_sym) * inv_sqrt_m[np.newaxis, :]

    projector, n_tr = build_eckart_projector(coords, m)
    h_proj = projector @ h_mw @ projector
    h_proj = 0.5 * (h_proj + h_proj.T)

    evals, evecs = np.linalg.eigh(h_proj)

    # Identify and drop the n_tr projected zero modes (those lying in the TR subspace)
    tr_proj = np.eye(3 * n_atoms) - projector
    tr_overlaps = np.array([float(evecs[:, k].T @ tr_proj @ evecs[:, k]) for k in range(3 * n_atoms)])
    tr_indices = set(np.argsort(tr_overlaps)[-n_tr:].tolist())
    vib_indices = [k for k in range(3 * n_atoms) if k not in tr_indices]

    vib_evals = evals[vib_indices]
    vib_evecs_mw = evecs[:, vib_indices]

    # Sort ascending by eigenvalue (most negative / imaginary first)
    order = np.argsort(vib_evals)
    vib_evals = vib_evals[order]
    vib_evecs_mw = vib_evecs_mw[:, order]

    freqs_cm1 = np.sign(vib_evals) * np.sqrt(np.abs(vib_evals) * EIG_EV_AMU_A2_TO_CM1_SQ)

    cart_modes = np.zeros((len(vib_evals), n_atoms, 3), dtype=np.float64)
    for k in range(len(vib_evals)):
        v_cart = (vib_evecs_mw[:, k] * inv_sqrt_m).reshape(n_atoms, 3)
        norm = float(np.linalg.norm(v_cart))
        if norm > 1e-12:
            v_cart /= norm
        cart_modes[k] = v_cart

    return freqs_cm1, cart_modes, vib_evals


def analyze_mode_bond_activity(
    symbols: list[str],
    coords: np.ndarray,
    mode_cart: np.ndarray,
    max_pair_dist_ang: float = 4.2,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """
    Computes the signed bond-length change derivative (d r_ij / dq) for atom pairs
    along a normalized Cartesian normal mode vector (e.g., TS imaginary mode).
    """
    c = np.asarray(coords, dtype=np.float64)
    v = np.asarray(mode_cart, dtype=np.float64)
    n_atoms = len(symbols)
    pairs: list[dict[str, Any]] = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            vec = c[j] - c[i]
            dist = float(np.linalg.norm(vec))
            if dist < 1e-6 or dist > max_pair_dist_ang:
                continue
            unit = vec / dist
            dr = float(np.dot(v[j] - v[i], unit))
            pairs.append(
                {
                    "atoms": [i, j],
                    "label": f"{symbols[i]}{i}-{symbols[j]}{j}",
                    "elements": sorted([symbols[i], symbols[j]]),
                    "distance_ang": round(dist, 4),
                    "mode_stretch_component": round(dr, 5),
                    "abs_stretch": abs(dr),
                }
            )
    pairs.sort(key=lambda item: item["abs_stretch"], reverse=True)
    return pairs[:top_k]


G3_TIER1_IMAG_FREQ_CM1: float = 80.0
G3_TIER2_IMAG_FREQ_CM1: float = 50.0
ACTIVE_BOND_MIN_DISPLACEMENT_ANG: float = 0.15
_HYDROGEN_LABELS: frozenset[str] = frozenset({"H", "D"})


def verify_active_bond_displacement(
    symbols: list[str],
    *,
    ts_coords: np.ndarray | None = None,
    imag_mode_cart: np.ndarray | None = None,
    endpoint_a_coords: np.ndarray | None = None,
    endpoint_b_coords: np.ndarray | None = None,
    min_displacement_ang: float = ACTIVE_BOND_MIN_DISPLACEMENT_ANG,
    heavy_bond_proximity_ang: float = 2.6,
    xh_bond_proximity_ang: float = 1.65,
    mode_step_ang: float = 0.5,
) -> dict[str, Any]:
    """
    Verifies whether a transition state involves a genuine reactive bond change
    (e.g., C-N, C-O, C-C bond formation/cleavage, or X-H proton transfer with
    atom-pair bond-length displacement >= `min_displacement_ang`, default 0.15 A)
    rather than a methyl rotor or conformational dihedral twist.

    Uses IRC / stationary-point endpoints (`endpoint_a_coords`, `endpoint_b_coords`)
    and/or the normalized Cartesian imaginary eigenvector (`imag_mode_cart`) at
    `ts_coords`. Purely torsional/methyl-rotor motions preserve covalent bond
    lengths (`delta r_ij ~ 0`) and yield `verified=False`.
    """
    n_atoms = len(symbols)
    norm_syms = [str(s).strip() for s in symbols]
    has_endpoints = endpoint_a_coords is not None and endpoint_b_coords is not None
    has_mode = ts_coords is not None and imag_mode_cart is not None

    if not has_endpoints and not has_mode:
        return {
            "verified": False,
            "min_displacement_ang": float(min_displacement_ang),
            "max_reactive_bond_delta_ang": 0.0,
            "active_pair": None,
            "active_pair_label": None,
            "active_pair_elements": None,
            "active_pair_mode_stretch": None,
            "source": "none",
            "reason": "Neither IRC/reference endpoints nor imaginary mode vector provided.",
        }

    c_a = np.asarray(endpoint_a_coords, dtype=np.float64) if has_endpoints else None
    c_b = np.asarray(endpoint_b_coords, dtype=np.float64) if has_endpoints else None
    c_ts = np.asarray(ts_coords, dtype=np.float64) if ts_coords is not None else None
    v_mode = np.asarray(imag_mode_cart, dtype=np.float64) if imag_mode_cart is not None else None
    if v_mode is not None:
        v_norm = float(np.linalg.norm(v_mode))
        if v_norm > 1e-12:
            v_mode = v_mode / v_norm
        else:
            v_mode = None
            has_mode = False

    best_cand: dict[str, Any] | None = None
    for i in range(n_atoms):
        si = norm_syms[i]
        i_is_h = si in _HYDROGEN_LABELS
        for j in range(i + 1, n_atoms):
            sj = norm_syms[j]
            j_is_h = sj in _HYDROGEN_LABELS
            # Skip H-H nonbonded spectator contacts unless clearly forming H2 (< 1.2 A)
            if i_is_h and j_is_h:
                prox_limit = 1.2
            elif i_is_h or j_is_h:
                # Proton transfer X-H forming/breaking bond
                prox_limit = xh_bond_proximity_ang
            else:
                # Heavy-heavy reactive bond (C-N, C-O, C-C, C-F, C-S, etc.)
                prox_limit = heavy_bond_proximity_ang

            endpoint_delta: float | None = None
            min_pair_dist: float | None = None
            if has_endpoints and c_a is not None and c_b is not None:
                d_a = float(np.linalg.norm(c_a[j] - c_a[i]))
                d_b = float(np.linalg.norm(c_b[j] - c_b[i]))
                min_pair_dist = min(d_a, d_b)
                if min_pair_dist > prox_limit:
                    continue
                endpoint_delta = abs(d_b - d_a)

            mode_stretch: float | None = None
            mode_delta: float | None = None
            if has_mode and c_ts is not None and v_mode is not None:
                vec_ts = c_ts[j] - c_ts[i]
                d_ts = float(np.linalg.norm(vec_ts))
                if not has_endpoints:
                    ts_prox = prox_limit + 0.35
                    if d_ts < 1e-6 or d_ts > ts_prox:
                        continue
                    min_pair_dist = d_ts
                if d_ts > 1e-6:
                    unit = vec_ts / d_ts
                    mode_stretch = abs(float(np.dot(v_mode[j] - v_mode[i], unit)))
                    d_plus = float(np.linalg.norm((c_ts[j] + mode_step_ang * v_mode[j]) - (c_ts[i] + mode_step_ang * v_mode[i])))
                    d_minus = float(np.linalg.norm((c_ts[j] - mode_step_ang * v_mode[j]) - (c_ts[i] - mode_step_ang * v_mode[i])))
                    mode_delta = abs(d_plus - d_minus)

            # Determine effective reactive bond displacement and verification
            if has_endpoints and endpoint_delta is not None:
                eff_delta = endpoint_delta
                # If imaginary mode is also provided, require non-trivial bond stretch projection
                # along the imaginary mode (>= 0.10) OR large endpoint bond cleavage/formation (>= 0.30 A)
                # so pure rotors with small numerical noise cannot pass.
                mode_consistent = (
                    (mode_stretch is None)
                    or (mode_stretch >= 0.10)
                    or (mode_delta is not None and mode_delta >= min_displacement_ang)
                )
                pair_ok = bool(eff_delta >= min_displacement_ang and mode_consistent)
                source = "irc_endpoints_and_imag_mode" if has_mode else "irc_endpoints"
            elif mode_delta is not None and mode_stretch is not None:
                eff_delta = mode_delta
                pair_ok = bool(mode_delta >= min_displacement_ang and mode_stretch >= min_displacement_ang)
                source = "imag_mode_vector"
            else:
                continue

            cand = {
                "verified": pair_ok,
                "delta_ang": float(eff_delta),
                "mode_stretch": float(mode_stretch) if mode_stretch is not None else None,
                "min_pair_dist_ang": float(min_pair_dist) if min_pair_dist is not None else None,
                "atoms": [i, j],
                "label": f"{si}{i}-{sj}{j}",
                "elements": sorted([si, sj]),
                "source": source,
            }
            if best_cand is None or (
                (cand["verified"] and not best_cand["verified"])
                or (cand["verified"] == best_cand["verified"] and cand["delta_ang"] > best_cand["delta_ang"])
            ):
                best_cand = cand

    if best_cand is None:
        return {
            "verified": False,
            "min_displacement_ang": float(min_displacement_ang),
            "max_reactive_bond_delta_ang": 0.0,
            "active_pair": None,
            "active_pair_label": None,
            "active_pair_elements": None,
            "active_pair_mode_stretch": None,
            "source": "irc_endpoints_and_imag_mode" if (has_endpoints and has_mode) else ("irc_endpoints" if has_endpoints else "imag_mode_vector"),
            "reason": f"No reactive atom pair within bonding proximity showed >= {min_displacement_ang:.2f} A displacement.",
        }

    if best_cand["verified"]:
        reason = (
            f"Verified reactive bond displacement on {best_cand['label']} "
            f"(delta_r={best_cand['delta_ang']:.3f} A >= {min_displacement_ang:.2f} A, source={best_cand['source']})."
        )
    else:
        reason = (
            f"Max reactive bond displacement {best_cand['label']} delta_r={best_cand['delta_ang']:.3f} A "
            f"(mode_stretch={best_cand['mode_stretch']}) did not meet reactive threshold >= {min_displacement_ang:.2f} A."
        )

    return {
        "verified": bool(best_cand["verified"]),
        "min_displacement_ang": float(min_displacement_ang),
        "max_reactive_bond_delta_ang": round(float(best_cand["delta_ang"]), 5),
        "active_pair": best_cand["atoms"],
        "active_pair_label": best_cand["label"],
        "active_pair_elements": best_cand["elements"],
        "active_pair_mode_stretch": round(float(best_cand["mode_stretch"]), 5) if best_cand["mode_stretch"] is not None else None,
        "source": best_cand["source"],
        "reason": reason,
    }


def evaluate_tiered_g3_saddle(
    *,
    n_imag: int | None,
    imag_freq_cm1: float | None,
    gradient_converged: bool = True,
    geometry_valid: bool = True,
    irc_connected_strict: bool | None = None,
    active_bond_displacement_verified: bool | None = None,
    tier1_threshold_cm1: float = G3_TIER1_IMAG_FREQ_CM1,
    tier2_threshold_cm1: float = G3_TIER2_IMAG_FREQ_CM1,
) -> dict[str, Any]:
    """
    Locked Owner Decision 1a — Deterministic Tiered G3 Saddle Gate (`UX-59`):

      - PASS (Tier 1) if `n_imag == 1` AND `abs(nu_imag) >= 80.0` cm^-1
        (with `gradient_converged == True` and `geometry_valid == True`), OR
      - PASS (Tier 2) if `n_imag == 1` AND `50.0 <= abs(nu_imag) < 80.0` cm^-1
        AND `gradient_converged == True` AND `geometry_valid == True`
        AND `irc_connected_strict == True`
        AND `active_bond_displacement_verified == True`.
      - FAIL closed otherwise (`ts_saddle_valid: False`, emitting explicit `g3_gate_reason`).
    """
    valid_n_imag = isinstance(n_imag, int) and not isinstance(n_imag, bool)
    n_imag_int = int(n_imag) if valid_n_imag else -1
    freq_valid = (
        imag_freq_cm1 is not None
        and not isinstance(imag_freq_cm1, bool)
        and isinstance(imag_freq_cm1, (int, float))
        and math.isfinite(float(imag_freq_cm1))
    )
    freq_val = float(imag_freq_cm1) if freq_valid else None
    abs_nu = abs(freq_val) if freq_val is not None else None

    def _result(valid: bool, tier: str, status: str, reason: str) -> dict[str, Any]:
        return {
            "ts_saddle_valid": bool(valid),
            "g3_tier": tier,
            "status": status,
            "g3_gate_reason": reason,
            "n_imag": n_imag_int,
            "imag_freq_cm1": freq_val,
            "abs_imag_freq_cm1": round(abs_nu, 4) if abs_nu is not None else None,
            "gradient_converged": bool(gradient_converged),
            "geometry_valid": bool(geometry_valid),
            "is_first_order_saddle": bool(valid),
            "irc_connected_strict": irc_connected_strict,
            "active_bond_displacement_verified": active_bond_displacement_verified,
            "tier1_threshold_cm1": float(tier1_threshold_cm1),
            "tier2_threshold_cm1": float(tier2_threshold_cm1),
        }

    if not geometry_valid:
        return _result(
            False,
            "FAIL_UNPHYSICAL_GEOMETRY",
            "FAILED_UNPHYSICAL_GEOMETRY",
            "FAIL: Unphysical nuclear clash detected on transition-state geometry.",
        )

    if not gradient_converged:
        return _result(
            False,
            "FAIL_GRADIENT_NOT_CONVERGED",
            "FAILED_SADDLE_CONVERGENCE",
            "FAIL: Saddle-point gradient did not meet fmax convergence tolerance.",
        )

    if not valid_n_imag or n_imag_int != 1:
        return _result(
            False,
            "FAIL_N_IMAG_NOT_ONE",
            "FAILED_SADDLE_CONVERGENCE",
            f"FAIL: Eckart-projected Hessian found N_imag={n_imag} (expected exactly 1).",
        )

    if abs_nu is None:
        return _result(
            False,
            "FAIL_MISSING_IMAG_FREQ",
            "FAILED_SADDLE_CONVERGENCE",
            "FAIL: Missing finite imaginary frequency cm^-1 for first-order saddle.",
        )

    if abs_nu >= float(tier1_threshold_cm1):
        return _result(
            True,
            "TIER1_STRONG_SADDLE",
            "CONVERGED_FIRST_ORDER_SADDLE",
            f"PASS (Tier 1): N_imag=1, |nu_imag|={abs_nu:.2f} cm^-1 >= {tier1_threshold_cm1:.1f} cm^-1 with converged gradient.",
        )

    if abs_nu >= float(tier2_threshold_cm1):
        if irc_connected_strict is True and active_bond_displacement_verified is True:
            return _result(
                True,
                "TIER2_VERIFIED_SOFT_SADDLE",
                "CONVERGED_FIRST_ORDER_SADDLE",
                (
                    f"PASS (Tier 2): N_imag=1, {tier2_threshold_cm1:.1f} <= |nu_imag|={abs_nu:.2f} < "
                    f"{tier1_threshold_cm1:.1f} cm^-1 verified by irc_connected_strict=True and "
                    "active_bond_displacement_verified=True."
                ),
            )
        missing: list[str] = []
        if irc_connected_strict is not True:
            missing.append(f"irc_connected_strict={irc_connected_strict!r} (required True)")
        if active_bond_displacement_verified is not True:
            missing.append(
                f"active_bond_displacement_verified={active_bond_displacement_verified!r} (required True)"
            )
        return _result(
            False,
            "FAIL_TIER2_UNVERIFIED",
            "FAILED_SADDLE_CONVERGENCE",
            (
                f"FAIL (Tier 2 unverified): {tier2_threshold_cm1:.1f} <= |nu_imag|={abs_nu:.2f} < "
                f"{tier1_threshold_cm1:.1f} cm^-1 failed verification: {'; '.join(missing)}."
            ),
        )

    return _result(
        False,
        "FAIL_IMAG_FREQ_BELOW_TIER2",
        "FAILED_SADDLE_CONVERGENCE",
        (
            f"FAIL (Below Tier 2 floor): |nu_imag|={abs_nu:.2f} cm^-1 < {tier2_threshold_cm1:.1f} cm^-1 "
            "(likely conformational/rotor twist rather than a reactive transition state)."
        ),
    )


def compute_standard_state_shift_kcal(
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    delta_n: float = 1.0,
) -> float:
    """
    Computes the exact temperature-dependent 1 atm -> 1 M standard-state free-energy
    shift in kcal/mol:

        Delta G_ss = delta_n * R * T * ln(R_L_atm * T / P)

    At T = 298.15 K and P = 1.0 atm, this equals +1.8944 kcal/mol per species
    (delta_n = +1), or delta_n * 1.8944 kcal/mol for a reaction step with molecularity
    change delta_n (e.g., delta_n = -1 for bimolecular association A + B -> TS).
    """
    if not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be a finite strictly positive float, got {temp_k!r}.")
    if not math.isfinite(pressure_atm) or pressure_atm <= 0.0:
        raise ValueError(f"pressure_atm must be a finite strictly positive float, got {pressure_atm!r}.")
    if not math.isfinite(delta_n):
        raise ValueError(f"delta_n must be finite, got {delta_n!r}.")
    return float(delta_n * R_KCAL_MOL_K * temp_k * math.log((R_L_ATM_MOL_K * temp_k) / pressure_atm))


def resolve_standard_state(
    standard_state: str | None = None,
    phase_mode: str = "gas",
) -> tuple[str, str]:
    """
    Resolves `(phase_mode, standard_state)` where `standard_state` is strictly
    `"1M_solution"` or `"1atm_gas"`.

    When `standard_state` is None or `"auto"`, selects `"1M_solution"` whenever
    `phase_mode != "gas"` and `"1atm_gas"` for gas-phase calculations.
    """
    eff_phase = str(phase_mode or "gas").strip().lower()
    if eff_phase in {"vacuum", "gas"}:
        eff_phase = "gas"

    if standard_state is None or str(standard_state).strip().lower() in {"", "auto"}:
        eff_ss = "1M_solution" if eff_phase != "gas" else "1atm_gas"
        return eff_phase, eff_ss

    raw_ss = str(standard_state).strip()
    norm_map = {
        "1m_solution": "1M_solution",
        "1atm_gas": "1atm_gas",
    }
    eff_ss = norm_map.get(raw_ss.lower())
    if eff_ss is None:
        raise ValueError(
            f"Unsupported standard_state '{standard_state}'. "
            f"Expected one of {sorted(VALID_STANDARD_STATES)} (or 'auto'/None)."
        )
    return eff_phase, eff_ss


def compute_rrho_thermochemistry(
    symbols: list[str],
    coords: np.ndarray,
    freqs_cm1: np.ndarray,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    multiplicity: int = 1,
    symmetry_number: int = 1,
    qrrho_cutoff_cm1: float = 100.0,
    imag_threshold_cm1: float = -15.0,
    standard_state: str | None = None,
    phase_mode: str = "gas",
) -> dict[str, Any]:
    """
    Computes full ideal-gas RRHO and Grimme (2012) qRRHO thermochemical corrections
    (ZPE, H_corr, S_RRHO, S_qRRHO, G_corr_RRHO, G_corr_qRRHO) from molecular geometry
    and Eckart-projected harmonic frequencies, with explicit `1atm_gas` vs `1M_solution`
    standard-state support (`+R * T * ln(R_L_atm * T / P)` = +1.8944 kcal/mol per
    species at 298.15 K, 1 atm when `standard_state == "1M_solution"`).

    Only real positive vibrational frequencies (> 0, excluding imaginary modes) enter
    the vibrational partition function.
    """
    if not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be a finite strictly positive float, got {temp_k!r}.")
    if not math.isfinite(pressure_atm) or pressure_atm <= 0.0:
        raise ValueError(f"pressure_atm must be a finite strictly positive float, got {pressure_atm!r}.")

    eff_phase, eff_standard_state = resolve_standard_state(standard_state, phase_mode)
    ss_shift_1atm_to_1M_kcal = compute_standard_state_shift_kcal(
        temp_k=temp_k, pressure_atm=pressure_atm, delta_n=1.0
    )
    applied_ss_shift_kcal = ss_shift_1atm_to_1M_kcal if eff_standard_state == "1M_solution" else 0.0

    masses = masses_from_symbols(symbols)
    total_mass_kg = float(np.sum(masses)) * AMU_TO_KG
    c = np.asarray(coords, dtype=np.float64)
    com = np.sum(c * masses[:, np.newaxis], axis=0) / np.sum(masses)
    r = c - com[np.newaxis, :]

    # Principal moments of inertia (amu * A^2 -> kg * m^2)
    inertia = np.zeros((3, 3), dtype=np.float64)
    for m_i, r_i in zip(masses, r):
        x, y, z = r_i
        r2 = x * x + y * y + z * z
        inertia[0, 0] += m_i * (r2 - x * x)
        inertia[1, 1] += m_i * (r2 - y * y)
        inertia[2, 2] += m_i * (r2 - z * z)
        inertia[0, 1] -= m_i * x * y
        inertia[0, 2] -= m_i * x * z
        inertia[1, 2] -= m_i * y * z
    inertia[1, 0] = inertia[0, 1]
    inertia[2, 0] = inertia[0, 2]
    inertia[2, 1] = inertia[1, 2]
    moments_amu_a2 = np.sort(np.linalg.eigvalsh(inertia))
    moments_kg_m2 = moments_amu_a2 * AMU_TO_KG * (ANG_TO_M**2)

    is_linear = bool(moments_amu_a2[0] < 1e-4)

    # Translational energy & Sackur-Tetrode entropy (at pressure_atm)
    p_pa = pressure_atm * 101325.0
    e_trans_kcal = 1.5 * R_KCAL_MOL_K * temp_k
    q_trans = ((2.0 * math.pi * total_mass_kg * KB_J_K * temp_k) / (PLANCK_H**2)) ** 1.5 * (
        (KB_J_K * temp_k) / p_pa
    )
    s_trans_cal = R_KCAL_MOL_K * 1000.0 * (math.log(max(q_trans, 1e-300)) + 2.5)

    # Rotational energy & entropy
    if is_linear:
        e_rot_kcal = R_KCAL_MOL_K * temp_k
        i_lin = float(moments_kg_m2[-1])
        q_rot = (8.0 * math.pi**2 * i_lin * KB_J_K * temp_k) / (symmetry_number * PLANCK_H**2)
        s_rot_cal = R_KCAL_MOL_K * 1000.0 * (math.log(max(q_rot, 1e-300)) + 1.0)
        b_av_kg_m2 = i_lin
    else:
        e_rot_kcal = 1.5 * R_KCAL_MOL_K * temp_k
        prod_i = float(moments_kg_m2[0] * moments_kg_m2[1] * moments_kg_m2[2])
        q_rot = (
            math.sqrt(math.pi * prod_i)
            / symmetry_number
            * ((8.0 * math.pi**2 * KB_J_K * temp_k) / (PLANCK_H**2)) ** 1.5
        )
        s_rot_cal = R_KCAL_MOL_K * 1000.0 * (math.log(max(q_rot, 1e-300)) + 1.5)
        b_av_kg_m2 = float(np.mean(moments_kg_m2))

    # Electronic entropy
    s_elec_cal = R_KCAL_MOL_K * 1000.0 * math.log(max(int(multiplicity), 1))

    # Vibrational ZPE, thermal vibrational energy, RRHO entropy, and Grimme qRRHO entropy
    freqs_list = [float(f) for f in freqs_cm1]
    real_freqs = [f for f in freqs_list if f > 0.0]
    imag_freqs = [f for f in freqs_list if f < imag_threshold_cm1]
    soft_neg_freqs = [f for f in freqs_list if imag_threshold_cm1 <= f <= 0.0]

    zpe_kcal = 0.0
    e_vib_thermal_kcal = 0.0
    s_vib_rrho_cal = 0.0

    for nu in real_freqs:
        zpe_kcal += 0.5 * nu * CM1_TO_KCAL
        x = (PLANCK_H * SPEED_OF_LIGHT_CM_S * nu) / (KB_J_K * temp_k)
        if x < 500.0:
            ex = math.exp(x)
            emx = math.exp(-x)
            e_vib_thermal_kcal += (nu * CM1_TO_KCAL) / (ex - 1.0)
            s_vib_rrho_cal += (R_KCAL_MOL_K * 1000.0) * (x / (ex - 1.0) - math.log(1.0 - emx))

    # Grimme qRRHO vibrational entropy (uses molecular average moment of inertia B_av or standard 1e-44 kg m^2)
    s_vib_qrrho_cal = grimes_qrrho_entropy(
        real_freqs,
        temp=temp_k,
        cutoff_freq=qrrho_cutoff_cm1,
        B_av=1.0e-44,
    )

    e_vib_total_kcal = zpe_kcal + e_vib_thermal_kcal
    h_corr_kcal = e_trans_kcal + e_rot_kcal + e_vib_total_kcal + R_KCAL_MOL_K * temp_k

    s_total_rrho_cal = s_trans_cal + s_rot_cal + s_elec_cal + s_vib_rrho_cal
    s_total_qrrho_cal = s_trans_cal + s_rot_cal + s_elec_cal + s_vib_qrrho_cal

    g_corr_rrho_1atm_kcal = h_corr_kcal - temp_k * (s_total_rrho_cal / 1000.0)
    g_corr_qrrho_1atm_kcal = h_corr_kcal - temp_k * (s_total_qrrho_cal / 1000.0)
    g_corr_rrho_1M_kcal = g_corr_rrho_1atm_kcal + ss_shift_1atm_to_1M_kcal
    g_corr_qrrho_1M_kcal = g_corr_qrrho_1atm_kcal + ss_shift_1atm_to_1M_kcal

    g_corr_rrho_kcal = g_corr_rrho_1atm_kcal + applied_ss_shift_kcal
    g_corr_qrrho_kcal = g_corr_qrrho_1atm_kcal + applied_ss_shift_kcal

    geometry_phase_caveat = GEOMETRY_PHASE_CAVEAT if eff_phase != "gas" else None

    return {
        "temp_k": float(temp_k),
        "pressure_atm": float(pressure_atm),
        "phase_mode": eff_phase,
        "standard_state": eff_standard_state,
        "standard_state_shift_1atm_to_1M_kcal_mol": float(ss_shift_1atm_to_1M_kcal),
        "standard_state_shift_applied_kcal_mol": float(applied_ss_shift_kcal),
        "geometry_phase_caveat": geometry_phase_caveat,
        "n_vib_modes": len(freqs_list),
        "n_imag": len(imag_freqs),
        "imag_freqs_cm1": [round(f, 2) for f in imag_freqs],
        "soft_neg_freqs_cm1": [round(f, 2) for f in soft_neg_freqs],
        "lowest_real_freq_cm1": round(min(real_freqs), 2) if real_freqs else None,
        "all_freqs_cm1": [round(f, 2) for f in freqs_list],
        "zpe_kcal": float(zpe_kcal),
        "zpe_ha": float(zpe_kcal * KCAL_TO_HARTREE),
        "h_corr_kcal": float(h_corr_kcal),
        "h_corr_ha": float(h_corr_kcal * KCAL_TO_HARTREE),
        "s_rrho_cal_mol_k": float(s_total_rrho_cal),
        "s_qrrho_cal_mol_k": float(s_total_qrrho_cal),
        "g_corr_rrho_1atm_kcal": float(g_corr_rrho_1atm_kcal),
        "g_corr_rrho_1atm_ha": float(g_corr_rrho_1atm_kcal * KCAL_TO_HARTREE),
        "g_corr_qrrho_1atm_kcal": float(g_corr_qrrho_1atm_kcal),
        "g_corr_qrrho_1atm_ha": float(g_corr_qrrho_1atm_kcal * KCAL_TO_HARTREE),
        "g_corr_rrho_1M_kcal": float(g_corr_rrho_1M_kcal),
        "g_corr_rrho_1M_ha": float(g_corr_rrho_1M_kcal * KCAL_TO_HARTREE),
        "g_corr_qrrho_1M_kcal": float(g_corr_qrrho_1M_kcal),
        "g_corr_qrrho_1M_ha": float(g_corr_qrrho_1M_kcal * KCAL_TO_HARTREE),
        "g_corr_rrho_kcal": float(g_corr_rrho_kcal),
        "g_corr_rrho_ha": float(g_corr_rrho_kcal * KCAL_TO_HARTREE),
        "g_corr_qrrho_kcal": float(g_corr_qrrho_kcal),
        "g_corr_qrrho_ha": float(g_corr_qrrho_kcal * KCAL_TO_HARTREE),
        "b_av_kg_m2": float(b_av_kg_m2),
    }


def assemble_barrier_thermochemistry(
    delta_g_1atm_kcal_mol: float,
    *,
    delta_n: int = 0,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    phase_mode: str = "pcm",
    standard_state: str | None = None,
) -> dict[str, Any]:
    """
    Assembles a reaction free-energy difference / activation barrier with explicit
    1 atm gas-phase vs 1 M solution standard-state conversion:

        delta_g_1M_kcal_mol = delta_g_1atm_kcal_mol + delta_n * R * T * ln(R_L_atm * T / P)

    For unimolecular steps (`delta_n = 0`), the per-species standard-state shifts cancel.
    For bimolecular association (`A + B -> TS`, `delta_n = -1`), the net shift is
    `-1.8944 kcal/mol` at 298.15 K and 1 atm; for unimolecular dissociation
    (`A -> B + C`, `delta_n = +1`), it is `+1.8944 kcal/mol`.
    """
    eff_phase, eff_standard_state = resolve_standard_state(standard_state, phase_mode)
    per_mol_shift = compute_standard_state_shift_kcal(
        temp_k=temp_k, pressure_atm=pressure_atm, delta_n=1.0
    )
    net_shift = float(delta_n) * per_mol_shift
    dg_1atm = float(delta_g_1atm_kcal_mol)
    dg_1M = float(dg_1atm + net_shift)
    dg_active = dg_1M if eff_standard_state == "1M_solution" else dg_1atm
    caveat = GEOMETRY_PHASE_CAVEAT if eff_phase != "gas" else None

    return {
        "phase_mode": eff_phase,
        "standard_state": eff_standard_state,
        "temp_k": float(temp_k),
        "pressure_atm": float(pressure_atm),
        "delta_n": int(delta_n),
        "standard_state_shift_per_mol_kcal_mol": float(per_mol_shift),
        "standard_state_shift_net_kcal_mol": float(net_shift),
        "delta_g_1atm_kcal_mol": dg_1atm,
        "delta_g_1M_kcal_mol": dg_1M,
        "delta_g_active_kcal_mol": dg_active,
        "geometry_phase_caveat": caveat,
    }


# =============================================================================
# 2. Charge-Aware AIMNet2 Engine (Opt, 11-Image CI-NEB, P-RFO/Sella TS, Hessian)
# =============================================================================


def count_covalent_fragments(
    symbols: list[str],
    coords: np.ndarray,
    covalent_scale: float = 1.25,
) -> int:
    """
    Counts the number of covalently connected molecular fragments (connected components)
    from covalent radii adjacency (`kinetic_core.irc_tracer.build_connectivity_graph`).

    Returns an integer >= 1 (e.g., 2 for separated bimolecular reactants A + B in a
    supermolecule XYZ, 1 for a single covalently bonded adduct or molecule).
    """
    n_atoms = len(symbols)
    if n_atoms == 0:
        return 1
    edges = build_connectivity_graph(
        symbols, np.asarray(coords, dtype=np.float64), covalent_scale=covalent_scale
    )
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)

    visited = [False] * n_atoms
    n_components = 0
    for start in range(n_atoms):
        if visited[start]:
            continue
        n_components += 1
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            for nbr in adj[node]:
                if not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
    return max(n_components, 1)


def infer_state_molecularity(
    states_geometries: dict[str, dict[str, Any]],
    *,
    explicit_molecularity: dict[str, int] | None = None,
    reactant_molecularity: int | None = None,
    product_molecularity: int | None = None,
    covalent_scale: float = 1.25,
) -> dict[str, int]:
    """
    Resolves per-state molecularity (`n_molecules >= 1`) for reaction-profile
    `1 atm -> 1 M` standard-state assembly.

    Precedence:
      1. Explicit per-state overrides in `explicit_molecularity` (e.g. `--state-molecularity`).
      2. Explicit `reactant_molecularity` (for `'R'`) and `product_molecularity` (for `'P'`).
      3. Per-state `'n_molecules'` already attached to `states_geometries[st]`.
      4. Automatic inference: transition states (`TS*`) default to `1` (single Eyring
         activated complex); minima (`R`, `P`, `Int_tet`, etc.) use covalent bond-graph
         connected components (`count_covalent_fragments`).
    """
    resolved: dict[str, int] = {}
    for st, entry in states_geometries.items():
        if "n_molecules" in entry and entry["n_molecules"] is not None:
            val = int(entry["n_molecules"])
            if val < 1:
                raise ValueError(f"State '{st}' n_molecules must be >= 1, got {val!r}.")
            resolved[st] = val
        elif st.upper().startswith("TS"):
            # An Eyring transition state is a single activated complex unless explicitly overridden.
            resolved[st] = 1
        elif "symbols" in entry and "coords" in entry:
            resolved[st] = count_covalent_fragments(
                entry["symbols"], entry["coords"], covalent_scale=covalent_scale
            )
        else:
            resolved[st] = 1

    if reactant_molecularity is not None:
        r_mol = int(reactant_molecularity)
        if r_mol < 1:
            raise ValueError(f"reactant_molecularity must be >= 1, got {reactant_molecularity!r}.")
        resolved["R"] = r_mol

    if product_molecularity is not None:
        p_mol = int(product_molecularity)
        if p_mol < 1:
            raise ValueError(f"product_molecularity must be >= 1, got {product_molecularity!r}.")
        resolved["P"] = p_mol

    if explicit_molecularity:
        for st_name, raw_val in explicit_molecularity.items():
            val = int(raw_val)
            if val < 1:
                raise ValueError(
                    f"Explicit molecularity for state '{st_name}' must be >= 1, got {raw_val!r}."
                )
            resolved[str(st_name)] = val

    return resolved


def validate_aimnet2_spin_model(
    multiplicity: int = 1,
    model: str = "aimnet2",
    *,
    open_shell_qualified: bool = False,
) -> str:
    """
    Open-shell AIMNet2 safety guard.

    The standard `aimnet2` model is trained exclusively on closed-shell singlets
    (`multiplicity == 1`). When `multiplicity > 1`, fails closed with `ValueError`
    unless routed explicitly to the exact canonical built-in `'aimnet2_nse'` /
    `'aimnet2-nse'` model name, or an explicitly qualified local checkpoint
    (`open_shell_qualified=True`). Arbitrary local file paths sharing an
    `aimnet2_nse` prefix are never implicitly trusted.
    """
    mult = int(multiplicity)
    if mult < 1:
        raise ValueError(f"Spin multiplicity must be >= 1, got {multiplicity!r}.")
    model_clean = str(model or "aimnet2").strip()
    if not model_clean:
        model_clean = "aimnet2"

    if mult > 1 and not open_shell_qualified:
        is_qualified = model_clean.lower() in OPEN_SHELL_QUALIFIED_AIMNET_MODELS
        if not is_qualified:
            raise ValueError(
                f"Open-shell AIMNet2 safety guard: multiplicity={mult} (> 1) is forbidden on "
                f"model '{model_clean}'. Route open-shell systems explicitly to canonical "
                "'aimnet2_nse' / 'aimnet2-nse' (or pass open_shell_qualified=True for an "
                "explicitly open-shell-qualified local checkpoint)."
            )
    return model_clean


def build_aimnet2_calculator(
    charge: int = 0,
    multiplicity: int = 1,
    model: str = "aimnet2",
    *,
    open_shell_qualified: bool = False,
) -> Any:
    """
    Builds an official charge-aware AIMNet2ASE calculator (raises ValueError on
    open-shell multiplicity > 1 with closed-shell `aimnet2`, and RuntimeError if
    `aimnet` is unavailable).
    """
    eff_model = validate_aimnet2_spin_model(
        multiplicity=multiplicity,
        model=model,
        open_shell_qualified=open_shell_qualified,
    )
    try:
        from aimnet.calculators import AIMNet2ASE
    except ImportError as exc:
        raise RuntimeError(
            "Charge-aware 'aimnet' package is not installed in this Python environment. "
            "Install aimnet>=0.2.0 or pass --aimnet-python pointing to the AIMNet2 venv."
        ) from exc
    return AIMNet2ASE(eff_model, charge=int(charge), mult=int(multiplicity))


def _make_ase_atoms(symbols: list[str], coords: np.ndarray, charge: int, multiplicity: int, calc: Any) -> Any:
    from ase import Atoms

    atoms = Atoms(symbols=symbols, positions=np.asarray(coords, dtype=np.float64))
    atoms.info["charge"] = int(charge)
    atoms.info["spin"] = int(multiplicity)
    atoms.calc = calc
    return atoms


def evaluate_energy_grad_ase(
    symbols: list[str],
    coords: np.ndarray,
    charge: int,
    multiplicity: int,
    calc: Any,
) -> tuple[float, np.ndarray]:
    """Returns (energy_eV, gradient_eV_per_Angstrom) using an ASE calculator."""
    atoms = _make_ase_atoms(symbols, coords, charge, multiplicity, calc)
    e = float(atoms.get_potential_energy())
    f = np.asarray(atoms.get_forces(), dtype=np.float64)
    return e, -f


def compute_numerical_hessian_ase(
    symbols: list[str],
    coords: np.ndarray,
    charge: int,
    multiplicity: int,
    calc: Any,
    delta_ang: float = 0.005,
) -> np.ndarray:
    """Computes central-difference Cartesian Hessian (3N x 3N, eV / A^2) from analytical forces."""
    c0 = np.asarray(coords, dtype=np.float64)
    n_atoms = len(symbols)
    n_dof = 3 * n_atoms
    hess = np.zeros((n_dof, n_dof), dtype=np.float64)

    atoms = _make_ase_atoms(symbols, c0, charge, multiplicity, calc)
    for idx in range(n_dof):
        atom_i = idx // 3
        comp_i = idx % 3

        c_plus = c0.copy()
        c_plus[atom_i, comp_i] += delta_ang
        atoms.set_positions(c_plus)
        g_plus = -np.asarray(atoms.get_forces(), dtype=np.float64).reshape(-1)

        c_minus = c0.copy()
        c_minus[atom_i, comp_i] -= delta_ang
        atoms.set_positions(c_minus)
        g_minus = -np.asarray(atoms.get_forces(), dtype=np.float64).reshape(-1)

        hess[:, idx] = (g_plus - g_minus) / (2.0 * delta_ang)

    return 0.5 * (hess + hess.T)


def relax_minimum_aimnet2(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    calc: Any | None = None,
    fmax: float = 0.005,
    max_steps: int = 500,
) -> tuple[np.ndarray, float, float]:
    """Relaxes a minimum geometry with ASE LBFGS/BFGS/FIRE on AIMNet2. Returns (coords, energy_eV, fmax)."""
    from ase.optimize import BFGS, FIRE, LBFGS

    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    atoms = _make_ase_atoms(symbols, coords, charge, multiplicity, eff_calc)
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)

    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    cur_fmax = float(np.max(np.linalg.norm(forces, axis=1)))
    if cur_fmax > fmax:
        opt2 = BFGS(atoms, logfile=None)
        opt2.run(fmax=fmax, steps=max(max_steps // 2, 200))
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        cur_fmax = float(np.max(np.linalg.norm(forces, axis=1)))
    if cur_fmax > fmax:
        opt3 = FIRE(atoms, logfile=None)
        opt3.run(fmax=fmax, steps=max(max_steps // 2, 200))
        opt4 = LBFGS(atoms, logfile=None)
        opt4.run(fmax=fmax, steps=max(max_steps // 2, 200))
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        cur_fmax = float(np.max(np.linalg.norm(forces, axis=1)))

    return np.asarray(atoms.get_positions(), dtype=np.float64), float(atoms.get_potential_energy()), cur_fmax


def discover_midpoint_intermediate_aimnet2(
    symbols: list[str],
    r_coords: np.ndarray,
    p_coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    calc: Any | None = None,
    rmsd_threshold_ang: float = 0.25,
    fmax_threshold_ev_ang: float = 0.02,
    opt_fmax: float = 0.005,
    max_steps: int = 400,
    min_clash_dist_ang: float = 0.45,
    standard_state: str | None = None,
    phase_mode: str = "gas",
) -> dict[str, Any]:
    """
    Tests whether the midpoint between relaxed reactant R and product P relaxes
    under AIMNet2 to a genuine distinct local minimum (e.g. a tetrahedral oxyanion
    intermediate Int_tet in anionic acyl substitution):
      - converged optimization (fmax < fmax_threshold_ev_ang, default 0.02 eV/A)
      - distinct geometry from both R and P (Kabsch RMSD > rmsd_threshold_ang, default 0.25 A)
      - genuine minimum verified by Eckart-projected Hessian (N_imag == 0)

    Evaluates both the direct atom-mapped midpoint 0.5 * (R + P) and the Kabsch-aligned
    midpoint 0.5 * (R + P_aligned) whenever non-clashing, selecting the lowest-energy
    qualifying distinct intermediate. Never fabricates an intermediate if none exists.
    """
    t0 = time.perf_counter()
    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    r_arr = np.asarray(r_coords, dtype=np.float64)
    p_arr = np.asarray(p_coords, dtype=np.float64)

    raw_mid = 0.5 * (r_arr + p_arr)
    p_aligned = kabsch_align(p_arr, r_arr)
    aligned_mid = 0.5 * (r_arr + p_aligned)

    guess_list: list[tuple[str, np.ndarray]] = []
    if _min_interatomic_distance(raw_mid) >= min_clash_dist_ang:
        guess_list.append(("direct_midpoint", raw_mid))
    if _min_interatomic_distance(aligned_mid) >= min_clash_dist_ang:
        if not guess_list or kabsch_rmsd(aligned_mid, raw_mid) > 0.05:
            guess_list.append(("kabsch_midpoint", aligned_mid))

    candidate_records: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] | None = None
    best_coords: np.ndarray | None = None
    best_hessian: dict[str, Any] | None = None

    for label, guess in guess_list:
        opt_coords, opt_e_ev, opt_fmax_actual = relax_minimum_aimnet2(
            symbols,
            guess,
            charge=charge,
            multiplicity=multiplicity,
            calc=eff_calc,
            fmax=opt_fmax,
            max_steps=max_steps,
        )
        rmsd_r = kabsch_rmsd(opt_coords, r_arr)
        rmsd_p = kabsch_rmsd(opt_coords, p_arr)
        heavy_rmsd_r = heavy_atom_rmsd(symbols, opt_coords, r_arr)
        heavy_rmsd_p = heavy_atom_rmsd(symbols, opt_coords, p_arr)

        converged_opt = bool(math.isfinite(opt_fmax_actual) and opt_fmax_actual < fmax_threshold_ev_ang)
        distinct_from_endpoints = bool(rmsd_r > rmsd_threshold_ang and rmsd_p > rmsd_threshold_ang)

        n_imag: int | None = None
        hess_res: dict[str, Any] | None = None
        qualifies = False
        if converged_opt and distinct_from_endpoints:
            hess_res = analyze_stationary_point_aimnet2(
                symbols=symbols,
                coords=opt_coords,
                charge=charge,
                multiplicity=multiplicity,
                temp_k=temp_k,
                pressure_atm=pressure_atm,
                calc=eff_calc,
                standard_state=standard_state,
                phase_mode=phase_mode,
            )
            n_imag = int(hess_res["thermo"]["n_imag"])
            qualifies = n_imag == 0

        rec = {
            "candidate": label,
            "energy_ev": float(opt_e_ev),
            "fmax_ev_ang": float(opt_fmax_actual),
            "converged_opt": converged_opt,
            "rmsd_from_r_ang": round(float(rmsd_r), 5),
            "rmsd_from_p_ang": round(float(rmsd_p), 5),
            "heavy_rmsd_from_r_ang": round(float(heavy_rmsd_r), 5),
            "heavy_rmsd_from_p_ang": round(float(heavy_rmsd_p), 5),
            "distinct_from_endpoints": distinct_from_endpoints,
            "n_imag": n_imag,
            "qualifies": qualifies,
        }
        candidate_records.append(rec)

        if qualifies and (best_candidate is None or opt_e_ev < best_candidate["energy_ev"]):
            best_candidate = rec
            best_coords = opt_coords
            best_hessian = hess_res

    wall_s = round(time.perf_counter() - t0, 3)
    return {
        "discovered": best_candidate is not None,
        "coords": best_coords,
        "hessian": best_hessian,
        "energy_ev": best_candidate["energy_ev"] if best_candidate is not None else None,
        "fmax_ev_ang": best_candidate["fmax_ev_ang"] if best_candidate is not None else None,
        "rmsd_from_r_ang": best_candidate["rmsd_from_r_ang"] if best_candidate is not None else None,
        "rmsd_from_p_ang": best_candidate["rmsd_from_p_ang"] if best_candidate is not None else None,
        "source_candidate": best_candidate["candidate"] if best_candidate is not None else None,
        "rmsd_threshold_ang": float(rmsd_threshold_ang),
        "fmax_threshold_ev_ang": float(fmax_threshold_ev_ang),
        "candidates": candidate_records,
        "wall_seconds": wall_s,
    }


def run_cineb_aimnet2(
    symbols: list[str],
    start_coords: np.ndarray,
    end_coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    n_images: int = 11,
    fmax: float = 0.08,
    max_steps: int = 250,
    k_spring: float = 0.1,
    calc: Any | None = None,
) -> dict[str, Any]:
    """
    Runs an N-image (default 11) ASE Climbing-Image NEB with IDPP interpolation
    and FIRE/LBFGS optimization using charge-aware AIMNet2.
    """
    from ase import Atoms
    from ase.mep import NEB
    from ase.optimize import FIRE

    if n_images < 3:
        raise ValueError("CI-NEB requires at least 3 images.")

    t0 = time.perf_counter()
    # Rigidly align end_coords onto start_coords (Kabsch) to prevent artificial rotation in IDPP interpolation
    a0 = np.asarray(start_coords, dtype=np.float64)
    b0 = np.asarray(end_coords, dtype=np.float64)
    b_aligned = kabsch_align(b0, a0)

    images: list[Any] = []
    for idx in range(n_images):
        pos = a0 if idx == 0 else (b_aligned if idx == n_images - 1 else a0.copy())
        at = Atoms(symbols=symbols, positions=pos.copy())
        at.info["charge"] = int(charge)
        at.info["spin"] = int(multiplicity)
        images.append(at)

    # Interpolate IDPP/linear path BEFORE attaching AIMNet2 calculators so IDPP never mutates MLFF state
    neb_interp = NEB(images, k=k_spring, climb=False, method="improvedtangent")
    try:
        neb_interp.interpolate(method="idpp", mic=False)
    except Exception:
        neb_interp.interpolate(method="linear", mic=False)

    # AIMNet2ASE holds mutable per-atoms caches that corrupt energies (+4-6 eV) and downstream Hessians
    # when shared across NEB images via allow_shared_calculator=True. Instantiate an independent
    # AIMNet2ASE calculator per image whenever running on AIMNet2; allow shared calc only for stateless
    # custom calculators injected in bounded tests.
    is_aimnet = calc is None or ("aimnet" in type(calc).__name__.lower()) or ("aimnet" in type(calc).__module__.lower())
    if is_aimnet:
        model_name = getattr(calc, "model_name", None) or "aimnet2"
        open_shell_ok = bool(int(multiplicity) > 1)
        for at in images:
            at.calc = build_aimnet2_calculator(
                charge=charge,
                multiplicity=multiplicity,
                model=model_name,
                open_shell_qualified=open_shell_ok,
            )
    else:
        for at in images:
            at.calc = calc

    def _make_neb(climb: bool) -> Any:
        if is_aimnet:
            return NEB(images, k=k_spring, climb=climb, method="improvedtangent")
        try:
            return NEB(images, k=k_spring, climb=climb, method="improvedtangent", allow_shared_calculator=True)
        except TypeError:
            return NEB(images, k=k_spring, climb=climb, method="improvedtangent")

    # Stage 1: regular NEB pre-relaxation
    neb_init = _make_neb(climb=False)
    opt1 = FIRE(neb_init, logfile=None)
    opt1.run(fmax=max(fmax * 2.5, 0.20), steps=max_steps // 2)

    # Stage 2: Climbing-Image NEB
    neb_ci = _make_neb(climb=True)
    opt2 = FIRE(neb_ci, logfile=None)
    opt2.run(fmax=fmax, steps=max_steps)

    energies: list[float] = [float(img.get_potential_energy()) for img in images]
    peak_idx = int(np.argmax(energies[1:-1])) + 1
    peak_coords = np.asarray(images[peak_idx].get_positions(), dtype=np.float64)
    wall_s = time.perf_counter() - t0

    return {
        "n_images": n_images,
        "energies_ev": energies,
        "peak_index": peak_idx,
        "peak_energy_ev": float(energies[peak_idx]),
        "peak_coords": peak_coords,
        "all_coords": [np.asarray(img.get_positions(), dtype=np.float64) for img in images],
        "wall_seconds": round(wall_s, 3),
    }


def _solve_rfo_shift_min(evals: np.ndarray, grads: np.ndarray) -> float:
    """Solves exact minimization RFO secular equation for shift lambda_n < min(0, min(evals))."""
    if len(evals) == 0:
        return 0.0
    n = len(evals)
    aug = np.zeros((n + 1, n + 1), dtype=np.float64)
    aug[:n, :n] = np.diag(evals)
    aug[:n, n] = grads
    aug[n, :n] = grads
    eigvals = np.linalg.eigvalsh(aug)
    return float(eigvals[0])


def _solve_rfo_shift_max(eval_p: float, grad_p: float) -> float:
    """Solves exact 1D maximization RFO secular equation for shift lambda_p > max(0, eval_p)."""
    disc = math.sqrt(eval_p * eval_p + 4.0 * grad_p * grad_p)
    return 0.5 * (eval_p + disc)


def optimize_ts_prfo_aimnet2(
    symbols: list[str],
    initial_coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    calc: Any | None = None,
    fmax: float = 0.002,
    max_steps: int = 60,
    trust_radius_mw: float = 0.15,
    delta_ang: float = 0.005,
    target_bond_pair: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    First-order saddle-point (TS) optimizer using Eckart-projected Partitioned
    Rational Function Optimization (P-RFO / Baker eigenvector-following) in
    mass-weighted coordinates with exact central-difference Hessians.

    Guarantees uphill stepping along one chosen reaction mode and downhill
    minimization along all orthogonal vibrational degrees of freedom.
    """
    t0 = time.perf_counter()
    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    masses = masses_from_symbols(symbols)
    sqrt_m = np.repeat(np.sqrt(masses), 3)
    inv_sqrt_m = 1.0 / sqrt_m

    coords = np.asarray(initial_coords, dtype=np.float64).copy()
    prev_followed_mw: np.ndarray | None = None
    converged = False
    cur_fmax = float("inf")
    cur_energy = float("nan")
    steps_taken = 0

    for step in range(max_steps):
        steps_taken = step + 1
        cur_energy, grad_cart = evaluate_energy_grad_ase(symbols, coords, charge, multiplicity, eff_calc)
        cur_fmax = float(np.max(np.linalg.norm(grad_cart, axis=1)))

        hess_cart = compute_numerical_hessian_ase(symbols, coords, charge, multiplicity, eff_calc, delta_ang=delta_ang)
        projector, n_tr = build_eckart_projector(coords, masses)
        h_mw = (inv_sqrt_m[:, np.newaxis] * hess_cart) * inv_sqrt_m[np.newaxis, :]
        h_proj = 0.5 * (projector @ h_mw @ projector + (projector @ h_mw @ projector).T)

        evals, evecs = np.linalg.eigh(h_proj)
        tr_proj = np.eye(len(evals)) - projector
        tr_overlaps = np.array([float(evecs[:, k].T @ tr_proj @ evecs[:, k]) for k in range(len(evals))])
        tr_idx = set(np.argsort(tr_overlaps)[-n_tr:].tolist())
        vib_idx = [k for k in range(len(evals)) if k not in tr_idx]

        vib_evals = evals[vib_idx]
        vib_evecs = evecs[:, vib_idx]
        order = np.argsort(vib_evals)
        vib_evals = vib_evals[order]
        vib_evecs = vib_evecs[:, order]

        freqs_cm1 = np.sign(vib_evals) * np.sqrt(np.abs(vib_evals) * EIG_EV_AMU_A2_TO_CM1_SQ)
        n_imag = int(np.sum(freqs_cm1 < -15.0))

        if cur_fmax <= fmax and n_imag == 1:
            converged = True
            break

        # Choose which vibrational eigenvector to maximize along
        follow_idx = 0
        if prev_followed_mw is not None:
            overlaps = np.abs(vib_evecs.T @ prev_followed_mw)
            # Prefer negative eigenvalue with strong overlap, otherwise best overlap among lowest 4 modes
            cand_limit = min(4, len(vib_evals))
            best_c = int(np.argmax(overlaps[:cand_limit]))
            if overlaps[best_c] > 0.45:
                follow_idx = best_c
        elif target_bond_pair is not None:
            i_a, i_b = target_bond_pair
            bond_vec = coords[i_b] - coords[i_a]
            bond_norm = float(np.linalg.norm(bond_vec))
            if bond_norm > 1e-6:
                unit = bond_vec / bond_norm
                scores = []
                cand_limit = min(5, len(vib_evals))
                for k in range(cand_limit):
                    v_c = (vib_evecs[:, k] * inv_sqrt_m).reshape(-1, 3)
                    v_c /= max(float(np.linalg.norm(v_c)), 1e-12)
                    scores.append(abs(float(np.dot(v_c[i_b] - v_c[i_a], unit))))
                if max(scores) > 0.15:
                    follow_idx = int(np.argmax(scores))

        # If we already have a strong unique negative eigenvalue (< -80 cm^-1), follow mode 0
        if freqs_cm1[0] < -80.0 and (len(freqs_cm1) < 2 or freqs_cm1[1] > -30.0):
            follow_idx = 0

        prev_followed_mw = vib_evecs[:, follow_idx].copy()

        # Project gradient into vibrational eigenbasis
        g_mw = grad_cart.reshape(-1) * inv_sqrt_m
        g_vib = vib_evecs.T @ g_mw

        # Partitioned RFO step: maximize along follow_idx, minimize along all other vibrational modes
        lam_p = _solve_rfo_shift_max(float(vib_evals[follow_idx]), float(g_vib[follow_idx]))
        other_mask = np.ones(len(vib_evals), dtype=bool)
        other_mask[follow_idx] = False
        lam_n = _solve_rfo_shift_min(vib_evals[other_mask], g_vib[other_mask])

        step_vib = np.zeros_like(g_vib)
        denom_p = float(vib_evals[follow_idx] - lam_p)
        if abs(denom_p) > 1e-10:
            step_vib[follow_idx] = -g_vib[follow_idx] / denom_p

        for k in range(len(vib_evals)):
            if k == follow_idx:
                continue
            denom_k = float(vib_evals[k] - lam_n)
            if abs(denom_k) > 1e-10:
                step_vib[k] = -g_vib[k] / denom_k

        # If converged in gradient but N_imag > 1 (tiny soft mode), nudge slightly along mode 1
        if cur_fmax <= fmax * 2.0 and n_imag > 1:
            step_vib[1] += 0.04

        dq = vib_evecs @ step_vib
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm > trust_radius_mw:
            dq *= trust_radius_mw / dq_norm

        dx = (dq * inv_sqrt_m).reshape(-1, 3)
        coords = coords + dx

    wall_s = time.perf_counter() - t0
    final_e, final_g = evaluate_energy_grad_ase(symbols, coords, charge, multiplicity, eff_calc)
    final_fmax = float(np.max(np.linalg.norm(final_g, axis=1)))

    return {
        "coords": coords,
        "energy_ev": float(final_e),
        "fmax_ev_ang": float(final_fmax),
        "converged": bool(converged),
        "steps": steps_taken,
        "method": "eckart_prfo",
        "wall_seconds": round(wall_s, 3),
    }


def optimize_ts_aimnet2(
    symbols: list[str],
    initial_coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    calc: Any | None = None,
    method: str = "auto",
    fmax: float = 0.002,
    max_steps: int = 60,
    target_bond_pair: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    Refines a TS guess using Sella (if method='sella' or 'auto' and Sella is installed)
    or Eckart-projected P-RFO eigenvector-following (default fallback and 'prfo').
    """
    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    use_sella = False
    if method in {"sella", "auto"}:
        try:
            from sella import Sella  # type: ignore[import-not-found]

            use_sella = True
        except ImportError:
            if method == "sella":
                raise RuntimeError("Sella was explicitly requested but is not installed.")
            use_sella = False

    if use_sella:
        from sella import Sella  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        atoms = _make_ase_atoms(symbols, initial_coords, charge, multiplicity, eff_calc)
        sella_error: str | None = None
        try:
            opt = Sella(atoms, internal=True, logfile=None)
            opt.run(fmax=fmax, steps=max_steps)
            pos = np.asarray(atoms.get_positions(), dtype=np.float64)
            e_ev = float(atoms.get_potential_energy())
            cur_fmax = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
            n_steps = int(opt.nsteps)
        except Exception as exc:
            if method == "sella":
                raise
            sella_error = f"{type(exc).__name__}: {exc}"
            pos = np.asarray(initial_coords, dtype=np.float64)
            e_ev = float("nan")
            cur_fmax = float("inf")
            n_steps = 0

        sella_res: dict[str, Any] = {
            "coords": pos,
            "energy_ev": e_ev,
            "fmax_ev_ang": cur_fmax,
            "converged": bool(sella_error is None and cur_fmax <= fmax),
            "steps": n_steps,
            "method": "sella_internal",
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
        if sella_error is not None:
            sella_res["sella_error"] = sella_error

        if method == "sella":
            return sella_res

        # In auto mode, verify whether Sella actually reached a 1st-order saddle point (N_imag == 1).
        # If not, refine with exact-Hessian Eckart P-RFO; never fabricate N_imag == 1.
        sella_n_imag: int | None = None
        if sella_error is None:
            hess_check = analyze_stationary_point_aimnet2(
                symbols=symbols,
                coords=pos,
                charge=charge,
                multiplicity=multiplicity,
                calc=eff_calc,
            )
            sella_n_imag = int(hess_check["thermo"]["n_imag"])
            if sella_res["converged"] and sella_n_imag == 1:
                return sella_res

        prfo_start = pos if (sella_error is None and np.all(np.isfinite(pos))) else initial_coords
        prfo_res = optimize_ts_prfo_aimnet2(
            symbols=symbols,
            initial_coords=prfo_start,
            charge=charge,
            multiplicity=multiplicity,
            calc=eff_calc,
            fmax=fmax,
            max_steps=max_steps,
            target_bond_pair=target_bond_pair,
        )
        prfo_res["fallback_from"] = "sella_internal"
        prfo_res["sella_fmax_ev_ang"] = cur_fmax if math.isfinite(cur_fmax) else None
        prfo_res["sella_n_imag"] = sella_n_imag
        if sella_error is not None:
            prfo_res["sella_error"] = sella_error
        return prfo_res

    return optimize_ts_prfo_aimnet2(
        symbols=symbols,
        initial_coords=initial_coords,
        charge=charge,
        multiplicity=multiplicity,
        calc=eff_calc,
        fmax=fmax,
        max_steps=max_steps,
        target_bond_pair=target_bond_pair,
    )


def analyze_stationary_point_aimnet2(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    temp_k: float = 298.15,
    pressure_atm: float = 1.0,
    calc: Any | None = None,
    delta_ang: float = 0.005,
    imag_threshold_cm1: float = -15.0,
    standard_state: str | None = None,
    phase_mode: str = "gas",
) -> dict[str, Any]:
    """Evaluates AIMNet2 energy, gradient, Eckart-projected Hessian, frequencies, mode analysis, and RRHO/qRRHO thermo."""
    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    t0 = time.perf_counter()
    energy_ev, grad = evaluate_energy_grad_ase(symbols, coords, charge, multiplicity, eff_calc)
    fmax = float(np.max(np.linalg.norm(grad, axis=1)))
    hess = compute_numerical_hessian_ase(symbols, coords, charge, multiplicity, eff_calc, delta_ang=delta_ang)
    masses = masses_from_symbols(symbols)
    freqs_cm1, cart_modes, _ = diagonalize_hessian_eckart(hess, coords, masses)

    thermo = compute_rrho_thermochemistry(
        symbols=symbols,
        coords=coords,
        freqs_cm1=freqs_cm1,
        temp_k=temp_k,
        pressure_atm=pressure_atm,
        multiplicity=multiplicity,
        imag_threshold_cm1=imag_threshold_cm1,
        standard_state=standard_state,
        phase_mode=phase_mode,
    )

    imag_mode_cart: np.ndarray | None = None
    imag_bond_activity: list[dict[str, Any]] = []
    if len(freqs_cm1) > 0 and freqs_cm1[0] < imag_threshold_cm1:
        imag_mode_cart = cart_modes[0]
        imag_bond_activity = analyze_mode_bond_activity(symbols, coords, imag_mode_cart)

    return {
        "aimnet2_energy_ev": float(energy_ev),
        "aimnet2_energy_ha": float(energy_ev * EV_TO_HARTREE),
        "fmax_ev_ang": float(fmax),
        "thermo": thermo,
        "imag_mode_cart": imag_mode_cart.tolist() if imag_mode_cart is not None else None,
        "imag_mode_bond_activity": imag_bond_activity,
        "hessian_wall_seconds": round(time.perf_counter() - t0, 3),
    }


def verify_ts_irc_aimnet2(
    symbols: list[str],
    ts_coords: np.ndarray,
    imag_mode_cart: np.ndarray,
    ref_a_coords: np.ndarray,
    ref_b_coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    calc: Any | None = None,
    step_size_amu_ang: float = 0.08,
    max_steps: int = 200,
    rmsd_tol: float = 0.15,
    grad_tol: float = 5e-4,
    rotamer_rmsd_tol: float | None = 0.35,
    rotamer_energy_tol_kcal: float = 1.5,
    ref_a_energy: float | None = None,
    ref_b_energy: float | None = None,
) -> dict[str, Any]:
    """Runs fixed mass-weighted bidirectional IRC + endpoint relaxation on AIMNet2."""
    eff_calc = build_aimnet2_calculator(charge, multiplicity) if calc is None else calc
    masses = masses_from_symbols(symbols)
    tracer = IRCTracerEngine(step_size_amu_ang=step_size_amu_ang, grad_tol=grad_tol)

    def _grad_fn(c: np.ndarray) -> tuple[float, np.ndarray]:
        return evaluate_energy_grad_ase(symbols, c, charge, multiplicity, eff_calc)

    def _relax_fn(c: np.ndarray) -> tuple[np.ndarray, float]:
        pos, e_ev, _ = relax_minimum_aimnet2(
            symbols, c, charge=charge, multiplicity=multiplicity, calc=eff_calc, fmax=0.001, max_steps=400
        )
        return pos, e_ev

    t0 = time.perf_counter()
    res = tracer.verify_endpoints(
        symbols=symbols,
        ts_coords=ts_coords,
        masses=masses,
        imag_mode_vector=np.asarray(imag_mode_cart, dtype=np.float64),
        grad_fn=_grad_fn,
        ref_a_coords=ref_a_coords,
        ref_b_coords=ref_b_coords,
        relax_fn=_relax_fn,
        max_steps=max_steps,
        rmsd_tol=rmsd_tol,
        rotamer_rmsd_tol=rotamer_rmsd_tol,
        rotamer_energy_tol_kcal=rotamer_energy_tol_kcal,
        energy_to_kcal=EV_TO_KCAL,
        ref_a_energy=ref_a_energy,
        ref_b_energy=ref_b_energy,
    )
    res["wall_seconds"] = round(time.perf_counter() - t0, 3)
    return res


# =============================================================================
# 3. PySCF / GPU4PySCF Method Matrix v4 DF-wB97M-V/def2-TZVPP + PCM Single-Point Runner
# =============================================================================

# Method Matrix v4 default: wB97M-V (Mardirossian & Head-Gordon 2016) with its native
# nonlocal VV10 correlation and NO Grimme D3/D4 dispersion.
DEFAULT_DFT_XC = "wb97m_v"
DEFAULT_DFT_DISP = "none"
DEFAULT_DFT_BASIS = "def2-tzvpp"
DEFAULT_ANION_DFT_BASIS = "def2-tzvppd"
DEFAULT_DFT_GRID_LEVEL = 4
DEFAULT_DFT_NLC_GRID_LEVEL = 2

# Functionals whose Libxc definition carries nonlocal VV10 dispersion (mf.nlc = "vv10").
VV10_FUNCTIONALS = frozenset({"wb97m_v", "wb97m-v", "wb97x_v", "wb97x-v"})

# Canonical diffuse-basis upgrades for anionic calculations (verified supported in PySCF 2.14.0).
DIFFUSE_BASIS_UPGRADE_MAP: dict[str, str] = {
    "def2-svp": "def2-svpd",
    "def2-tzvp": "def2-tzvpd",
    "def2-tzvpp": "def2-tzvppd",
    "def2-qzvp": "def2-qzvpd",
    "def2-qzvpp": "def2-qzvppd",
    "cc-pvdz": "aug-cc-pvdz",
    "cc-pvtz": "aug-cc-pvtz",
    "cc-pvqz": "aug-cc-pvqz",
    "cc-pv5z": "aug-cc-pv5z",
    "pc-1": "aug-pc-1",
    "pc-2": "aug-pc-2",
    "pc-3": "aug-pc-3",
    "pcseg-1": "aug-pcseg-1",
    "pcseg-2": "aug-pcseg-2",
    "pcseg-3": "aug-pcseg-3",
}

_DEF2_DIFFUSE_RE = re.compile(r"^def2-(?:s|tz|qz)vpp?d$")


def is_diffuse_basis(basis: str) -> bool:
    """
    Returns True if `basis` includes diffuse augmentation suitable for anions
    (e.g., `def2-tzvppd`, `def2-tzvpd`, `def2-svpd`, `ma-def2-tzvpp`, `aug-cc-pvtz`,
    `6-31+g*`, `6-311++g**`).
    """
    b = str(basis or "").strip().lower().replace("_", "-")
    if not b:
        return False
    if "+" in b:
        return True
    if b.startswith(("aug-", "d-aug-", "t-aug-", "maug-", "ma-", "jul-cc-", "jun-cc-", "may-cc-", "apr-cc-")):
        return True
    if _DEF2_DIFFUSE_RE.match(b):
        return True
    if "diffuse" in b:
        return True
    return False


_PUBLICATION_GRADE_NEUTRAL_BASES: frozenset[str] = frozenset(
    {
        "def2-tzvpp",
        "def2-tzvppd",
        "ma-def2-tzvpp",
        "def2-qzvp",
        "def2-qzvpd",
        "def2-qzvpp",
        "def2-qzvppd",
        "cc-pvtz",
        "aug-cc-pvtz",
        "cc-pvqz",
        "aug-cc-pvqz",
        "cc-pv5z",
        "aug-cc-pv5z",
        "pc-2",
        "aug-pc-2",
        "pc-3",
        "aug-pc-3",
        "pcseg-2",
        "aug-pcseg-2",
        "pcseg-3",
        "aug-pcseg-3",
    }
)


def is_basis_downgrade(basis: str | None, charge: int = 0) -> bool:
    """
    Returns True if `basis` is a smaller / non-publication-grade AO basis relative
    to the CoChem Method Matrix v4 default (`def2-TZVPP` for neutral/cationic
    species, `def2-TZVPPD` for anionic species with `charge < 0`).

    When `--auto-diffuse-anions` upgrades `def2-TZVPP` -> `def2-tzvppd` for `Q < 0`,
    the effective basis `def2-tzvppd` is NOT a downgrade (`False`).
    """
    raw = str(basis or "").strip().lower().replace("_", "-")
    if not raw:
        return False
    if int(charge) < 0 and not is_diffuse_basis(raw):
        return True
    return raw not in _PUBLICATION_GRADE_NEUTRAL_BASES


def resolve_dft_basis(
    basis: str | None,
    charge: int = 0,
    *,
    auto_diffuse_anions: bool = False,
    allow_non_diffuse_anion: bool = False,
) -> dict[str, Any]:
    """
    Anionic diffuse basis gate for PySCF DFT single-point calculations.

    - When `basis` is None / empty: defaults to `def2-tzvppd` for anions (`charge < 0`)
      and `def2-tzvpp` for neutral/cationic systems (`charge >= 0`).
    - When `charge < 0` and caller passes a non-diffuse basis (e.g., `def2-tzvpp` or
      `def2-tzvp`):
        * If `auto_diffuse_anions=True`, automatically upgrades to the matching diffuse
          basis (e.g., `def2-tzvpp` -> `def2-tzvppd`, `def2-tzvp` -> `def2-tzvpd`) with
          an explicit provenance log and metadata record.
        * Else if `allow_non_diffuse_anion=True`, permits the non-diffuse basis with an
          explicit warning and override provenance flag.
        * Otherwise fails closed with `ValueError`.
    """
    q = int(charge)
    raw = str(basis).strip() if basis is not None else ""
    if not raw:
        if q < 0:
            note = (
                f"Defaulted anionic calculation (charge={q}) to diffuse basis "
                f"'{DEFAULT_ANION_DFT_BASIS}'."
            )
            logger.info(note)
            return {
                "basis": DEFAULT_ANION_DFT_BASIS,
                "basis_requested": None,
                "basis_is_diffuse": True,
                "basis_auto_upgraded": False,
                "non_diffuse_anion_override": False,
                "basis_provenance_note": note,
            }
        return {
            "basis": DEFAULT_DFT_BASIS,
            "basis_requested": None,
            "basis_is_diffuse": False,
            "basis_auto_upgraded": False,
            "non_diffuse_anion_override": False,
            "basis_provenance_note": None,
        }

    diffuse = is_diffuse_basis(raw)
    if q < 0 and not diffuse:
        if auto_diffuse_anions:
            norm_key = raw.lower().replace("_", "-")
            upgraded = DIFFUSE_BASIS_UPGRADE_MAP.get(norm_key, DEFAULT_ANION_DFT_BASIS)
            note = (
                f"Anionic diffuse basis auto-upgrade: charge={q} < 0 upgraded requested "
                f"non-diffuse basis '{raw}' -> '{upgraded}'."
            )
            logger.warning(note)
            return {
                "basis": upgraded,
                "basis_requested": raw,
                "basis_is_diffuse": True,
                "basis_auto_upgraded": True,
                "non_diffuse_anion_override": False,
                "basis_provenance_note": note,
            }
        if allow_non_diffuse_anion:
            note = (
                f"Explicit override allow_non_diffuse_anion=True: running non-diffuse basis "
                f"'{raw}' for anionic species (charge={q})."
            )
            logger.warning(note)
            return {
                "basis": raw,
                "basis_requested": raw,
                "basis_is_diffuse": False,
                "basis_auto_upgraded": False,
                "non_diffuse_anion_override": True,
                "basis_provenance_note": note,
            }
        raise ValueError(
            f"Anionic diffuse basis gate: charge={q} < 0 requires a diffuse-augmented basis "
            f"(e.g., '{DEFAULT_ANION_DFT_BASIS}', 'ma-def2-tzvpp', or 'aug-cc-pvtz'), "
            f"but non-diffuse basis '{raw}' was requested. Pass a diffuse basis, set "
            "auto_diffuse_anions=True to auto-upgrade with provenance, or pass "
            "allow_non_diffuse_anion=True to explicitly override."
        )

    return {
        "basis": raw,
        "basis_requested": raw,
        "basis_is_diffuse": diffuse,
        "basis_auto_upgraded": False,
        "non_diffuse_anion_override": False,
        "basis_provenance_note": None,
    }


def resolve_dft_dispersion(xc: str | None, disp: str | None) -> dict[str, str]:
    """
    Resolves the dispersion treatment for an (xc, disp) pair under Method Matrix v4.

    Returns ``{"xc", "disp", "nlc"}`` where ``disp`` is the normalized Grimme key
    (``"none"`` when absent) and ``nlc`` is ``"vv10"`` for VV10 functionals
    (wB97M-V, wB97X-V) or ``""`` otherwise.

    Guard G7: VV10 functionals already contain nonlocal dispersion, so explicitly
    combining them with any Grimme dispersion (d3zero/d3bj/d4/...) double-counts
    dispersion and raises ``ValueError``.
    """
    xc_clean = str(xc or DEFAULT_DFT_XC).strip()
    disp_key = str(disp or "").strip().lower() or "none"
    is_vv10 = xc_clean.lower() in VV10_FUNCTIONALS
    if is_vv10 and disp_key != "none":
        raise ValueError(
            f"Method Matrix v4 Guard G7: xc='{xc_clean}' already includes nonlocal VV10 "
            f"dispersion; combining it with Grimme disp='{disp_key}' double-counts dispersion. "
            "Use disp='none' for wB97M-V / wB97X-V."
        )
    return {"xc": xc_clean, "disp": disp_key, "nlc": "vv10" if is_vv10 else ""}


def format_dft_method_label(xc: str | None, disp: str | None) -> str:
    """
    Formats a scientifically exact density-fitted DFT method label.

    Method Matrix v4 functionals are labeled ``DF-wB97M-V`` / ``DF-wB97X-V``
    (native VV10, Guard G7 rejects any added Grimme dispersion), ``DF-r2SCAN-D4``,
    and ``DF-B3LYP-D3BJ`` (``b3lypg`` or ``b3lyp`` + ``d3bj``).

    In PySCF 2.14 / GPU4PySCF 1.9, ``scf.dispersion.parse_dft`` blacklists the
    Lin et al. (2013) reparameterized ``wb97x_d3`` / ``wb97x-d3`` keys and
    ``pyscf-dispersion`` does not ship a ``wb97xd3`` D3(0) parameter table.
    Consequently, an explicit ``xc="wb97x"`` (Chai & Head-Gordon 2008 bare wB97X,
    Libxc ID 464, not in Method Matrix v4) paired with ``disp="d3zero"`` is labeled
    ``DF-wB97X-D3(0)`` — never mislabeled as reparameterized ``DF-wB97X-D3``.
    """
    resolved = resolve_dft_dispersion(xc, disp)
    xc_clean = resolved["xc"]
    xc_display_map = {
        "wb97x": "wB97X",
        "wb97x_v": "wB97X-V",
        "wb97x-v": "wB97X-V",
        "wb97m_v": "wB97M-V",
        "wb97m-v": "wB97M-V",
        "wb97x-d3bj": "wB97X-D3BJ",
        "wb97m-d3bj": "wB97M-D3BJ",
        "b3lyp": "B3LYP",
        "b3lypg": "B3LYP",
        "pbe0": "PBE0",
        "r2scan": "r2SCAN",
    }
    xc_label = xc_display_map.get(xc_clean.lower(), xc_clean)

    disp_key = resolved["disp"]
    if disp_key == "none":
        return f"DF-{xc_label}"

    disp_display_map = {
        "d3zero": "D3(0)",
        "d3bj": "D3BJ",
        "d4": "D4",
    }
    disp_label = disp_display_map.get(disp_key, disp_key.upper())
    return f"DF-{xc_label}-{disp_label}"


def run_pyscf_single_point(
    symbols: list[str],
    coords: np.ndarray,
    charge: int = 0,
    multiplicity: int = 1,
    basis: str | None = None,
    # Method Matrix v4: wB97M-V with native nonlocal VV10 (mf.nlc = "vv10"), no Grimme D3/D4.
    xc: str = DEFAULT_DFT_XC,
    disp: str | None = DEFAULT_DFT_DISP,
    solvent_name: str = "acetonitrile",
    eps: float | None = None,
    solvation_model: str = "pcm",
    engine: str = "cpu",
    grid_level: int = DEFAULT_DFT_GRID_LEVEL,
    nlc_grid_level: int = DEFAULT_DFT_NLC_GRID_LEVEL,
    conv_tol: float = 1e-9,
    max_cycle: int = 150,
    gas_phase_ftmw_lock: bool = False,
    auto_diffuse_anions: bool = False,
    allow_non_diffuse_anion: bool = False,
) -> dict[str, Any]:
    """
    Executes a genuine PySCF or GPU4PySCF DF-DFT + PCM/ddCOSMO single-point energy
    calculation (default: Method Matrix v4 DF-wB97M-V/def2-TZVPP for neutral/cationic
    and DF-wB97M-V/def2-TZVPPD for anionic systems, with native nonlocal VV10,
    ``mf.nlc = "vv10"``, ``mf.grids.level = 4``, ``mf.nlcgrids.level = 2``, and no
    Grimme D3/D4) and returns full electronic/solvation/dispersion/grid/basis telemetry.

    Guards enforced before any SCF work:
      - Guard G7: VV10 functionals combined with Grimme D3/D4 raise ``ValueError``.
      - Anionic diffuse basis gate: ``charge < 0`` requires a diffuse-augmented basis
        (auto-upgraded if ``auto_diffuse_anions=True``, otherwise fails closed unless
        ``allow_non_diffuse_anion=True``).
      - Pre-DFT element-aware nuclear-clash guard.
    """
    # Method Matrix v4 Guard G7: reject VV10 + Grimme dispersion double-counting
    resolved_disp = resolve_dft_dispersion(xc, disp)
    disp_norm = resolved_disp["disp"]
    nlc = resolved_disp["nlc"]

    # Anionic diffuse basis gate (fail-closed for charge < 0 with non-diffuse basis)
    basis_info = resolve_dft_basis(
        basis=basis,
        charge=int(charge),
        auto_diffuse_anions=auto_diffuse_anions,
        allow_non_diffuse_anion=allow_non_diffuse_anion,
    )
    eff_basis = str(basis_info["basis"])

    if int(grid_level) < 0:
        raise ValueError(f"grid_level must be >= 0, got {grid_level!r}.")
    if int(nlc_grid_level) < 0:
        raise ValueError(f"nlc_grid_level must be >= 0, got {nlc_grid_level!r}.")

    # Pre-DFT element-aware nuclear-clash guard (rejects collapsed MLFF geometries before SCF)
    clash_report = check_nuclear_clash(symbols, coords)
    if clash_report["has_clash"]:
        raise ValueError(
            f"Unphysical nuclear clash rejected before DFT single point: {clash_report['summary']}"
        )

    eff_solvent, eff_eps = resolve_solvent_eps(solvent_name, eps)
    phase_mode = "gas" if (solvation_model.lower() == "gas" or eff_solvent in {"gas", "vacuum"}) else solvation_model.lower()

    # Enforce phase-aware CP-FTMW lock via canonical thermo guard
    if phase_mode != "gas":
        apply_implicit_solvation_correction(
            delta_g_gas=0.0,
            solvent_name=eff_solvent,
            delta_g_solv_ts=0.0,
            delta_g_solv_reactants=0.0,
            phase=phase_mode,
            gas_phase_ftmw_lock=gas_phase_ftmw_lock,
        )

    try:
        import pyscf
        from pyscf import gto
    except ImportError as exc:
        raise RuntimeError(
            "PySCF is not installed in this Python environment. "
            "Install pyscf + pyscf-dispersion or pass --pyscf-python."
        ) from exc

    disp_version = None
    try:
        import pyscf.dispersion as pdisp

        disp_version = getattr(pdisp, "__version__", "installed")
    except ImportError:
        if disp_norm != "none":
            raise RuntimeError("pyscf-dispersion is required for Grimme D3/D4 dispersion corrections.")

    gpu4pyscf_version = None
    engine_norm = engine.strip().lower()
    if engine_norm == "gpu":
        try:
            import gpu4pyscf
            from gpu4pyscf import dft as gpu_dft

            gpu4pyscf_version = getattr(gpu4pyscf, "__version__", "installed")
        except ImportError as exc:
            raise RuntimeError("engine='gpu' requested but gpu4pyscf is not installed.") from exc
    elif engine_norm != "cpu":
        raise ValueError(f"Unsupported DFT engine '{engine}'. Expected 'cpu' or 'gpu'.")

    t0 = time.perf_counter()
    atom_spec = [[sym, [float(xyz[0]), float(xyz[1]), float(xyz[2])]] for sym, xyz in zip(symbols, coords)]
    mol = gto.Mole()
    mol.atom = atom_spec
    mol.basis = eff_basis
    mol.charge = int(charge)
    mol.spin = int(multiplicity) - 1
    mol.verbose = 0
    mol.build()

    if engine_norm == "gpu":
        if mol.spin == 0:
            mf = gpu_dft.rks.RKS(mol, xc=xc).density_fit()
        else:
            mf = gpu_dft.uks.UKS(mol, xc=xc).density_fit()
    else:
        from pyscf import dft as cpu_dft

        if mol.spin == 0:
            mf = cpu_dft.RKS(mol, xc=xc).density_fit()
        else:
            mf = cpu_dft.UKS(mol, xc=xc).density_fit()

    mf.grids.level = int(grid_level)
    mf.conv_tol = float(conv_tol)
    mf.max_cycle = int(max_cycle)

    eff_nlc_grid_level: int | None = None
    if nlc:
        # Native nonlocal VV10 correlation for wB97M-V / wB97X-V (no Grimme D3/D4, Guard G7).
        mf.nlc = nlc
        mf.nlcgrids.level = int(nlc_grid_level)
        eff_nlc_grid_level = int(nlc_grid_level)
    elif disp_norm != "none":
        # Attach explicit Grimme dispersion (e.g. d4 -> r2SCAN-D4, d3bj -> B3LYP-D3BJ).
        mf.disp = disp_norm

    if phase_mode == "pcm":
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = eff_eps
    elif phase_mode == "ddcosmo":
        mf = mf.ddCOSMO()
        mf.with_solvent.eps = eff_eps
    elif phase_mode != "gas":
        raise ValueError(f"Unsupported solvation_model '{solvation_model}'. Expected 'pcm', 'ddcosmo', or 'gas'.")

    e_tot = float(mf.kernel())
    converged = bool(mf.converged)

    # Second-order Newton-Raphson SCF retry if first DIIS run did not converge
    if not converged and engine_norm == "cpu":
        mf_nr = mf.newton()
        e_tot = float(mf_nr.kernel())
        converged = bool(mf_nr.converged)
        mf = mf_nr

    wall_s = time.perf_counter() - t0
    summary = getattr(mf, "scf_summary", {}) or {}
    e_disp = summary.get("dispersion", 0.0)
    if hasattr(e_disp, "item"):
        e_disp = float(e_disp.item())
    else:
        e_disp = float(e_disp) if e_disp is not None else 0.0

    e_solv = summary.get("e_solvent", 0.0)
    if hasattr(e_solv, "item"):
        e_solv = float(e_solv.item())
    else:
        e_solv = float(e_solv) if e_solv is not None else 0.0

    return {
        "engine": engine_norm,
        "converged": converged,
        "e_tot_ha": e_tot,
        "e_solvent_ha": e_solv,
        "e_dispersion_ha": e_disp,
        "e_scf_no_disp_ha": float(e_tot - e_disp),
        "basis": eff_basis,
        "basis_requested": basis_info["basis_requested"],
        "basis_is_diffuse": bool(basis_info["basis_is_diffuse"]),
        "basis_auto_upgraded": bool(basis_info["basis_auto_upgraded"]),
        "non_diffuse_anion_override": bool(basis_info["non_diffuse_anion_override"]),
        "basis_provenance_note": basis_info["basis_provenance_note"],
        "xc": xc,
        "disp": disp_norm,
        "nlc": nlc or "none",
        "method_label": format_dft_method_label(xc, disp_norm),
        "solvation_model": phase_mode,
        "solvent_name": eff_solvent,
        "eps": eff_eps,
        "grid_level": int(grid_level),
        "nlc_grid_level": eff_nlc_grid_level,
        "n_ao": int(mol.nao_nr()),
        "n_electrons": int(mol.nelectron),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "min_interatomic_dist_ang": clash_report["min_dist_ang"],
        "pyscf_version": getattr(pyscf, "__version__", "unknown"),
        "dispersion_version": disp_version,
        "gpu4pyscf_version": gpu4pyscf_version,
        "wall_seconds": round(wall_s, 3),
    }


# =============================================================================
# 4. Parallel DFT Shard Merging, Stationary Table & rxn_export_v1 Export
# =============================================================================


def merge_dft_shards(
    *,
    mlff_dir: str | Path,
    dft_shards_dir: str | Path,
    output_dir: str | Path | None = None,
    expected_states: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """
    Merges per-state parallel DFT shard files (`dft_state_<state>.json`) into the
    canonical `dft_stage.json` payload matching serial `--stage dft` / `--stage all`.

    Discovers shards both directly inside `dft_shards_dir` and recursively inside
    subdirectories (e.g. GitHub Actions `download-artifact` per-shard folders).
    Fails closed if any required state shard is missing or has a charge/multiplicity
    mismatch against `mlff_stage.json`.
    """
    mlff_base = Path(mlff_dir)
    shards_base = Path(dft_shards_dir)
    mlff_json_path = mlff_base / "mlff_stage.json"
    if not mlff_json_path.is_file():
        raise FileNotFoundError(f"mlff_stage.json not found in {mlff_base}.")
    mlff_data = json.loads(mlff_json_path.read_text(encoding="utf-8"))

    if expected_states is not None:
        active_states = tuple(str(s) for s in expected_states)
    else:
        pts = mlff_data.get("stationary_points")
        if not pts:
            raise ValueError(f"mlff_stage.json in {mlff_base} is missing 'stationary_points'.")
        active_states = tuple(str(s) for s in pts)

    if not shards_base.is_dir():
        raise FileNotFoundError(f"DFT shards directory not found: {shards_base}.")

    expected_charge = int(mlff_data["charge"])
    expected_mult = int(mlff_data["multiplicity"])

    discovered: dict[str, Path] = {}
    for st in active_states:
        direct = shards_base / f"dft_state_{st}.json"
        if direct.is_file():
            discovered[st] = direct
            continue
        matches = sorted(p for p in shards_base.rglob(f"dft_state_{st}.json") if p.is_file())
        if len(matches) == 1:
            discovered[st] = matches[0]
        elif len(matches) > 1:
            raise ValueError(
                f"Ambiguous duplicate DFT shard files for state '{st}' in {shards_base}: "
                f"{[str(m) for m in matches]}"
            )

    missing = [st for st in active_states if st not in discovered]
    if missing:
        raise FileNotFoundError(
            f"Missing DFT shard file(s) in {shards_base} for state(s) {missing}. "
            f"Expected files named dft_state_<state>.json for all states {list(active_states)}."
        )

    dft_results: dict[str, Any] = {}
    cpu_benchmarks: dict[str, Any] = {}
    shard_files: dict[str, str] = {}
    engines_seen: list[str] = []

    for st in active_states:
        shard_path = discovered[st]
        shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
        shard_state = str(shard_data.get("state_name") or st)
        if shard_state != st:
            raise ValueError(
                f"DFT shard {shard_path} declares state_name='{shard_state}' but was loaded for '{st}'."
            )
        if "charge" in shard_data and int(shard_data["charge"]) != expected_charge:
            raise ValueError(
                f"DFT shard {shard_path} charge={shard_data['charge']} mismatches "
                f"mlff_stage.json charge={expected_charge}."
            )
        if "multiplicity" in shard_data and int(shard_data["multiplicity"]) != expected_mult:
            raise ValueError(
                f"DFT shard {shard_path} multiplicity={shard_data['multiplicity']} mismatches "
                f"mlff_stage.json multiplicity={expected_mult}."
            )
        if "dft_result" not in shard_data or not isinstance(shard_data["dft_result"], dict):
            raise ValueError(f"DFT shard {shard_path} missing required 'dft_result' object.")

        dft_results[st] = shard_data["dft_result"]
        if shard_data.get("cpu_benchmark") is not None:
            cpu_benchmarks[st] = shard_data["cpu_benchmark"]
        shard_eng = str(shard_data.get("dft_engine") or shard_data["dft_result"].get("engine") or "cpu")
        if shard_eng not in engines_seen:
            engines_seen.append(shard_eng)
        shard_files[st] = shard_path.relative_to(shards_base).as_posix()

    eff_engine = engines_seen[0] if len(engines_seen) == 1 else "both"
    payload: dict[str, Any] = {
        "dft_engine": eff_engine,
        "stationary_points": list(active_states),
        "dft_results": dft_results,
        "cpu_benchmarks": cpu_benchmarks,
        "merged_from_shards": True,
        "shard_files": shard_files,
    }

    if output_dir is not None:
        out_base = Path(output_dir)
        out_base.mkdir(parents=True, exist_ok=True)
        (out_base / "dft_stage.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    return payload


def assemble_and_export_profile(
    output_dir: str | Path,
    case_name: str,
    reaction_equation: str,
    states_data: dict[str, dict[str, Any]],
    stoich_report: dict[str, Any],
    irc_reports: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Assembles relative energies (Delta E, ZPE, Delta H, Delta G_RRHO, Delta G_qRRHO)
    strictly from raw Hartree totals, exports converged XYZs, stationary_table.csv,
    stationary_table.md, results.json, rxn_export_v1/ (cochem.rxn-export/1), and
    manifest_sha256.json.

    Any unconverged state, unphysical geometry, failed tiered-G3 saddle, or
    disconnected IRC is explicitly flagged — NEVER printed as CONVERGED or fabricated.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    xyz_dir = out / "geometries"
    xyz_dir.mkdir(parents=True, exist_ok=True)

    requested_order = metadata.get("stationary_points")
    if requested_order:
        ordered_states = [s for s in requested_order if s in states_data]
    elif set(states_data.keys()) == set(ELEMENTARY_STATIONARY_STATES):
        ordered_states = list(ELEMENTARY_STATIONARY_STATES)
    else:
        ordered_states = [s for s in STATIONARY_STATES if s in states_data]
    for s in states_data:
        if s not in ordered_states:
            ordered_states.append(s)

    pathway_mode = str(
        metadata.get("pathway_mode")
        or ("elementary_3pt" if ordered_states == list(ELEMENTARY_STATIONARY_STATES) else "stepwise_5pt")
    )
    input_mode = str(metadata.get("input_mode") or "5pt_explicit")

    # Always verify live assembled coordinates before exporting ts_polished.xyz or energies
    # (never trust cached DFT dicts over the actual coordinates on disk).
    unphysical_geometries: dict[str, Any] = {}
    for st in ordered_states:
        entry = states_data[st]
        clash_info = check_nuclear_clash(
            entry["symbols"], np.asarray(entry["coords"], dtype=np.float64)
        )
        if clash_info["has_clash"]:
            unphysical_geometries[st] = clash_info

    # Export converged XYZs
    xyz_paths: dict[str, Path] = {}
    for st in ordered_states:
        entry = states_data[st]
        e_label = (
            "FAILED_UNPHYSICAL_GEOMETRY"
            if st in unphysical_geometries
            else entry.get("dft", {}).get("e_tot_ha", "PENDING")
        )
        comment = (
            f"{case_name} | {st} | Q={stoich_report['charge']} M={stoich_report['multiplicity']} "
            f"| E_DFT_Ha={e_label}"
        )
        p = write_xyz(xyz_dir / f"{st}.xyz", entry["symbols"], np.asarray(entry["coords"], dtype=np.float64), comment)
        xyz_paths[st] = p

    # Export top-level ts_polished.xyz ONLY when the primary TS passes nuclear-clash verification
    ts_states = [s for s in ordered_states if s.upper().startswith("TS")]
    primary_ts_state: str | None = None
    if "TS" in states_data:
        primary_ts_state = "TS"
    elif ts_states:
        def _ts_sort_energy(st_name: str) -> float:
            d = states_data[st_name].get("dft", {})
            if (
                st_name not in unphysical_geometries
                and d.get("converged")
                and "e_tot_ha" in d
                and d["e_tot_ha"] is not None
                and math.isfinite(float(d["e_tot_ha"]))
            ):
                return float(d["e_tot_ha"])
            h = states_data[st_name].get("hessian", {})
            return float(h.get("aimnet2_energy_ha", float("-inf")))

        primary_ts_state = max(ts_states, key=_ts_sort_energy)

    ts_polished_path: Path | None = None
    ts_polished_rejected_reason: str | None = None
    if primary_ts_state is not None:
        if primary_ts_state in unphysical_geometries:
            ts_polished_rejected_reason = (
                f"Primary TS state '{primary_ts_state}' failed nuclear-clash verification: "
                f"{unphysical_geometries[primary_ts_state]['summary']}"
            )
            stale_ts = out / "ts_polished.xyz"
            if stale_ts.is_file():
                stale_ts.unlink()
        else:
            ts_entry = states_data[primary_ts_state]
            ts_thermo = ts_entry.get("hessian", {}).get("thermo", {})
            ts_imag_list = ts_thermo.get("imag_freqs_cm1", [])
            ts_imag_lbl = f"{ts_imag_list[0]:.2f} cm^-1" if ts_imag_list else "none"
            ts_comment = (
                f"{case_name} | {primary_ts_state} ({pathway_mode}) | Q={stoich_report['charge']} "
                f"M={stoich_report['multiplicity']} | N_imag={ts_thermo.get('n_imag', -1)} ({ts_imag_lbl}) "
                f"| E_DFT_Ha={ts_entry.get('dft', {}).get('e_tot_ha', 'PENDING')}"
            )
            ts_polished_path = write_xyz(
                out / "ts_polished.xyz",
                ts_entry["symbols"],
                np.asarray(ts_entry["coords"], dtype=np.float64),
                ts_comment,
            )

    # Reference state R & phase / standard-state resolution
    ref = states_data.get("R", {})
    ref_dft = ref.get("dft", {})
    ref_thermo = ref.get("hessian", {}).get("thermo", {})
    eff_temp_k = float(metadata.get("temp_k", ref_thermo.get("temp_k", 298.15)))
    eff_pressure_atm = float(metadata.get("pressure_atm", ref_thermo.get("pressure_atm", 1.0)))

    solv_model_meta = str(
        metadata.get("solvation_model") or ref_dft.get("solvation_model") or "pcm"
    ).strip().lower()
    solv_name_meta = str(
        metadata.get("solvent_name") or ref_dft.get("solvent_name") or "acetonitrile"
    ).strip().lower()
    raw_phase_mode = (
        "gas" if (solv_model_meta == "gas" or solv_name_meta in {"gas", "vacuum"}) else solv_model_meta
    )
    phase_mode, standard_state = resolve_standard_state(
        metadata.get("standard_state"), raw_phase_mode
    )
    ss_shift_1mol_kcal = compute_standard_state_shift_kcal(
        temp_k=eff_temp_k, pressure_atm=eff_pressure_atm, delta_n=1.0
    )
    ss_shift_1mol_ha = ss_shift_1mol_kcal * KCAL_TO_HARTREE
    geometry_phase_caveat = GEOMETRY_PHASE_CAVEAT if phase_mode != "gas" else None

    resolved_molecularity = infer_state_molecularity(
        states_data,
        explicit_molecularity=metadata.get("state_molecularity"),
    )

    def _state_n_molecules(st_name: str, st_entry: dict[str, Any]) -> int:
        if st_name in resolved_molecularity:
            return resolved_molecularity[st_name]
        raw_n = st_entry.get("n_molecules", 1)
        return max(int(raw_n), 1)

    n_mol_ref = _state_n_molecules("R", ref)
    ref_converged = bool(ref_dft.get("converged", False)) and ("R" not in unphysical_geometries)
    ref_e_ha = float(ref_dft["e_tot_ha"]) if ref_converged else float("nan")
    ref_h_ha = (ref_e_ha + float(ref_thermo["h_corr_ha"])) if (ref_converged and "h_corr_ha" in ref_thermo) else float("nan")

    ref_g_rrho_1atm_corr_ha = (
        float(ref_thermo["g_corr_rrho_1atm_ha"])
        if "g_corr_rrho_1atm_ha" in ref_thermo
        else (float(ref_thermo["g_corr_rrho_ha"]) if "g_corr_rrho_ha" in ref_thermo else float("nan"))
    )
    ref_g_qrrho_1atm_corr_ha = (
        float(ref_thermo["g_corr_qrrho_1atm_ha"])
        if "g_corr_qrrho_1atm_ha" in ref_thermo
        else (float(ref_thermo["g_corr_qrrho_ha"]) if "g_corr_qrrho_ha" in ref_thermo else float("nan"))
    )
    ref_g_rrho_1atm_ha = (ref_e_ha + ref_g_rrho_1atm_corr_ha) if (ref_converged and math.isfinite(ref_g_rrho_1atm_corr_ha)) else float("nan")
    ref_g_qrrho_1atm_ha = (ref_e_ha + ref_g_qrrho_1atm_corr_ha) if (ref_converged and math.isfinite(ref_g_qrrho_1atm_corr_ha)) else float("nan")

    ts_diag_meta = metadata.get("ts_diagnostics") if isinstance(metadata.get("ts_diagnostics"), dict) else {}
    mlff_status_meta = (
        metadata.get("stationary_point_status")
        if isinstance(metadata.get("stationary_point_status"), dict)
        else {}
    )
    ts_endpoint_pairs: dict[str, tuple[str, str]] = {
        "TS": ("R", "P"),
        "TS1": ("R", "Int_tet"),
        "TS2": ("Int_tet", "P"),
    }

    rows: list[dict[str, Any]] = []
    barriers_summary: dict[str, dict[str, Any]] = {}
    stationary_point_status: dict[str, dict[str, Any]] = {}
    rxn_export_states: dict[str, dict[str, Any]] = {}
    ts_g3_evals: dict[str, dict[str, Any]] = {}

    for st in ordered_states:
        entry = states_data[st]
        dft = entry.get("dft", {})
        hess = entry.get("hessian", {})
        thermo = hess.get("thermo", {})
        has_live_clash = st in unphysical_geometries
        conv = bool(dft.get("converged", False)) and (not has_live_clash)
        n_mol_st = _state_n_molecules(st, entry)
        delta_n = n_mol_st - n_mol_ref
        is_ts = st.upper().startswith("TS")

        e_ha = float(dft["e_tot_ha"]) if conv else float("nan")
        zpe_ha = float(thermo["zpe_ha"]) if "zpe_ha" in thermo else float("nan")
        h_corr_ha = float(thermo["h_corr_ha"]) if "h_corr_ha" in thermo else float("nan")
        g_rrho_1atm_corr_ha = (
            float(thermo["g_corr_rrho_1atm_ha"])
            if "g_corr_rrho_1atm_ha" in thermo
            else (float(thermo["g_corr_rrho_ha"]) if "g_corr_rrho_ha" in thermo else float("nan"))
        )
        g_qrrho_1atm_corr_ha = (
            float(thermo["g_corr_qrrho_1atm_ha"])
            if "g_corr_qrrho_1atm_ha" in thermo
            else (float(thermo["g_corr_qrrho_ha"]) if "g_corr_qrrho_ha" in thermo else float("nan"))
        )

        h_tot_ha = e_ha + h_corr_ha if (conv and math.isfinite(h_corr_ha)) else float("nan")
        g_rrho_1atm_ha = e_ha + g_rrho_1atm_corr_ha if (conv and math.isfinite(g_rrho_1atm_corr_ha)) else float("nan")
        g_qrrho_1atm_ha = e_ha + g_qrrho_1atm_corr_ha if (conv and math.isfinite(g_qrrho_1atm_corr_ha)) else float("nan")
        g_rrho_1M_ha = g_rrho_1atm_ha + (n_mol_st * ss_shift_1mol_ha) if math.isfinite(g_rrho_1atm_ha) else float("nan")
        g_qrrho_1M_ha = g_qrrho_1atm_ha + (n_mol_st * ss_shift_1mol_ha) if math.isfinite(g_qrrho_1atm_ha) else float("nan")

        g_rrho_ha = g_rrho_1M_ha if standard_state == "1M_solution" else g_rrho_1atm_ha
        g_qrrho_ha = g_qrrho_1M_ha if standard_state == "1M_solution" else g_qrrho_1atm_ha

        de_kcal = (e_ha - ref_e_ha) * HARTREE_TO_KCAL if (conv and ref_converged) else float("nan")
        dh_kcal = (h_tot_ha - ref_h_ha) * HARTREE_TO_KCAL if (math.isfinite(h_tot_ha) and math.isfinite(ref_h_ha)) else float("nan")
        dg_rrho_1atm_kcal = (g_rrho_1atm_ha - ref_g_rrho_1atm_ha) * HARTREE_TO_KCAL if (math.isfinite(g_rrho_1atm_ha) and math.isfinite(ref_g_rrho_1atm_ha)) else float("nan")
        dg_qrrho_1atm_kcal = (g_qrrho_1atm_ha - ref_g_qrrho_1atm_ha) * HARTREE_TO_KCAL if (math.isfinite(g_qrrho_1atm_ha) and math.isfinite(ref_g_qrrho_1atm_ha)) else float("nan")

        net_ss_shift_kcal = float(delta_n) * ss_shift_1mol_kcal
        dg_rrho_1M_kcal = (dg_rrho_1atm_kcal + net_ss_shift_kcal) if math.isfinite(dg_rrho_1atm_kcal) else float("nan")
        dg_qrrho_1M_kcal = (dg_qrrho_1atm_kcal + net_ss_shift_kcal) if math.isfinite(dg_qrrho_1atm_kcal) else float("nan")

        dg_rrho_kcal = dg_rrho_1M_kcal if standard_state == "1M_solution" else dg_rrho_1atm_kcal
        dg_qrrho_kcal = dg_qrrho_1M_kcal if standard_state == "1M_solution" else dg_qrrho_1atm_kcal

        imag_freqs = thermo.get("imag_freqs_cm1", []) if isinstance(thermo, dict) else []
        n_imag = int(thermo.get("n_imag", -1)) if thermo else -1
        imag_freq_num: float | None = float(imag_freqs[0]) if imag_freqs else None
        imag_str = f"{imag_freq_num:.2f}" if imag_freq_num is not None else "0.00"

        # Top forming/breaking bond distance if TS (prefer C-O for acyl/carbonate, else top heavy-atom pair)
        top_co = ""
        active_atom_indices: list[int] | None = None
        active_atom_source: str | None = None
        bond_activity = hess.get("imag_mode_bond_activity", [])
        for item in bond_activity:
            if item.get("elements") == ["C", "O"]:
                top_co = f"{item['label']}={item['distance_ang']:.3f}A"
                if isinstance(item.get("atoms"), list) and len(item["atoms"]) == 2:
                    active_atom_indices = [int(item["atoms"][0]), int(item["atoms"][1])]
                    active_atom_source = "hessian_imag_mode"
                break
        if not top_co and bond_activity:
            for item in bond_activity:
                if "H" not in item.get("elements", []):
                    top_co = f"{item['label']}={item['distance_ang']:.3f}A"
                    if isinstance(item.get("atoms"), list) and len(item["atoms"]) == 2:
                        active_atom_indices = [int(item["atoms"][0]), int(item["atoms"][1])]
                        active_atom_source = "hessian_imag_mode"
                    break
            if not top_co:
                item0 = bond_activity[0]
                top_co = f"{item0['label']}={item0['distance_ang']:.3f}A"
                if isinstance(item0.get("atoms"), list) and len(item0["atoms"]) == 2:
                    active_atom_indices = [int(item0["atoms"][0]), int(item0["atoms"][1])]
                    active_atom_source = "hessian_imag_mode"

        st_diag = ts_diag_meta.get(st) if isinstance(ts_diag_meta.get(st), dict) else {}
        st_mlff = mlff_status_meta.get(st) if isinstance(mlff_status_meta.get(st), dict) else {}
        st_irc = irc_reports.get(st) if isinstance(irc_reports, dict) and isinstance(irc_reports.get(st), dict) else None

        if "gradient_converged" in st_mlff and isinstance(st_mlff["gradient_converged"], bool):
            grad_conv = st_mlff["gradient_converged"]
        elif "gradient_converged" in st_diag and isinstance(st_diag["gradient_converged"], bool):
            grad_conv = st_diag["gradient_converged"]
        else:
            grad_conv = True

        irc_connected_strict: bool | None = None
        if st_irc is not None and "connected_strict" in st_irc and isinstance(st_irc["connected_strict"], bool):
            irc_connected_strict = st_irc["connected_strict"]
        elif "irc_connected_strict" in st_mlff and isinstance(st_mlff["irc_connected_strict"], bool):
            irc_connected_strict = st_mlff["irc_connected_strict"]
        elif "irc_connected_strict" in st_diag and isinstance(st_diag["irc_connected_strict"], bool):
            irc_connected_strict = st_diag["irc_connected_strict"]

        active_bond_verified: bool | None = None
        active_bond_delta_ang: float | None = None
        if is_ts:
            if isinstance(st_mlff.get("active_bond_displacement_verified"), bool):
                active_bond_verified = st_mlff["active_bond_displacement_verified"]
                if st_mlff.get("active_bond_delta_ang") is not None:
                    active_bond_delta_ang = float(st_mlff["active_bond_delta_ang"])
                if active_atom_indices is None and isinstance(st_mlff.get("active_atom_indices"), list):
                    active_atom_indices = [int(a) for a in st_mlff["active_atom_indices"]]
                    active_atom_source = str(st_mlff.get("active_atom_indices_source") or "mlff_stage")
            elif isinstance(st_diag.get("active_bond_displacement_verified"), bool):
                active_bond_verified = st_diag["active_bond_displacement_verified"]
                ab_blob = st_diag.get("active_bond_displacement")
                if isinstance(ab_blob, dict):
                    if ab_blob.get("max_reactive_bond_delta_ang") is not None:
                        active_bond_delta_ang = float(ab_blob["max_reactive_bond_delta_ang"])
                    if active_atom_indices is None and isinstance(ab_blob.get("active_pair"), list):
                        active_atom_indices = [int(a) for a in ab_blob["active_pair"]]
                        active_atom_source = str(ab_blob.get("source") or "ts_diagnostics")
            else:
                ep_a = st_irc.get("endpoint_a_coords") if st_irc is not None else None
                ep_b = st_irc.get("endpoint_b_coords") if st_irc is not None else None
                if ep_a is None or ep_b is None:
                    pair_names = ts_endpoint_pairs.get(st)
                    if pair_names and pair_names[0] in states_data and pair_names[1] in states_data:
                        ep_a = states_data[pair_names[0]]["coords"]
                        ep_b = states_data[pair_names[1]]["coords"]
                ab_eval = verify_active_bond_displacement(
                    entry["symbols"],
                    ts_coords=np.asarray(entry["coords"], dtype=np.float64),
                    imag_mode_cart=np.asarray(hess["imag_mode_cart"], dtype=np.float64)
                    if hess.get("imag_mode_cart") is not None
                    else None,
                    endpoint_a_coords=np.asarray(ep_a, dtype=np.float64) if ep_a is not None else None,
                    endpoint_b_coords=np.asarray(ep_b, dtype=np.float64) if ep_b is not None else None,
                )
                active_bond_verified = bool(ab_eval["verified"])
                active_bond_delta_ang = float(ab_eval["max_reactive_bond_delta_ang"])
                if active_atom_indices is None and isinstance(ab_eval.get("active_pair"), list):
                    active_atom_indices = [int(a) for a in ab_eval["active_pair"]]
                    active_atom_source = str(ab_eval.get("source") or "geometric_delta")

            g3_eval = evaluate_tiered_g3_saddle(
                n_imag=n_imag if n_imag >= 0 else None,
                imag_freq_cm1=imag_freq_num,
                gradient_converged=grad_conv,
                geometry_valid=not has_live_clash,
                irc_connected_strict=irc_connected_strict,
                active_bond_displacement_verified=active_bond_verified,
            )
            ts_g3_evals[st] = g3_eval
            upstream_unphysical = (
                st_diag.get("status") == "FAILED_UNPHYSICAL_GEOMETRY"
                or st_mlff.get("status") == "FAILED_UNPHYSICAL_GEOMETRY"
            )
            upstream_failed_saddle = (
                st_diag.get("status") == "FAILED_SADDLE_CONVERGENCE"
                or st_mlff.get("status") == "FAILED_SADDLE_CONVERGENCE"
                or st_diag.get("ts_saddle_valid") is False
                or st_mlff.get("ts_saddle_valid") is False
                or st_diag.get("is_first_order_saddle") is False
                or st_mlff.get("is_first_order_saddle") is False
            )
            ts_saddle_valid_st = bool(g3_eval["ts_saddle_valid"] and not upstream_failed_saddle and not upstream_unphysical)
            is_first_order_saddle_st = ts_saddle_valid_st
            mlff_status_str = (
                "FAILED_UNPHYSICAL_GEOMETRY"
                if (has_live_clash or upstream_unphysical)
                else ("CONVERGED_FIRST_ORDER_SADDLE" if ts_saddle_valid_st else "FAILED_SADDLE_CONVERGENCE")
            )
            # Honest saddle status propagation (UX-58, UX-81):
            # NEVER report CONVERGED when MLFF reports FAILED_SADDLE_CONVERGENCE or irc_connected_strict == False.
            if has_live_clash or upstream_unphysical:
                row_status = "FAILED_UNPHYSICAL_GEOMETRY"
            elif not ts_saddle_valid_st:
                row_status = "FAILED_SADDLE_CONVERGENCE"
            elif irc_connected_strict is False:
                row_status = "FAILED_IRC_DISCONNECTED"
            elif conv:
                row_status = "CONVERGED"
            else:
                row_status = str(dft.get("status") or "PENDING")
            g3_tier_val: str | None = str(g3_eval["g3_tier"])
            g3_reason_val: str | None = str(g3_eval["g3_gate_reason"])
        else:
            upstream_unphysical = st_mlff.get("status") == "FAILED_UNPHYSICAL_GEOMETRY"
            ts_saddle_valid_st = None
            is_first_order_saddle_st = False
            g3_tier_val = None
            g3_reason_val = None
            if has_live_clash or upstream_unphysical:
                mlff_status_str = "FAILED_UNPHYSICAL_GEOMETRY"
                row_status = "FAILED_UNPHYSICAL_GEOMETRY"
            elif n_imag > 0:
                mlff_status_str = "FAILED_MINIMUM_IMAGINARY_MODE"
                row_status = "FAILED_MINIMUM_IMAGINARY_MODE"
            elif conv:
                mlff_status_str = str(st_mlff.get("status") or "CONVERGED_MINIMUM")
                row_status = "CONVERGED"
            else:
                mlff_status_str = str(st_mlff.get("status") or "CONVERGED_MINIMUM")
                row_status = str(dft.get("status") or "PENDING")

        stationary_point_status[st] = {
            "status": row_status,
            "mlff_status": mlff_status_str,
            "gradient_converged": bool(grad_conv),
            "geometry_valid": not has_live_clash,
            "is_first_order_saddle": bool(is_first_order_saddle_st),
            "n_imag": n_imag,
            "imag_freq_cm1": imag_freq_num,
            "irc_connected_strict": irc_connected_strict,
            "active_bond_displacement_verified": active_bond_verified,
            "ts_saddle_valid": ts_saddle_valid_st,
            "g3_tier": g3_tier_val,
            "g3_gate_reason": g3_reason_val,
            "active_atom_indices": active_atom_indices if is_ts else None,
            "active_atom_indices_source": active_atom_source if is_ts else None,
            "active_bond_delta_ang": active_bond_delta_ang,
        }

        rxn_export_entry: dict[str, Any] = {
            "xyz_relpath": f"rxn_export_v1/{st}.xyz",
            "status": row_status,
            "mlff_status": mlff_status_str,
            "gradient_converged": bool(grad_conv),
            "is_first_order_saddle": bool(is_first_order_saddle_st),
            "n_imag": n_imag if n_imag >= 0 else "PENDING",
            "imag_freq_cm1": imag_freq_num,
            "nu_imag_cm1": imag_freq_num,
            "irc_connected_strict": irc_connected_strict,
            "active_bond_displacement_verified": active_bond_verified,
            "ts_saddle_valid": ts_saddle_valid_st,
            "g3_tier": g3_tier_val,
            "g3_gate_reason": g3_reason_val,
            "e_dft_ha": float(e_ha) if math.isfinite(e_ha) else "PENDING",
            "delta_e_kcal": round(float(de_kcal), 4) if math.isfinite(de_kcal) else "PENDING",
            "delta_h_kcal": round(float(dh_kcal), 4) if math.isfinite(dh_kcal) else "PENDING",
            "delta_g_1atm_kcal_mol": round(float(dg_qrrho_1atm_kcal), 4) if math.isfinite(dg_qrrho_1atm_kcal) else "PENDING",
            "delta_g_1M_kcal_mol": round(float(dg_qrrho_1M_kcal), 4) if math.isfinite(dg_qrrho_1M_kcal) else "PENDING",
        }
        if is_ts:
            if active_atom_indices is not None:
                rxn_export_entry["active_atom_indices"] = active_atom_indices
                rxn_export_entry["active_atom_indices_source"] = active_atom_source
            if active_bond_delta_ang is not None:
                ab_round = round(float(active_bond_delta_ang), 5)
                rxn_export_entry["active_bond_delta_ang"] = ab_round
                rxn_export_entry["active_bond_displacement_angstrom"] = ab_round
        rxn_export_states[st] = rxn_export_entry

        rows.append(
            {
                "state": st,
                "status": row_status,
                "n_atoms": stoich_report["n_atoms"],
                "charge": stoich_report["charge"],
                "multiplicity": stoich_report["multiplicity"],
                "n_molecules": n_mol_st,
                "delta_n": delta_n,
                "n_imag": n_imag,
                "imag_freq_cm1": imag_str,
                "forming_breaking_co": top_co,
                "e_dft_ha": f"{e_ha:.10f}" if math.isfinite(e_ha) else "NaN",
                "zpe_ha": f"{zpe_ha:.10f}" if math.isfinite(zpe_ha) else "NaN",
                "h_tot_ha": f"{h_tot_ha:.10f}" if math.isfinite(h_tot_ha) else "NaN",
                "g_rrho_ha": f"{g_rrho_ha:.10f}" if math.isfinite(g_rrho_ha) else "NaN",
                "g_qrrho_ha": f"{g_qrrho_ha:.10f}" if math.isfinite(g_qrrho_ha) else "NaN",
                "delta_e_kcal": f"{de_kcal:.4f}" if math.isfinite(de_kcal) else "NaN",
                "delta_h_kcal": f"{dh_kcal:.4f}" if math.isfinite(dh_kcal) else "NaN",
                "delta_g_rrho_kcal": f"{dg_rrho_kcal:.4f}" if math.isfinite(dg_rrho_kcal) else "NaN",
                "delta_g_qrrho_kcal": f"{dg_qrrho_kcal:.4f}" if math.isfinite(dg_qrrho_kcal) else "NaN",
                "delta_g_1atm_kcal_mol": f"{dg_qrrho_1atm_kcal:.4f}" if math.isfinite(dg_qrrho_1atm_kcal) else "NaN",
                "delta_g_1M_kcal_mol": f"{dg_qrrho_1M_kcal:.4f}" if math.isfinite(dg_qrrho_1M_kcal) else "NaN",
                "delta_g_rrho_1atm_kcal_mol": f"{dg_rrho_1atm_kcal:.4f}" if math.isfinite(dg_rrho_1atm_kcal) else "NaN",
                "delta_g_rrho_1M_kcal_mol": f"{dg_rrho_1M_kcal:.4f}" if math.isfinite(dg_rrho_1M_kcal) else "NaN",
                "standard_state": standard_state,
                "dft_wall_s": dft.get("wall_seconds", "NaN"),
                "dft_engine": dft.get("engine", "PENDING"),
            }
        )
        if is_ts:
            barriers_summary[st] = {
                "status": row_status,
                "ts_saddle_valid": ts_saddle_valid_st,
                "g3_tier": g3_tier_val,
                "g3_gate_reason": g3_reason_val,
                "irc_connected_strict": irc_connected_strict,
                "active_bond_displacement_verified": active_bond_verified,
                "delta_n": delta_n,
                "standard_state": standard_state,
                "standard_state_shift_net_kcal_mol": float(net_ss_shift_kcal),
                "delta_g_1atm_kcal_mol": float(dg_qrrho_1atm_kcal) if math.isfinite(dg_qrrho_1atm_kcal) else None,
                "delta_g_1M_kcal_mol": float(dg_qrrho_1M_kcal) if math.isfinite(dg_qrrho_1M_kcal) else None,
                "delta_g_rrho_1atm_kcal_mol": float(dg_rrho_1atm_kcal) if math.isfinite(dg_rrho_1atm_kcal) else None,
                "delta_g_rrho_1M_kcal_mol": float(dg_rrho_1M_kcal) if math.isfinite(dg_rrho_1M_kcal) else None,
                "geometry_phase_caveat": geometry_phase_caveat,
            }

    # Write stationary_table.csv (pure LF)
    csv_path = out / "stationary_table.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # Write stationary_table.md (pure LF)
    n_pts = len(ordered_states)
    dft_method_label = format_dft_method_label(
        str(metadata.get("xc") or DEFAULT_DFT_XC),
        str(metadata.get("disp") or DEFAULT_DFT_DISP),
    )
    charge_int = int(stoich_report.get("charge", 0))
    default_display_basis = DEFAULT_ANION_DFT_BASIS if charge_int < 0 else DEFAULT_DFT_BASIS
    display_basis = str(metadata.get("basis") or default_display_basis)
    basis_downgrade = is_basis_downgrade(display_basis, charge=charge_int)

    ts_all_first_order = bool(
        ts_states
        and all(int(states_data[st].get("hessian", {}).get("thermo", {}).get("n_imag", -1)) == 1 for st in ts_states)
        and not any(st in unphysical_geometries for st in ts_states)
    )
    ts_all_tiered_g3_valid = bool(
        ts_states and all(stationary_point_status[st]["ts_saddle_valid"] is True for st in ts_states)
    )
    minima_states = [st for st in ordered_states if not st.upper().startswith("TS")]
    minima_all_valid = all(
        stationary_point_status[st]["n_imag"] == 0 and st not in unphysical_geometries
        for st in minima_states
    )
    irc_bools = [
        stationary_point_status[st]["irc_connected_strict"]
        for st in ts_states
        if isinstance(stationary_point_status[st]["irc_connected_strict"], bool)
    ]
    all_irc_connected: bool | None = all(irc_bools) if irc_bools else None
    strict_gate_passed = bool(
        (
            metadata.get("mlff_gate_strict_passed")
            if isinstance(metadata.get("mlff_gate_strict_passed"), bool)
            else True
        )
        and ts_all_tiered_g3_valid
        and minima_all_valid
    )
    allow_unconverged_dft = bool(metadata.get("allow_unconverged_dft", False))
    gate_overridden = bool(
        metadata.get("gate_overridden", False)
        or (allow_unconverged_dft and (not strict_gate_passed or all_irc_connected is False))
    )
    dft_gate_passed = bool(
        metadata.get("dft_gate_passed")
        if isinstance(metadata.get("dft_gate_passed"), bool)
        else (strict_gate_passed or allow_unconverged_dft)
    )
    publication_eligible = bool(
        (not gate_overridden)
        and strict_gate_passed
        and (all_irc_connected is not False)
        and (not basis_downgrade)
    )

    md_lines = [
        f"# {case_name} — {n_pts}-Stationary-Point Reaction Profile",
        "",
    ]
    if gate_overridden:
        md_lines.extend(
            [
                "> **WARNING — MLFF SADDLE GATE OVERRIDDEN (`gate_overridden: true`, `publication_eligible: false`):** "
                "This run bypassed the Tiered G3 saddle/minimum gate (`allow_unconverged_dft=true`). "
                "Results are for diagnostic/teaching inspection ONLY and MUST NOT enter publication tables.",
                "",
            ]
        )
    md_lines.extend(
        [
            f"- **Reaction:** `{reaction_equation}`",
            f"- **Pathway Mode:** `{pathway_mode}` (`{input_mode}`)",
            f"- **Formula / Charge / Spin:** `{stoich_report['formula']}` ({stoich_report['n_atoms']} atoms, Q = {stoich_report['charge']}, M = {stoich_report['multiplicity']})",
            f"- **DFT Level:** `{dft_method_label}/{display_basis}` + `{metadata.get('solvation_model', 'pcm').upper()}({metadata.get('solvent_name', 'acetonitrile')}, eps={metadata.get('eps', 'N/A')})`",
            f"- **Thermochemistry Temperature / Pressure / Standard State:** `{eff_temp_k} K`, `{eff_pressure_atm} atm`, `{standard_state}` (1 atm -> 1 M shift = `{ss_shift_1mol_kcal:+.4f} kcal/mol` per species; AIMNet2 Hessian + RRHO / Grimme qRRHO)",
        ]
    )
    if basis_downgrade:
        md_lines.append(
            f"- **Basis Downgrade Stamp:** `basis_downgrade=true` (`{display_basis}` < publication default `{default_display_basis}`; `publication_eligible=false`)"
        )
    if geometry_phase_caveat is not None:
        md_lines.append(f"- **Geometry/Phase Caveat:** {geometry_phase_caveat}")
    md_lines.extend(
        [
            "",
            "| State | Status | N_imag | Imag Freq (cm^-1) | Key Active Bond | E_DFT (Ha) | dE (kcal/mol) | dH (kcal/mol) | dG_RRHO (kcal/mol) | dG_qRRHO (kcal/mol) | dG_1atm (kcal/mol) | dG_1M (kcal/mol) | DFT Time (s) |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        md_lines.append(
            f"| {r['state']} | {r['status']} | {r['n_imag']} | {r['imag_freq_cm1']} | {r['forming_breaking_co'] or '-'} | "
            f"{r['e_dft_ha']} | {r['delta_e_kcal']} | {r['delta_h_kcal']} | {r['delta_g_rrho_kcal']} | {r['delta_g_qrrho_kcal']} | "
            f"{r['delta_g_1atm_kcal_mol']} | {r['delta_g_1M_kcal_mol']} | {r['dft_wall_s']} |"
        )

    if irc_reports:
        md_lines.extend(["", "## Bidirectional Mass-Weighted IRC Connectivity Verification", ""])
        md_lines.append("| TS | Orientation | Max COM Drift (A) | RMSD End A (A) | RMSD End B (A) | Graph A | Graph B | Strict Connected |")
        md_lines.append("| --- | --- | ---: | ---: | ---: | --- | --- | --- |")
        any_md_rotamer = False
        for ts_name, irc in irc_reports.items():
            strict_val = irc.get("connected_strict")
            via_rot = bool(irc.get("connected_via_rotamer_tolerance", False))
            if strict_val is True and via_rot:
                any_md_rotamer = True
                strict_label = "True (rotamer)"
            else:
                strict_label = str(strict_val)
            md_lines.append(
                f"| {ts_name} | {irc.get('orientation', '-')} | {irc.get('max_com_drift_ang', float('nan')):.3e} | "
                f"{irc.get('rmsd_a_ang', float('nan')):.4f} | {irc.get('rmsd_b_ang', float('nan')):.4f} | "
                f"{irc.get('bond_graph_match_a')} | {irc.get('bond_graph_match_b')} | {strict_label} |"
            )
        if any_md_rotamer:
            md_lines.append("")
            md_lines.append(
                "_Note: `True (rotamer)` indicates bond-graph-verified rotamer equivalence "
                "(identical covalent bond graph, heavy-atom RMSD <= rotamer tolerance, and |Delta E| <= energy tolerance)._"
            )

    cpu_bench_rows = [
        (st, states_data[st].get("dft", {}), states_data[st].get("dft_cpu_benchmark"))
        for st in ordered_states
        if states_data[st].get("dft_cpu_benchmark")
    ]
    if cpu_bench_rows:
        md_lines.extend(["", "## PySCF CPU vs GPU4PySCF Single-Point Benchmark", ""])
        md_lines.append("| State | N_AO | GPU Time (s) | CPU Time (s) | Speedup | |E_GPU - E_CPU| (Ha) | 5-Point Est. CPU Time (min) |")
        md_lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for st, gpu_d, cpu_d in cpu_bench_rows:
            g_t = float(gpu_d.get("wall_seconds", float("nan")))
            c_t = float(cpu_d.get("wall_seconds", float("nan")))
            sp = c_t / g_t if (math.isfinite(g_t) and g_t > 0 and math.isfinite(c_t)) else float("nan")
            diff_ha = abs(float(gpu_d.get("e_tot_ha", float("nan"))) - float(cpu_d.get("e_tot_ha", float("nan"))))
            est_5pt_min = (5.0 * c_t) / 60.0 if math.isfinite(c_t) else float("nan")
            md_lines.append(
                f"| {st} | {cpu_d.get('n_ao', '-')} | {g_t:.3f} | {c_t:.3f} | {sp:.2f}x | {diff_ha:.2e} | {est_5pt_min:.2f} |"
            )

    md_path = out / "stationary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")

    # Export canonical rxn_export_v1/ directory (cochem.rxn-export/1) with geometric IRC endpoints (POD6-05)
    rxn_export_dir = out / "rxn_export_v1"
    rxn_export_dir.mkdir(parents=True, exist_ok=True)
    for st in ordered_states:
        shutil.copyfile(xyz_paths[st], rxn_export_dir / f"{st}.xyz")
    if "R" in xyz_paths:
        shutil.copyfile(xyz_paths["R"], rxn_export_dir / "reactant.xyz")
    if "P" in xyz_paths:
        shutil.copyfile(xyz_paths["P"], rxn_export_dir / "product.xyz")
    if ts_polished_path is not None and ts_polished_path.is_file():
        shutil.copyfile(ts_polished_path, rxn_export_dir / "ts_guess.xyz")
    elif primary_ts_state is not None and primary_ts_state in xyz_paths:
        shutil.copyfile(xyz_paths[primary_ts_state], rxn_export_dir / "ts_guess.xyz")
    elif "R" in xyz_paths:
        shutil.copyfile(xyz_paths["R"], rxn_export_dir / "ts_guess.xyz")

    neb_src: Path | None = None
    for cand in (
        out / "neb_path.xyz",
        Path(str(metadata["neb_path_file"])) if metadata.get("neb_path_file") else None,
    ):
        if cand is not None and cand.is_file():
            neb_src = cand
            break
    if neb_src is not None:
        shutil.copyfile(neb_src, rxn_export_dir / "neb_mep.xyz")
    else:
        mep_symbols = states_data[ordered_states[0]]["symbols"]
        mep_coords = [np.asarray(states_data[st]["coords"], dtype=np.float64) for st in ordered_states]
        mep_comments = [
            f"{case_name} | MEP frame {idx}/{len(ordered_states) - 1} ({st})"
            for idx, st in enumerate(ordered_states)
        ]
        write_multi_xyz(rxn_export_dir / "neb_mep.xyz", mep_symbols, mep_coords, mep_comments)

    # Build clean_irc AND geometric IRC endpoint verification records (POD6-05)
    clean_irc: dict[str, Any] = {}
    irc_endpoints_by_ts: dict[str, Any] = {}
    for ts_name, v in irc_reports.items():
        base_entry = {
            ik: iv
            for ik, iv in v.items()
            if ik
            not in {
                "path_coords",
                "path_energies",
                "endpoint_a_coords",
                "endpoint_b_coords",
                "forward_endpoint_coords",
                "reverse_endpoint_coords",
            }
        }
        if "path_energies" in v:
            base_entry["path_energies_ev"] = [float(x) for x in v["path_energies"]]

        pair_default = ts_endpoint_pairs.get(ts_name)
        left_ref = pair_default[0] if (pair_default and pair_default[0] in states_data) else None
        right_ref = pair_default[1] if (pair_default and pair_default[1] in states_data) else None
        orient = str(v.get("orientation") or "")

        # Resolve matched minima names for reverse and forward endpoints
        raw_matched = v.get("irc_matched_minima")
        if isinstance(raw_matched, dict) and raw_matched.get("forward") and raw_matched.get("reverse"):
            matched_minima: dict[str, str] | None = {
                "reverse": str(raw_matched["reverse"]),
                "forward": str(raw_matched["forward"]),
            }
        elif left_ref and right_ref:
            if "forward->A" in orient or v.get("forward_matched_ref") == "A":
                matched_minima = {"reverse": right_ref, "forward": left_ref}
            else:
                matched_minima = {"reverse": left_ref, "forward": right_ref}
        else:
            matched_minima = None

        # Locate actual forward & reverse IRC endpoint coordinates if present in memory or on disk
        fwd_coords_arr: np.ndarray | None = None
        rev_coords_arr: np.ndarray | None = None
        if v.get("forward_endpoint_coords") is not None:
            fwd_coords_arr = np.asarray(v["forward_endpoint_coords"], dtype=np.float64)
        if v.get("reverse_endpoint_coords") is not None:
            rev_coords_arr = np.asarray(v["reverse_endpoint_coords"], dtype=np.float64)
        if fwd_coords_arr is None and rev_coords_arr is None:
            ep_a = v.get("endpoint_a_coords")
            ep_b = v.get("endpoint_b_coords")
            if ep_a is not None and ep_b is not None:
                if "forward->A" in orient or v.get("forward_matched_ref") == "A":
                    fwd_coords_arr = np.asarray(ep_a, dtype=np.float64)
                    rev_coords_arr = np.asarray(ep_b, dtype=np.float64)
                else:
                    rev_coords_arr = np.asarray(ep_a, dtype=np.float64)
                    fwd_coords_arr = np.asarray(ep_b, dtype=np.float64)
        if fwd_coords_arr is None:
            disk_fwd = out / f"irc_{ts_name.lower()}_forward_end.xyz"
            if disk_fwd.is_file():
                _, fwd_coords_arr, _ = read_xyz(disk_fwd)
        if rev_coords_arr is None:
            disk_rev = out / f"irc_{ts_name.lower()}_reverse_end.xyz"
            if disk_rev.is_file():
                _, rev_coords_arr, _ = read_xyz(disk_rev)

        ts_syms = states_data[ts_name]["symbols"] if ts_name in states_data else states_data[ordered_states[0]]["symbols"]
        fwd_rmsd: float | None = None
        rev_rmsd: float | None = None
        fwd_xyz_rel: str | None = None
        rev_xyz_rel: str | None = None

        if fwd_coords_arr is not None and rev_coords_arr is not None:
            fwd_fname = f"irc_{ts_name.lower()}_forward_end.xyz"
            rev_fname = f"irc_{ts_name.lower()}_reverse_end.xyz"
            write_xyz(
                rxn_export_dir / fwd_fname,
                ts_syms,
                fwd_coords_arr,
                f"{case_name} | {ts_name} IRC forward endpoint",
            )
            write_xyz(
                rxn_export_dir / rev_fname,
                ts_syms,
                rev_coords_arr,
                f"{case_name} | {ts_name} IRC reverse endpoint",
            )
            fwd_xyz_rel = f"rxn_export_v1/{fwd_fname}"
            rev_xyz_rel = f"rxn_export_v1/{rev_fname}"

            if left_ref and right_ref:
                r_left = np.asarray(states_data[left_ref]["coords"], dtype=np.float64)
                r_right = np.asarray(states_data[right_ref]["coords"], dtype=np.float64)
                d_rev_l = heavy_atom_kabsch_hungarian_rmsd(ts_syms, rev_coords_arr, r_left)
                d_fwd_r = heavy_atom_kabsch_hungarian_rmsd(ts_syms, fwd_coords_arr, r_right)
                d_rev_r = heavy_atom_kabsch_hungarian_rmsd(ts_syms, rev_coords_arr, r_right)
                d_fwd_l = heavy_atom_kabsch_hungarian_rmsd(ts_syms, fwd_coords_arr, r_left)
                if (d_rev_l + d_fwd_r) <= (d_rev_r + d_fwd_l):
                    matched_minima = {"reverse": left_ref, "forward": right_ref}
                    rev_rmsd = round(float(d_rev_l), 6)
                    fwd_rmsd = round(float(d_fwd_r), 6)
                else:
                    matched_minima = {"reverse": right_ref, "forward": left_ref}
                    rev_rmsd = round(float(d_rev_r), 6)
                    fwd_rmsd = round(float(d_fwd_l), 6)
            elif matched_minima is not None:
                f_min = matched_minima["forward"]
                r_min = matched_minima["reverse"]
                if f_min in states_data:
                    fwd_rmsd = round(
                        float(heavy_atom_kabsch_hungarian_rmsd(ts_syms, fwd_coords_arr, states_data[f_min]["coords"])),
                        6,
                    )
                if r_min in states_data:
                    rev_rmsd = round(
                        float(heavy_atom_kabsch_hungarian_rmsd(ts_syms, rev_coords_arr, states_data[r_min]["coords"])),
                        6,
                    )
        else:
            if isinstance(v.get("irc_forward_rmsd_angstrom"), (int, float)) and math.isfinite(float(v["irc_forward_rmsd_angstrom"])):
                fwd_rmsd = round(float(v["irc_forward_rmsd_angstrom"]), 6)
            elif isinstance(v.get("rmsd_a_ang"), (int, float)) and isinstance(v.get("rmsd_b_ang"), (int, float)):
                if "forward->A" in orient or v.get("forward_matched_ref") == "A":
                    fwd_rmsd = round(float(v["rmsd_a_ang"]), 6)
                    rev_rmsd = round(float(v["rmsd_b_ang"]), 6)
                else:
                    rev_rmsd = round(float(v["rmsd_a_ang"]), 6)
                    fwd_rmsd = round(float(v["rmsd_b_ang"]), 6)
            if rev_rmsd is None and isinstance(v.get("irc_reverse_rmsd_angstrom"), (int, float)) and math.isfinite(float(v["irc_reverse_rmsd_angstrom"])):
                rev_rmsd = round(float(v["irc_reverse_rmsd_angstrom"]), 6)

        base_entry["irc_forward_rmsd_angstrom"] = fwd_rmsd
        base_entry["irc_reverse_rmsd_angstrom"] = rev_rmsd
        base_entry["irc_matched_minima"] = matched_minima
        if fwd_xyz_rel is not None:
            base_entry["forward_endpoint_xyz_relpath"] = fwd_xyz_rel
        if rev_xyz_rel is not None:
            base_entry["reverse_endpoint_xyz_relpath"] = rev_xyz_rel
        clean_irc[ts_name] = base_entry

        ep_record = dict(base_entry)
        ep_record["symbols"] = list(ts_syms)
        if fwd_coords_arr is not None:
            ep_record["forward_endpoint_coords"] = [
                [round(float(c), 8) for c in row] for row in fwd_coords_arr.tolist()
            ]
        if rev_coords_arr is not None:
            ep_record["reverse_endpoint_coords"] = [
                [round(float(c), 8) for c in row] for row in rev_coords_arr.tolist()
            ]
        irc_endpoints_by_ts[ts_name] = ep_record

        if ts_name in rxn_export_states:
            rxn_export_states[ts_name]["irc_forward_rmsd_angstrom"] = fwd_rmsd
            rxn_export_states[ts_name]["irc_reverse_rmsd_angstrom"] = rev_rmsd
            rxn_export_states[ts_name]["irc_matched_minima"] = matched_minima
            if isinstance(v.get("connected_via_rotamer_tolerance"), bool):
                rxn_export_states[ts_name]["connected_via_rotamer_tolerance"] = v["connected_via_rotamer_tolerance"]
            if fwd_xyz_rel is not None:
                rxn_export_states[ts_name]["irc_forward_endpoint_xyz_relpath"] = fwd_xyz_rel
            if rev_xyz_rel is not None:
                rxn_export_states[ts_name]["irc_reverse_endpoint_xyz_relpath"] = rev_xyz_rel
        if ts_name in stationary_point_status:
            stationary_point_status[ts_name]["irc_forward_rmsd_angstrom"] = fwd_rmsd
            stationary_point_status[ts_name]["irc_reverse_rmsd_angstrom"] = rev_rmsd
            stationary_point_status[ts_name]["irc_matched_minima"] = matched_minima
            if isinstance(v.get("connected_via_rotamer_tolerance"), bool):
                stationary_point_status[ts_name]["connected_via_rotamer_tolerance"] = v["connected_via_rotamer_tolerance"]

    clean_states: dict[str, Any] = {}
    for st in ordered_states:
        entry = states_data[st]
        raw_dft = dict(entry.get("dft", {}))
        if st in unphysical_geometries:
            clash_info = unphysical_geometries[st]
            raw_dft.update(
                {
                    "converged": False,
                    "status": "FAILED_UNPHYSICAL_GEOMETRY",
                    "e_tot_ha": None,
                    "nuclear_clash": clash_info,
                    "error": (
                        raw_dft.get("error")
                        or f"Live coordinate nuclear-clash guard rejected state '{st}': {clash_info['summary']}"
                    ),
                }
            )
        clean_states[st] = {
            "xyz_file": f"geometries/{st}.xyz",
            "status": stationary_point_status[st]["status"],
            "stationary_point_status": stationary_point_status[st],
            "hessian": {
                hk: hv for hk, hv in entry.get("hessian", {}).items() if hk != "imag_mode_cart"
            },
            "dft": raw_dft,
            "dft_cpu_benchmark": None if st in unphysical_geometries else entry.get("dft_cpu_benchmark"),
        }

    ts_n_imag_by_state: dict[str, int] = {
        st: int(states_data[st].get("hessian", {}).get("thermo", {}).get("n_imag", -1))
        for st in ts_states
    }
    ts_n_imag_value: int | dict[str, int]
    if len(ts_states) == 1:
        ts_n_imag_value = ts_n_imag_by_state[ts_states[0]]
    else:
        ts_n_imag_value = ts_n_imag_by_state

    metadata_out = dict(metadata)
    metadata_out.setdefault("temp_k", eff_temp_k)
    metadata_out.setdefault("pressure_atm", eff_pressure_atm)
    metadata_out.setdefault("phase_mode", phase_mode)
    metadata_out.setdefault("standard_state", standard_state)
    metadata_out.setdefault("geometry_phase_caveat", geometry_phase_caveat)
    metadata_out["state_molecularity"] = dict(resolved_molecularity)
    metadata_out["gate_overridden"] = gate_overridden
    metadata_out["publication_eligible"] = publication_eligible
    metadata_out["basis_downgrade"] = basis_downgrade

    irc_endpoints_payload: dict[str, Any] = {
        "schema": "cochem.irc-endpoints/1",
        "case_name": case_name,
        "pathway_mode": pathway_mode,
        "all_connected_strict": all_irc_connected,
        "ts_irc": irc_endpoints_by_ts,
    }
    irc_endpoints_path = rxn_export_dir / "irc_endpoints.json"
    irc_endpoints_path.write_text(
        json.dumps(irc_endpoints_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    rxn_manifest_payload: dict[str, Any] = {
        "schema": "cochem.rxn-export/1",
        "case_name": case_name,
        "reaction_equation": reaction_equation,
        "home_institution": "Cumberland University",
        "collaborator_institution": "Tennessee Tech University",
        "course_id": str(metadata.get("course_id") or "CHEM312"),
        "pathway_mode": pathway_mode,
        "input_mode": input_mode,
        "charge": charge_int,
        "multiplicity": int(stoich_report["multiplicity"]),
        "formula": stoich_report.get("formula"),
        "n_atoms": int(stoich_report["n_atoms"]),
        "solvent_name": solv_name_meta,
        "solvation_model": phase_mode,
        "eps": metadata.get("eps"),
        "temp_k": eff_temp_k,
        "pressure_atm": eff_pressure_atm,
        "standard_state": standard_state,
        "standard_state_shift_1atm_to_1M_kcal_mol": float(ss_shift_1mol_kcal),
        "dft_method": dft_method_label,
        "dft_basis": display_basis,
        "basis_downgrade": basis_downgrade,
        "dft_gate_passed": dft_gate_passed,
        "gate_overridden": gate_overridden,
        "allow_unconverged_dft": allow_unconverged_dft,
        "publication_eligible": publication_eligible,
        "ts_all_first_order": ts_all_first_order,
        "ts_all_tiered_g3_valid": ts_all_tiered_g3_valid,
        "primary_ts_state": primary_ts_state,
        "downstream_tier4b_method": (
            "ORCA 7.0.0 DLPNO-CCSD(T1) TightPNO/2026 aug-cc-pVTZ + CPS(6/7) + SMD "
            "(Ruling 3b, GEK nugget >= 0.15 kcal/mol)"
        ),
        "irc": {
            "connected": all_irc_connected,
            "all_connected_strict": all_irc_connected,
            "connected_via_rotamer_tolerance": any(
                bool(v.get("connected_via_rotamer_tolerance", False)) for v in clean_irc.values()
            ),
            "by_ts": clean_irc,
        },
        "stationary_points": rxn_export_states,
    }
    rxn_manifest_path = rxn_export_dir / "rxn_manifest.json"
    rxn_manifest_path.write_text(
        json.dumps(rxn_manifest_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    primary_ts_nimag: int | None = None
    if primary_ts_state is not None:
        raw_p_nimag = stationary_point_status[primary_ts_state]["n_imag"]
        if isinstance(raw_p_nimag, int) and raw_p_nimag >= 0:
            primary_ts_nimag = raw_p_nimag

    rxn_export_sha256: dict[str, str] = {}
    for fpath in sorted(rxn_export_dir.iterdir()):
        if fpath.is_file() and fpath.name != "handoff_manifest.json":
            rxn_export_sha256[fpath.name] = sha256_file(fpath)

    handoff_manifest_payload: dict[str, Any] = {
        "schema": "cochem.rxn-export-handoff/1",
        "rxn_export_schema": "cochem.rxn-export/1",
        "case_name": case_name,
        "course_id": str(metadata.get("course_id") or "CHEM312"),
        "pathway_mode": pathway_mode,
        "input_mode": input_mode,
        "charge": charge_int,
        "multiplicity": int(stoich_report["multiplicity"]),
        "formula": stoich_report.get("formula"),
        "method": f"AIMNet2 + {dft_method_label}",
        "basis": display_basis,
        "basis_downgrade": basis_downgrade,
        "solvation": phase_mode,
        "solvent_name": solv_name_meta,
        "standard_state": standard_state,
        "hessian_calculated": primary_ts_nimag is not None,
        "primary_ts_state": primary_ts_state,
        "n_imaginary_modes": primary_ts_nimag,
        "dft_gate_passed": dft_gate_passed,
        "gate_overridden": gate_overridden,
        "publication_eligible": publication_eligible,
        "ts_all_first_order": ts_all_first_order,
        "ts_all_tiered_g3_valid": ts_all_tiered_g3_valid,
        "artifacts": {
            "reactant_xyz": "reactant.xyz",
            "product_xyz": "product.xyz",
            "ts_guess_xyz": "ts_guess.xyz",
            "neb_mep_xyz": "neb_mep.xyz",
            "irc_endpoints_json": "irc_endpoints.json",
            "rxn_manifest_json": "rxn_manifest.json",
        },
        "files_sha256": rxn_export_sha256,
    }
    handoff_manifest_path = rxn_export_dir / "handoff_manifest.json"
    handoff_manifest_path.write_text(
        json.dumps(handoff_manifest_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    results_payload: dict[str, Any] = {
        "schema_version": "cochem.kinetic.rxn-profile/1",
        "case_name": case_name,
        "reaction_equation": reaction_equation,
        "pathway_mode": pathway_mode,
        "input_mode": input_mode,
        "pressure_atm": eff_pressure_atm,
        "phase_mode": phase_mode,
        "standard_state": standard_state,
        "standard_state_shift_1atm_to_1M_kcal_mol": float(ss_shift_1mol_kcal),
        "state_molecularity": dict(resolved_molecularity),
        "geometry_phase_caveat": geometry_phase_caveat,
        "stationary_points": ordered_states,
        "stationary_point_status": stationary_point_status,
        "ts_n_imaginary_modes": ts_n_imag_value,
        "ts_n_imaginary_modes_by_state": ts_n_imag_by_state,
        "ts_all_first_order": ts_all_first_order,
        "ts_all_tiered_g3_valid": ts_all_tiered_g3_valid,
        "dft_gate_passed": dft_gate_passed,
        "gate_overridden": gate_overridden,
        "publication_eligible": publication_eligible,
        "basis_downgrade": basis_downgrade,
        "primary_ts_state": primary_ts_state,
        "barriers": barriers_summary,
        "metadata": metadata_out,
        "stoichiometry": stoich_report,
        "stationary_table": rows,
        "states": clean_states,
        "irc_verification": clean_irc,
        "rxn_export_v1": {
            "dir": "rxn_export_v1",
            "rxn_manifest": "rxn_export_v1/rxn_manifest.json",
            "handoff_manifest": "rxn_export_v1/handoff_manifest.json",
            "irc_endpoints": "rxn_export_v1/irc_endpoints.json",
        },
    }
    if unphysical_geometries:
        results_payload["unphysical_geometries"] = unphysical_geometries
    if ts_polished_rejected_reason is not None:
        results_payload["ts_polished_rejected_reason"] = ts_polished_rejected_reason
    if metadata.get("intermediate_discovery") is not None:
        results_payload["intermediate_discovery"] = metadata["intermediate_discovery"]
    if metadata.get("ts_diagnostics") is not None:
        results_payload["ts_diagnostics"] = metadata["ts_diagnostics"]
    if ts_g3_evals:
        results_payload["ts_tiered_g3"] = ts_g3_evals
    results_path = out / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Write SHA-256 provenance manifest covering every artifact
    manifest_files: dict[str, str] = {}
    for fpath in sorted(out.rglob("*")):
        if fpath.is_file() and fpath.name != "manifest_sha256.json":
            rel = fpath.relative_to(out).as_posix()
            manifest_files[rel] = sha256_file(fpath)

    manifest_payload = {
        "schema_version": "cochem.provenance-manifest/1",
        "case_name": case_name,
        "files_sha256": manifest_files,
    }
    manifest_path = out / "manifest_sha256.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    return {
        "pathway_mode": pathway_mode,
        "input_mode": input_mode,
        "stationary_points": ordered_states,
        "ts_n_imaginary_modes": ts_n_imag_value,
        "ts_all_first_order": results_payload["ts_all_first_order"],
        "ts_all_tiered_g3_valid": ts_all_tiered_g3_valid,
        "dft_gate_passed": dft_gate_passed,
        "gate_overridden": gate_overridden,
        "publication_eligible": publication_eligible,
        "basis_downgrade": basis_downgrade,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "results_path": str(results_path),
        "ts_polished_path": str(ts_polished_path) if ts_polished_path is not None else None,
        "rxn_export_dir": str(rxn_export_dir),
        "rxn_manifest_path": str(rxn_manifest_path),
        "handoff_manifest_path": str(handoff_manifest_path),
        "manifest_path": str(manifest_path),
        "rows": rows,
    }
