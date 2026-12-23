"""
UX-82: Bond-Graph-Verified Rotamer Tolerance in IRC Endpoint Verification
-------------------------------------------------------------------------
Zero-mock verification suite covering:
  (a) Exact match (< 0.15 A, Graph=True) -> connected_strict=True,
      connected_rmsd=True, connected_via_rotamer_tolerance=False.
  (b) Rotamer match (0.15 <= rmsd <= 0.35 A, Graph=True, |Delta E| <= 1.5 kcal/mol)
      -> connected_strict=True, connected_rmsd=False,
      connected_via_rotamer_tolerance=True (both with explicit ref energies and
      with grad_fn(ref_coords) fallback).
  (c) Fail-closed: Graph=False even when rmsd ~ 0.20 A and |Delta E| = 0.2 kcal/mol
      -> connected_strict=False.
  (d) Fail-closed: rmsd ~ 0.40 A > 0.35 A even when Graph=True and |Delta E| = 0.1 kcal/mol
      -> connected_strict=False.
  (e) Fail-closed: 0.15 <= rmsd <= 0.35 A and Graph=True but |Delta E| = 2.5 kcal/mol
      -> connected_strict=False.
  (f) Self-contained replay of TEAM_99 W10 Run 51237513626 TS1 (24-atom C5H12O6S)
      exact geometries and AIMNet2 energies confirming connected_strict=True and
      connected_via_rotamer_tolerance=True.
  (g) Orientation energy mapping (forward->A, reverse->B), opt-out disabling
      (rotamer_rmsd_tol=None or <= rmsd_tol), verify_ts_irc_aimnet2 signature, and
      rxn_manifest.json / stationary_table.md preservation.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cochem_kinetic.chem312_specs import STATIONARY_STATES, masses_from_symbols
from cochem_kinetic.rxn_profile import (
    EV_TO_KCAL,
    assemble_and_export_profile,
    verify_ts_irc_aimnet2,
)
from kinetic_core.irc_tracer import (
    IRCTracerEngine,
    build_connectivity_graph,
    heavy_atom_kabsch_hungarian_rmsd,
)

# -----------------------------------------------------------------------------
# Analytical 5-heavy-atom chain (C0-C1-C2-O3-O4) with rotatable O4 torsion
# -----------------------------------------------------------------------------
CHAIN_SYMBOLS: list[str] = ["C", "C", "C", "O", "O"]
CHAIN_MASSES: np.ndarray = np.array([12.0, 12.0, 12.0, 16.0, 16.0], dtype=np.float64)


def _chain_coords(r_01: float, dihedral_rad: float = 0.0) -> np.ndarray:
    """
    Constructs a 5-heavy-atom chain C0-C1-C2-O3-O4 where:
      - C0-C1 distance is `r_01` (bonded at 1.40 A, cleaved at 2.60 A, TS at 2.00 A).
      - C1-C2 = 1.50 A, C2-O3 = 1.42 A, O3-O4 = 1.42 A (covalent bond lengths fixed).
      - `dihedral_rad` rotates terminal O4 around the C2-O3 bond axis, preserving
        all covalent bond lengths and bond-graph edges while varying heavy-atom RMSD.
    """
    c1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    c0 = np.array([-r_01, 0.0, 0.0], dtype=np.float64)
    c2 = np.array([1.50, 0.0, 0.0], dtype=np.float64)
    # C2-O3 tilted in xy-plane (bond angle ~115 deg)
    o3 = c2 + np.array([1.42 * math.cos(math.radians(65.0)), 1.42 * math.sin(math.radians(65.0)), 0.0])

    # Build orthonormal frame around C2->O3 axis to rotate terminal O4 smoothly
    axis = o3 - c2
    axis /= np.linalg.norm(axis)
    ref_in_plane = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    perp1 = ref_in_plane - np.dot(ref_in_plane, axis) * axis
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(axis, perp1)

    # Bond angle C2-O3-O4 = 110 deg (complement 70 deg along axis)
    bond_o3_o4 = 1.42
    axial_comp = bond_o3_o4 * math.cos(math.radians(70.0))
    radial_comp = bond_o3_o4 * math.sin(math.radians(70.0))
    o4 = o3 + axial_comp * axis + radial_comp * (
        math.cos(dihedral_rad) * perp1 + math.sin(dihedral_rad) * perp2
    )
    return np.vstack([c0, c1, c2, o3, o4])


def _double_well_chain_potential(coords: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Translationally invariant double-well potential along the C0-C1 stretch:
      V(r_01) = ((r_01 - 2.0)^2 - 0.36)^2
    Minima at r_01 = 1.40 A (bonded) and r_01 = 2.60 A (cleaved), TS at r_01 = 2.00 A.
    """
    c = np.asarray(coords, dtype=np.float64)
    vec = c[1] - c[0]
    r = float(np.linalg.norm(vec))
    u = r - 2.0
    val = float((u * u - 0.36) ** 2)
    dv_dr = 4.0 * u * (u * u - 0.36)
    grad = np.zeros_like(c)
    if r > 1e-12:
        unit = vec / r
        grad[1] = dv_dr * unit
        grad[0] = -dv_dr * unit
    return val, grad


def _make_endpoint_relax_fn(
    bonded_target: np.ndarray,
    bonded_energy_ev: float,
    cleaved_target: np.ndarray,
    cleaved_energy_ev: float,
):
    """
    Deterministic endpoint relaxer mapping the bonded (r_01 < 2.0 A) and cleaved
    (r_01 >= 2.0 A) IRC basins to their respective relaxed stationary minima.
    """
    def _relax(coords: np.ndarray) -> tuple[np.ndarray, float]:
        r_01 = float(np.linalg.norm(coords[1] - coords[0]))
        if r_01 < 2.0:
            return bonded_target.copy(), float(bonded_energy_ev)
        return cleaved_target.copy(), float(cleaved_energy_ev)

    return _relax


def _chain_ts_and_mode() -> tuple[np.ndarray, np.ndarray]:
    ts_coords = _chain_coords(2.00, dihedral_rad=0.0)
    imag_mode = np.zeros_like(ts_coords)
    imag_mode[0, 0] = -1.0
    imag_mode[1, 0] = 1.0
    return ts_coords, imag_mode


def test_ux82_exact_match_within_rmsd_tol() -> None:
    """(a) Exact match (< 0.15 A, Graph=True) -> connected_strict=True, connected_via_rotamer_tolerance=False."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)
    end_b = _chain_coords(2.60, dihedral_rad=math.radians(4.0))
    assert heavy_atom_kabsch_hungarian_rmsd(CHAIN_SYMBOLS, end_b, ref_b) < 0.05

    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, -100.0, end_b, -100.0),
        max_steps=40,
        rmsd_tol=0.15,
        ref_a_energy=-100.0,
        ref_b_energy=-100.0,
    )

    assert report["rmsd_a_ang"] < 0.15
    assert report["rmsd_b_ang"] < 0.15
    assert report["bond_graph_match_a"] is True
    assert report["bond_graph_match_b"] is True
    assert report["rotamer_match_a"] is False
    assert report["rotamer_match_b"] is False
    assert report["connected_rmsd"] is True
    assert report["connected_strict"] is True
    assert report["connected_via_rotamer_tolerance"] is False
    assert report["endpoint_a_delta_e_kcal"] == pytest.approx(0.0, abs=1e-9)
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(0.0, abs=1e-9)
    assert report["rotamer_rmsd_tol_ang"] == pytest.approx(0.35)
    assert report["rotamer_energy_tol_kcal"] == pytest.approx(1.5)


def test_ux82_rotamer_match_accepted_explicit_and_grad_fn_fallback() -> None:
    """(b) Rotamer match (0.15 <= rmsd <= 0.35 A, Graph=True, |Delta E| <= 1.5 kcal/mol) -> connected_strict=True."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)
    rotamer_b = _chain_coords(2.60, dihedral_rad=math.radians(40.0))

    rmsd_rot = heavy_atom_kabsch_hungarian_rmsd(CHAIN_SYMBOLS, rotamer_b, ref_b)
    assert 0.15 <= rmsd_rot <= 0.35, f"Expected rotamer RMSD in [0.15, 0.35], got {rmsd_rot:.4f}"
    assert build_connectivity_graph(CHAIN_SYMBOLS, rotamer_b) == build_connectivity_graph(CHAIN_SYMBOLS, ref_b)

    ref_a_ev = -100.0
    ref_b_ev = -100.0
    delta_e_ev = -0.63 / EV_TO_KCAL  # -0.63 kcal/mol (within 1.5 kcal/mol)

    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, ref_a_ev, rotamer_b, ref_b_ev + delta_e_ev),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=ref_a_ev,
        ref_b_energy=ref_b_ev,
    )

    assert report["rmsd_a_ang"] < 0.15
    assert report["rmsd_b_ang"] == pytest.approx(rmsd_rot, abs=1e-6)
    assert report["bond_graph_match_a"] is True
    assert report["bond_graph_match_b"] is True
    assert report["rotamer_match_a"] is False
    assert report["rotamer_match_b"] is True
    assert report["connected_rmsd"] is False
    assert report["connected_strict"] is True
    assert report["connected_via_rotamer_tolerance"] is True
    assert report["endpoint_a_delta_e_kcal"] == pytest.approx(0.0, abs=1e-9)
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(-0.63, abs=1e-6)

    # Also verify fallback to grad_fn(ref_b_coords)[0] when ref_b_energy is omitted (None)
    # _double_well_chain_potential(ref_b) == 0.0 eV
    report_fallback = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, 0.0, rotamer_b, 0.80 / EV_TO_KCAL),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=None,
        ref_b_energy=None,
    )
    assert report_fallback["connected_strict"] is True
    assert report_fallback["rotamer_match_b"] is True
    assert report_fallback["connected_via_rotamer_tolerance"] is True
    assert report_fallback["endpoint_a_delta_e_kcal"] is None
    assert report_fallback["endpoint_b_delta_e_kcal"] == pytest.approx(0.80, abs=1e-6)


def test_ux82_fail_closed_bond_graph_mismatch_rejected() -> None:
    """(c) Fail-closed: Graph=False even when rmsd ~ 0.20 A and |Delta E| = 0.2 kcal/mol -> connected_strict=False."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)

    # Break the O3-O4 bond slightly past covalent cutoff (1.25 * (0.66 + 0.66) = 1.65 A -> 1.98 A)
    # so heavy-atom RMSD is ~0.20 A (well inside 0.35 A), yet covalent bond graph differs!
    broken_b = ref_b.copy()
    o3_o4_dir = broken_b[4] - broken_b[3]
    o3_o4_dir /= np.linalg.norm(o3_o4_dir)
    broken_b[4] = broken_b[3] + 1.98 * o3_o4_dir

    rmsd_broken = heavy_atom_kabsch_hungarian_rmsd(CHAIN_SYMBOLS, broken_b, ref_b)
    assert 0.15 < rmsd_broken < 0.35, f"Expected RMSD in (0.15, 0.35), got {rmsd_broken:.4f}"
    assert build_connectivity_graph(CHAIN_SYMBOLS, broken_b) != build_connectivity_graph(CHAIN_SYMBOLS, ref_b)

    ref_ev = -100.0
    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, ref_ev, broken_b, ref_ev + (0.20 / EV_TO_KCAL)),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=ref_ev,
        ref_b_energy=ref_ev,
    )

    assert report["bond_graph_match_a"] is True
    assert report["bond_graph_match_b"] is False
    assert report["rotamer_match_b"] is False
    assert report["connected_via_rotamer_tolerance"] is False
    assert report["connected_strict"] is False
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(0.20, abs=1e-6)


def test_ux82_fail_closed_rmsd_above_rotamer_ceiling_rejected() -> None:
    """(d) Fail-closed: rmsd ~ 0.40 A > 0.35 A even when Graph=True and |Delta E| = 0.1 kcal/mol -> connected_strict=False."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)
    large_rot_b = _chain_coords(2.60, dihedral_rad=math.radians(105.0))

    rmsd_large = heavy_atom_kabsch_hungarian_rmsd(CHAIN_SYMBOLS, large_rot_b, ref_b)
    assert rmsd_large > 0.35, f"Expected RMSD > 0.35 A, got {rmsd_large:.4f}"
    assert build_connectivity_graph(CHAIN_SYMBOLS, large_rot_b) == build_connectivity_graph(CHAIN_SYMBOLS, ref_b)

    ref_ev = -100.0
    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, ref_ev, large_rot_b, ref_ev + (0.10 / EV_TO_KCAL)),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=ref_ev,
        ref_b_energy=ref_ev,
    )

    assert report["rmsd_b_ang"] > 0.35
    assert report["bond_graph_match_b"] is True
    assert report["rotamer_match_b"] is False
    assert report["connected_via_rotamer_tolerance"] is False
    assert report["connected_strict"] is False
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(0.10, abs=1e-6)


def test_ux82_fail_closed_energy_delta_above_ceiling_rejected() -> None:
    """(e) Fail-closed: 0.15 <= rmsd <= 0.35 A and Graph=True but |Delta E| = 2.5 kcal/mol -> connected_strict=False."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)
    rotamer_b = _chain_coords(2.60, dihedral_rad=math.radians(40.0))

    rmsd_rot = heavy_atom_kabsch_hungarian_rmsd(CHAIN_SYMBOLS, rotamer_b, ref_b)
    assert 0.15 <= rmsd_rot <= 0.35
    assert build_connectivity_graph(CHAIN_SYMBOLS, rotamer_b) == build_connectivity_graph(CHAIN_SYMBOLS, ref_b)

    ref_ev = -100.0
    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, ref_ev, rotamer_b, ref_ev + (2.50 / EV_TO_KCAL)),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=ref_ev,
        ref_b_energy=ref_ev,
    )

    assert report["bond_graph_match_b"] is True
    assert report["rotamer_match_b"] is False
    assert report["connected_via_rotamer_tolerance"] is False
    assert report["connected_strict"] is False
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(2.50, abs=1e-6)


def test_ux82_rotamer_disabled_and_flipped_orientation_energy_mapping() -> None:
    """Verify rotamer_rmsd_tol=None / <= rmsd_tol disables fallback, and forward->A / reverse->B maps energies cleanly."""
    ts_coords, imag_mode = _chain_ts_and_mode()
    ref_a = _chain_coords(1.40, dihedral_rad=0.0)
    ref_b = _chain_coords(2.60, dihedral_rad=0.0)
    rotamer_b = _chain_coords(2.60, dihedral_rad=math.radians(40.0))

    ref_a_ev = -100.0
    ref_b_ev = -99.5
    tracer = IRCTracerEngine(step_size_amu_ang=0.15, grad_tol=1e-4)

    # Disabling via rotamer_rmsd_tol=None or <= rmsd_tol rejects the rotamer
    for disabled_tol in (None, 0.15, 0.10):
        rep_disabled = tracer.verify_endpoints(
            symbols=CHAIN_SYMBOLS,
            ts_coords=ts_coords,
            masses=CHAIN_MASSES,
            imag_mode_vector=imag_mode,
            grad_fn=_double_well_chain_potential,
            ref_a_coords=ref_a,
            ref_b_coords=ref_b,
            relax_fn=_make_endpoint_relax_fn(ref_a, ref_a_ev, rotamer_b, ref_b_ev - (0.30 / EV_TO_KCAL)),
            max_steps=40,
            rmsd_tol=0.15,
            rotamer_rmsd_tol=disabled_tol,
            rotamer_energy_tol_kcal=1.5,
            ref_a_energy=ref_a_ev,
            ref_b_energy=ref_b_ev,
        )
        assert rep_disabled["rotamer_match_b"] is False
        assert rep_disabled["connected_strict"] is False
        assert rep_disabled["connected_via_rotamer_tolerance"] is False

    # Flip imag_mode sign so orientation becomes "forward->A, reverse->B" and confirm
    # end_a_energy uses forward_relaxed_energy and end_b_energy uses reverse_relaxed_energy!
    rep_flipped = tracer.verify_endpoints(
        symbols=CHAIN_SYMBOLS,
        ts_coords=ts_coords,
        masses=CHAIN_MASSES,
        imag_mode_vector=-imag_mode,
        grad_fn=_double_well_chain_potential,
        ref_a_coords=ref_a,
        ref_b_coords=ref_b,
        relax_fn=_make_endpoint_relax_fn(ref_a, ref_a_ev + (0.05 / EV_TO_KCAL), rotamer_b, ref_b_ev - (0.45 / EV_TO_KCAL)),
        max_steps=40,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=ref_a_ev,
        ref_b_energy=ref_b_ev,
    )
    assert rep_flipped["orientation"] == "forward->A, reverse->B"
    assert rep_flipped["endpoint_a_delta_e_kcal"] == pytest.approx(0.05, abs=1e-6)
    assert rep_flipped["endpoint_b_delta_e_kcal"] == pytest.approx(-0.45, abs=1e-6)
    assert rep_flipped["rotamer_match_a"] is False
    assert rep_flipped["rotamer_match_b"] is True
    assert rep_flipped["connected_strict"] is True
    assert rep_flipped["connected_via_rotamer_tolerance"] is True


# -----------------------------------------------------------------------------
# (f) Self-contained TEAM_99 W10 Run 51237513626 TS1 (24-atom C5H12O6S) replay
# -----------------------------------------------------------------------------
W10_SYMBOLS: list[str] = [
    "C", "C", "C", "O", "C", "O", "O", "C", "S", "O", "O", "O",
    "H", "H", "H", "H", "H", "H", "H", "H", "H", "H", "H", "H",
]

W10_R_COORDS: np.ndarray = np.array(
    [
        [-1.2179139392, 0.5179396183, -0.7000711090],
        [-2.0912397606, -0.4731690873, -0.5755283539],
        [-1.7238320930, -1.8457093062, -0.1043900502],
        [-2.4654670765, -2.1327713769, 1.0703119149],
        [-2.9400290188, 0.0862300232, 2.8266851642],
        [-3.1788340495, -0.1108204448, 3.9727057243],
        [-1.7227731117, 0.5576467734, 2.4193000429],
        [1.9734072682, -2.4225480032, 4.0133667851],
        [0.7205032294, -1.7340069521, 2.9829948859],
        [0.2025394707, -0.6127539056, 3.9454569974],
        [1.3010078358, -1.1460568792, 1.8137220498],
        [-0.3215856251, -2.7101692465, 2.7899222874],
        [-0.1671839292, 0.3428065103, -0.5113692695],
        [-1.5095779564, 1.5071391293, -1.0199011897],
        [-3.1454789858, -0.3231847127, -0.7735112942],
        [-0.6512503256, -1.8952516274, 0.0728238795],
        [-1.9878364665, -2.5669169898, -0.8793913712],
        [-0.5036421245, -0.1199801938, 3.4668970489],
        [-3.6343826742, -0.0801734734, 1.9974561070],
        [-1.6697835467, 0.5093860111, 1.4516051492],
        [2.4263494025, -3.2468040094, 3.4708017898],
        [2.7133357221, -1.6573500859, 4.2240157162],
        [1.5154878515, -2.7816472275, 4.9290447123],
        [-1.8674074813, -2.5447383627, 1.7066365723],
    ],
    dtype=np.float64,
)

W10_INT_TET_COORDS: np.ndarray = np.array(
    [
        [-0.5773845700, 0.0978773500, -0.4095733200],
        [-1.8264388900, -0.3272892200, -0.5245091400],
        [-2.3929910600, -1.4582284100, 0.2889178000],
        [-3.4224157900, -0.9915559900, 1.1629416100],
        [-3.0262212900, -0.6984653200, 2.4665288800],
        [-2.6668595200, -1.7889823300, 3.2058270200],
        [-1.9574640500, 0.2511555600, 2.4661226900],
        [2.0229129300, -2.1507453100, 4.1549102500],
        [1.0790030700, -1.5011735600, 2.8148224700],
        [0.4569955900, -0.2357205700, 3.4861692600],
        [1.9484420600, -1.1121540600, 1.7495042300],
        [0.0092792100, -2.4235398900, 2.5138761200],
        [0.1065727200, -0.3785445200, 0.2808124100],
        [-0.2136950800, 0.9359451500, -0.9848540000],
        [-2.5142872700, 0.1553376900, -1.2078479700],
        [-1.5956574700, -1.9557267400, 0.8361780300],
        [-2.8647446300, -2.1871224500, -0.3654357700],
        [-0.4648975500, -0.1047843900, 3.1423701800],
        [-3.8935450000, -0.2495685200, 2.9369511100],
        [-2.0185946500, 0.7358845600, 1.6369677200],
        [2.5142244600, -3.0458394200, 3.7877000300],
        [2.7593685900, -1.4142055900, 4.4576706600],
        [1.3523914300, -2.3928748300, 4.9723929600],
        [-1.7899998800, -2.0942471900, 2.9295008100],
    ],
    dtype=np.float64,
)

W10_TS1_COORDS: np.ndarray = np.array(
    [
        [-1.0520118032, 0.5220987396, -0.7745170378],
        [-2.0080354008, -0.3942366472, -0.6829804509],
        [-1.9298711428, -1.6058904177, 0.2056925021],
        [-3.0015332717, -1.5995071435, 1.1394726415],
        [-2.9102712550, -0.3876451474, 2.5125732246],
        [-2.7879658067, -1.3604131030, 3.3207058154],
        [-1.8206799298, 0.3859015677, 2.2847116111],
        [2.0574216171, -2.4158793510, 4.0791405453],
        [0.9418128368, -1.7446365315, 2.8905661280],
        [0.2986931481, -0.6188229865, 3.7870185521],
        [1.6679785966, -1.1267158757, 1.8219195647],
        [-0.0587033778, -2.7166584815, 2.5657069668],
        [-0.0928424762, 0.3795303800, -0.2848582428],
        [-1.1683199477, 1.4060701863, -1.3832880209],
        [-2.9247042103, -0.2806607635, -1.2484791178],
        [-0.9617255583, -1.6457264444, 0.7035671212],
        [-2.0092935370, -2.5109804049, -0.3962973894],
        [-0.4787903661, -0.2750484440, 3.3019095686],
        [-3.8639659277, 0.1215984190, 2.3824061091],
        [-1.7489297366, 0.5459983903, 1.3273071144],
        [2.5882203606, -3.2323344234, 3.5980260502],
        [2.7555263112, -1.6448346924, 4.3901175463],
        [1.4868790541, -2.7892538551, 4.9234266516],
        [-2.7414494871, -2.0386089176, 2.3017579895],
    ],
    dtype=np.float64,
)

W10_TS1_FWD_END_COORDS: np.ndarray = np.array(
    [
        [-1.1950584362, 0.5924083425, -0.6808048403],
        [-2.0602194272, -0.4108353476, -0.6067660658],
        [-1.6864919715, -1.7959989368, -0.1799009858],
        [-2.4391318302, -2.1294871631, 0.9754420574],
        [-2.9531746941, 0.0234403852, 2.8061024979],
        [-3.2088397919, -0.2078427379, 3.9420295856],
        [-1.7317539578, 0.5105268338, 2.4317924140],
        [1.9652996439, -2.5053100558, 3.9590857877],
        [0.7204763440, -1.7854400473, 2.9402926315],
        [0.1860393941, -0.7026799187, 3.9374803525],
        [1.3113737853, -1.1518552931, 1.8004652369],
        [-0.3143595192, -2.7586619944, 2.6992864698],
        [-0.1454312293, 0.4204472066, -0.4826644570],
        [-1.4925109054, 1.5897346498, -0.9684482901],
        [-3.1127637504, -0.2628583981, -0.8151270667],
        [-0.6155640444, -1.8422645420, 0.0082298055],
        [-1.9353228190, -2.4922407201, -0.9822744924],
        [-0.5200007205, -0.1983267676, 3.4710815545],
        [-3.6339805784, -0.1207699875, 1.9615409063],
        [-1.6662915860, 0.4958750264, 1.4638251352],
        [2.4238207682, -3.3119633023, 3.3950958297],
        [2.7024125627, -1.7462054906, 4.1995087965],
        [1.5002695581, -2.8929961351, 4.8593906975],
        [-1.8453861680, -2.5607447931, 1.6029263827],
    ],
    dtype=np.float64,
)

W10_TS1_REV_END_COORDS: np.ndarray = np.array(
    [
        [-0.8225777874, 0.3159546302, -0.9714202691],
        [-1.9961770725, -0.2723762456, -0.7904478464],
        [-2.2415533135, -1.3856980172, 0.1834257932],
        [-3.2924885737, -1.0042806625, 1.0786952833],
        [-2.9408385954, -0.7458257392, 2.3973364455],
        [-2.6089112954, -1.8481914108, 3.1246241960],
        [-1.8649675148, 0.2055738072, 2.4552040090],
        [2.0791244818, -2.3167821960, 4.1684975432],
        [1.0336849179, -1.6288515866, 2.9275095992],
        [0.3336899851, -0.5072560540, 3.7619099806],
        [1.8213631112, -1.0536037953, 1.8827128279],
        [0.0402048603, -2.6119663083, 2.5634286860],
        [0.0673575703, -0.0217788647, -0.4530174209],
        [-0.7228783912, 1.1447197672, -1.6558866213],
        [-2.8667334476, 0.0538715315, -1.3482521833],
        [-1.3204066630, -1.6361729770, 0.7065726738],
        [-2.5900387869, -2.2715129005, -0.3425909715],
        [-0.4921026919, -0.2402656666, 3.2760813235],
        [-3.8203337228, -0.3008887326, 2.8502319145],
        [-2.0282769391, 0.8580933425, 1.7680646947],
        [2.6247912576, -3.1343669467, 3.7083263417],
        [2.7654510154, -1.5502109012, 4.5115925952],
        [1.4612974405, -2.6825161499, 4.9817058941],
        [-1.7522738324, -2.1999076688, 2.8330661340],
    ],
    dtype=np.float64,
)

# Exact AIMNet2 energies (eV) from TEAM_99 W10 Run 51237513626 mlff_stage.json
W10_E_R_EV: float = -28511.53173280211
W10_E_INT_TET_EV: float = -28511.418234655393
W10_E_TS1_FWD_EV: float = -28511.531801929388
W10_E_TS1_REV_EV: float = -28511.44551061387


def test_ux82_w10_run_51237513626_ts1_self_contained_geometry_replay() -> None:
    """
    (f) Self-contained replay of TEAM_99 W10 Run 51237513626 TS1 (24-atom C5H12O6S):
        - forward endpoint -> R (RMSD = 0.0050 A, Graph A = True, |dE| = 0.0016 kcal/mol)
        - reverse endpoint -> Int_tet (RMSD = 0.2604 A, Graph B = True, |dE| = 0.6290 kcal/mol)
        Verifies TS1 evaluates connected_strict=True, connected_via_rotamer_tolerance=True,
        while failing closed when rotamer tolerance is disabled.
    """
    masses = masses_from_symbols(W10_SYMBOLS)
    # Reactive proton-transfer coordinate O5-H23 (atoms 5 and 23):
    # At TS1 d(O5-H23) ~ 1.22 A; in R (fwd) d(O5-H23) ~ 3.57 A; in Int_tet (rev) d(O5-H23) ~ 0.97 A.
    r_ts_5_23 = float(np.linalg.norm(W10_TS1_COORDS[23] - W10_TS1_COORDS[5]))
    imag_mode = np.zeros_like(W10_TS1_COORDS)
    u_5_23 = (W10_TS1_COORDS[23] - W10_TS1_COORDS[5]) / r_ts_5_23
    imag_mode[23] = u_5_23
    imag_mode[5] = -u_5_23

    def _w10_double_well_grad(coords: np.ndarray) -> tuple[float, np.ndarray]:
        c = np.asarray(coords, dtype=np.float64)
        vec = c[23] - c[5]
        r = float(np.linalg.norm(vec))
        u = r - r_ts_5_23
        val = float((u * u - 0.16) ** 2)
        dv_dr = 4.0 * u * (u * u - 0.16)
        grad = np.zeros_like(c)
        if r > 1e-12:
            unit = vec / r
            grad[23] = dv_dr * unit
            grad[5] = -dv_dr * unit
        return val, grad

    def _w10_relax(coords: np.ndarray) -> tuple[np.ndarray, float]:
        r_5_23 = float(np.linalg.norm(coords[23] - coords[5]))
        if r_5_23 >= r_ts_5_23:
            return W10_TS1_FWD_END_COORDS.copy(), W10_E_TS1_FWD_EV
        return W10_TS1_REV_END_COORDS.copy(), W10_E_TS1_REV_EV

    tracer = IRCTracerEngine(step_size_amu_ang=0.08, grad_tol=1e-4)
    report = tracer.verify_endpoints(
        symbols=W10_SYMBOLS,
        ts_coords=W10_TS1_COORDS,
        masses=masses,
        imag_mode_vector=imag_mode,
        grad_fn=_w10_double_well_grad,
        ref_a_coords=W10_R_COORDS,
        ref_b_coords=W10_INT_TET_COORDS,
        relax_fn=_w10_relax,
        max_steps=30,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=0.35,
        rotamer_energy_tol_kcal=1.5,
        ref_a_energy=W10_E_R_EV,
        ref_b_energy=W10_E_INT_TET_EV,
    )

    assert report["orientation"] == "forward->A, reverse->B"
    assert report["rmsd_a_ang"] == pytest.approx(0.0049989, abs=1e-5)
    assert report["rmsd_b_ang"] == pytest.approx(0.2603904, abs=1e-5)
    assert report["bond_graph_match_a"] is True
    assert report["bond_graph_match_b"] is True
    assert report["rotamer_match_a"] is False
    assert report["rotamer_match_b"] is True
    assert report["connected_rmsd"] is False
    assert report["connected_strict"] is True
    assert report["connected_via_rotamer_tolerance"] is True
    assert report["endpoint_a_delta_e_kcal"] == pytest.approx(-0.001594, abs=1e-4)
    assert report["endpoint_b_delta_e_kcal"] == pytest.approx(-0.628999, abs=1e-4)

    # Confirm disabling rotamer tolerance reproduces the legacy strict RMSD failure on W10 TS1
    report_no_rot = tracer.verify_endpoints(
        symbols=W10_SYMBOLS,
        ts_coords=W10_TS1_COORDS,
        masses=masses,
        imag_mode_vector=imag_mode,
        grad_fn=_w10_double_well_grad,
        ref_a_coords=W10_R_COORDS,
        ref_b_coords=W10_INT_TET_COORDS,
        relax_fn=_w10_relax,
        max_steps=30,
        rmsd_tol=0.15,
        rotamer_rmsd_tol=None,
        ref_a_energy=W10_E_R_EV,
        ref_b_energy=W10_E_INT_TET_EV,
    )
    assert report_no_rot["connected_strict"] is False
    assert report_no_rot["connected_via_rotamer_tolerance"] is False


def test_ux82_verify_ts_irc_aimnet2_signature_and_manifest_preservation(tmp_path: Path) -> None:
    """Verify verify_ts_irc_aimnet2 wiring and rxn_manifest.json / stationary_table.md preservation."""
    sig = inspect.signature(verify_ts_irc_aimnet2)
    assert sig.parameters["rotamer_rmsd_tol"].default == pytest.approx(0.35)
    assert sig.parameters["rotamer_energy_tol_kcal"].default == pytest.approx(1.5)
    assert sig.parameters["ref_a_energy"].default is None
    assert sig.parameters["ref_b_energy"].default is None

    # End-to-end assemble_and_export_profile check preserving connected_via_rotamer_tolerance
    symbols = ["C", "O", "H", "H"]
    coords_by_state = {
        "R": np.array([[0.0, 0.0, 0.0], [1.22, 0.0, 0.0], [-0.55, 0.94, 0.0], [-0.55, -0.94, 0.0]]),
        "TS1": np.array([[0.0, 0.0, 0.0], [1.60, 0.0, 0.0], [-0.55, 0.94, 0.0], [-0.55, -0.94, 0.0]]),
        "Int_tet": np.array([[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [-0.55, 0.94, 0.0], [-0.55, -0.94, 0.0]]),
        "TS2": np.array([[0.0, 0.0, 0.0], [2.20, 0.0, 0.0], [-0.55, 0.94, 0.0], [-0.55, -0.94, 0.0]]),
        "P": np.array([[0.0, 0.0, 0.0], [2.55, 0.0, 0.0], [-0.55, 0.94, 0.0], [-0.55, -0.94, 0.0]]),
    }
    e_dft = {"R": -114.50, "TS1": -114.47, "Int_tet": -114.49, "TS2": -114.48, "P": -114.52}
    thermo_min = {
        "n_imag": 0,
        "imag_freqs_cm1": [],
        "zpe_ha": 0.025,
        "h_corr_ha": 0.028,
        "g_corr_rrho_ha": 0.004,
        "g_corr_qrrho_ha": 0.004,
    }
    thermo_ts1 = {
        "n_imag": 1,
        "imag_freqs_cm1": [-420.0],
        "zpe_ha": 0.024,
        "h_corr_ha": 0.027,
        "g_corr_rrho_ha": 0.003,
        "g_corr_qrrho_ha": 0.003,
    }
    thermo_ts2 = {
        "n_imag": 1,
        "imag_freqs_cm1": [-310.0],
        "zpe_ha": 0.024,
        "h_corr_ha": 0.027,
        "g_corr_rrho_ha": 0.003,
        "g_corr_qrrho_ha": 0.003,
    }
    states_data = {
        st: {
            "symbols": symbols,
            "coords": coords_by_state[st],
            "hessian": {
                "aimnet2_energy_ha": e_dft[st],
                "thermo": thermo_ts1 if st == "TS1" else (thermo_ts2 if st == "TS2" else thermo_min),
            },
            "dft": {
                "converged": True,
                "e_tot_ha": e_dft[st],
                "basis": "def2-tzvpp",
                "engine": "cpu",
                "wall_seconds": 0.5,
            },
        }
        for st in STATIONARY_STATES
    }
    stoich = {
        "formula": "CH2O",
        "n_atoms": 4,
        "charge": 0,
        "multiplicity": 1,
        "valid": True,
    }
    irc_reports = {
        "TS1": {
            "orientation": "forward->A, reverse->B",
            "max_com_drift_ang": 1.5e-15,
            "rmsd_a_ang": 0.005,
            "rmsd_b_ang": 0.2604,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
            "rotamer_match_a": False,
            "rotamer_match_b": True,
            "connected_via_rotamer_tolerance": True,
            "endpoint_a_delta_e_kcal": -0.0016,
            "endpoint_b_delta_e_kcal": -0.6290,
            "rotamer_rmsd_tol_ang": 0.35,
            "rotamer_energy_tol_kcal": 1.5,
            "connected_rmsd": False,
            "connected_strict": True,
        },
        "TS2": {
            "orientation": "reverse->A, forward->B",
            "max_com_drift_ang": 1.6e-15,
            "rmsd_a_ang": 0.0001,
            "rmsd_b_ang": 0.0002,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
            "rotamer_match_a": False,
            "rotamer_match_b": False,
            "connected_via_rotamer_tolerance": False,
            "endpoint_a_delta_e_kcal": 0.0,
            "endpoint_b_delta_e_kcal": 0.0,
            "rotamer_rmsd_tol_ang": 0.35,
            "rotamer_energy_tol_kcal": 1.5,
            "connected_rmsd": True,
            "connected_strict": True,
        },
    }

    out_dir = tmp_path / "ux82_manifest_out"
    summary = assemble_and_export_profile(
        output_dir=out_dir,
        case_name="ux82_rotamer_case",
        reaction_equation="R -> TS1 -> Int_tet -> TS2 -> P",
        states_data=states_data,
        stoich_report=stoich,
        irc_reports=irc_reports,
        metadata={
            "pathway_mode": "stepwise_5pt",
            "input_mode": "5pt_explicit",
            "stationary_points": list(STATIONARY_STATES),
            "basis": "def2-tzvpp",
            "xc": "wb97m_v",
            "disp": "none",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
        },
    )

    assert summary["publication_eligible"] is True
    rxn_manifest = json.loads((out_dir / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    assert rxn_manifest["irc"]["connected"] is True
    assert rxn_manifest["irc"]["connected_via_rotamer_tolerance"] is True
    assert rxn_manifest["irc"]["by_ts"]["TS1"]["connected_via_rotamer_tolerance"] is True
    assert rxn_manifest["irc"]["by_ts"]["TS1"]["rotamer_match_b"] is True
    assert rxn_manifest["irc"]["by_ts"]["TS1"]["endpoint_b_delta_e_kcal"] == pytest.approx(-0.6290)
    assert rxn_manifest["irc"]["by_ts"]["TS2"]["connected_via_rotamer_tolerance"] is False
    assert rxn_manifest["stationary_points"]["TS1"]["status"] == "CONVERGED"
    assert rxn_manifest["stationary_points"]["TS1"]["irc_connected_strict"] is True
    assert rxn_manifest["stationary_points"]["TS1"]["connected_via_rotamer_tolerance"] is True
    assert rxn_manifest["stationary_points"]["TS2"]["connected_via_rotamer_tolerance"] is False

    md_bytes = (out_dir / "stationary_table.md").read_bytes()
    assert b"\r\n" not in md_bytes
    md_text = md_bytes.decode("utf-8")
    assert "True (rotamer)" in md_text
