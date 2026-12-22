"""
Zero-mock regression & integration tests for CoChem-KINETIC v1.3:
  1. Locked Owner Decision 1a — Tiered G3 Saddle Gate (`evaluate_tiered_g3_saddle`)
     and geometric reactive-bond verification (`verify_active_bond_displacement`):
       (a) |nu_imag| = 95.0 cm^-1 -> Tier 1 PASS
       (b) |nu_imag| = 62.0 cm^-1 + irc_connected_strict=True + active C-N bond (>= 0.15 A) -> Tier 2 PASS
       (c) |nu_imag| = 62.0 cm^-1 + irc_connected_strict=False -> FAIL closed
       (d) |nu_imag| = 26.5 cm^-1 conformational twist -> FAIL closed
       (e) Methyl rotor / dihedral twist fails `verify_active_bond_displacement`
  2. Honest Saddle Status Propagation (`UX-58`, `UX-81`):
       - `stationary_table.md` and `stationary_table.csv` NEVER report `CONVERGED` when
         `mlff_stage.json` reports `FAILED_SADDLE_CONVERGENCE` or `irc_connected_strict == False`.
       - Per-stationary-point status fields (`status`, `gradient_converged`,
         `is_first_order_saddle`, `n_imag`, `imag_freq_cm1`, `irc_connected_strict`,
         `active_bond_displacement_verified`) present in BOTH `mlff_stage.json` and
         `rxn_export_v1/rxn_manifest.json` (`cochem.rxn-export/1`).
  3. 5-Job Parallel DFT Shard Support (`--stage dft_single`, `--stage merge_dft`)
     and exact schema/thermodynamics parity with serial assembly + `rxn_export_v1/`.
  4. `--auto-diffuse-anions` upgrade on `Q = -1` (`def2-TZVPP` -> `def2-tzvppd`),
     tightened `--p-fmax` / `--min-fmax` defaults (`0.005`), and optional student-supplied
     `TS1.xyz`/`TS2.xyz` saddle guess loading.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cochem_kinetic.chem312_specs import STATIONARY_STATES, write_xyz
from cochem_kinetic.cli import _build_ts_diagnostics, build_parser, main as cli_main
from cochem_kinetic.rxn_profile import (
    assemble_and_export_profile,
    compute_rrho_thermochemistry,
    evaluate_tiered_g3_saddle,
    is_basis_downgrade,
    load_reaction_inputs,
    merge_dft_shards,
    resolve_dft_basis,
    sha256_file,
    verify_active_bond_displacement,
)
from kinetic_core.irc_tracer import heavy_atom_kabsch_hungarian_rmsd, heavy_atom_rmsd


# =============================================================================
# 1. Locked Owner Decision 1a — Tiered G3 Saddle Gate & Active-Bond Verification
# =============================================================================


def test_tiered_g3_case_a_strong_saddle_95_cm1_passes() -> None:
    """(a) n_imag == 1 and |nu_imag| = 95.0 >= 80.0 cm^-1 with converged gradient passes Tier 1."""
    res = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-95.0,
        gradient_converged=True,
        geometry_valid=True,
        irc_connected_strict=None,
        active_bond_displacement_verified=None,
    )
    assert res["ts_saddle_valid"] is True
    assert res["is_first_order_saddle"] is True
    assert res["g3_tier"] == "TIER1_STRONG_SADDLE"
    assert res["status"] == "CONVERGED_FIRST_ORDER_SADDLE"
    assert res["abs_imag_freq_cm1"] == pytest.approx(95.0)
    assert "Tier 1" in res["g3_gate_reason"]

    # Gradient failure still fails closed even at |nu_imag| = 95.0
    bad_grad = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-95.0,
        gradient_converged=False,
        geometry_valid=True,
    )
    assert bad_grad["ts_saddle_valid"] is False
    assert bad_grad["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert "gradient" in bad_grad["g3_gate_reason"].lower()


def test_tiered_g3_case_b_soft_saddle_62_cm1_with_strict_irc_and_active_cn_bond_passes() -> None:
    """(b) |nu_imag| = 62.0 cm^-1 + irc_connected_strict=True + real C-N bond change (>= 0.15 A) passes Tier 2."""
    # Real 4-atom aminolysis-like C-N bond formation: C0-N1 contracts from 2.55 A -> 1.47 A (delta = 1.08 A >= 0.15 A)
    symbols = ["C", "N", "O", "H"]
    ep_a = np.array(
        [
            [0.00, 0.00, 0.00],  # C0
            [2.55, 0.00, 0.00],  # N1 (reactant: separated)
            [0.00, 1.22, 0.00],  # O2 (carbonyl)
            [2.55, 0.00, 1.01],  # H3 (on N1)
        ],
        dtype=np.float64,
    )
    ts_coords = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.98, 0.00, 0.00],
            [0.00, 1.26, 0.00],
            [1.98, 0.00, 1.01],
        ],
        dtype=np.float64,
    )
    ep_b = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.47, 0.00, 0.00],  # N1 (product: covalently bonded C-N)
            [0.00, 1.35, 0.00],
            [1.47, 0.00, 1.01],
        ],
        dtype=np.float64,
    )
    # Normalized Cartesian imaginary mode stretching along the C0-N1 bond axis
    imag_mode = np.array(
        [
            [-0.7071, 0.0, 0.0],
            [0.7071, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    ab = verify_active_bond_displacement(
        symbols,
        ts_coords=ts_coords,
        imag_mode_cart=imag_mode,
        endpoint_a_coords=ep_a,
        endpoint_b_coords=ep_b,
    )
    assert ab["verified"] is True
    assert ab["active_pair"] == [0, 1]
    assert ab["active_pair_elements"] == ["C", "N"]
    assert ab["max_reactive_bond_delta_ang"] >= 0.15

    res = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-62.0,
        gradient_converged=True,
        geometry_valid=True,
        irc_connected_strict=True,
        active_bond_displacement_verified=ab["verified"],
    )
    assert res["ts_saddle_valid"] is True
    assert res["is_first_order_saddle"] is True
    assert res["g3_tier"] == "TIER2_VERIFIED_SOFT_SADDLE"
    assert res["status"] == "CONVERGED_FIRST_ORDER_SADDLE"
    assert "Tier 2" in res["g3_gate_reason"]


def test_tiered_g3_case_c_soft_saddle_62_cm1_without_strict_irc_or_active_bond_fails() -> None:
    """(c) |nu_imag| = 62.0 cm^-1 with irc_connected_strict=False (or methyl rotor twist) fails closed."""
    res_no_irc = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-62.0,
        gradient_converged=True,
        geometry_valid=True,
        irc_connected_strict=False,
        active_bond_displacement_verified=True,
    )
    assert res_no_irc["ts_saddle_valid"] is False
    assert res_no_irc["is_first_order_saddle"] is False
    assert res_no_irc["g3_tier"] == "FAIL_TIER2_UNVERIFIED"
    assert res_no_irc["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert "irc_connected_strict=False" in res_no_irc["g3_gate_reason"]

    # Pure methyl rotor twist around C0-C1 bond: all covalent C-C and C-H bond lengths are invariant!
    symbols = ["C", "C", "H", "H", "H"]
    r_ch = 1.09
    sin_t = np.sin(np.deg2rad(109.5))
    cos_t = np.cos(np.deg2rad(109.5))

    def _methyl_rot(phi_deg: float) -> np.ndarray:
        pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.54]]
        for k in range(3):
            ang = np.deg2rad(phi_deg + 120.0 * k)
            pts.append(
                [
                    r_ch * sin_t * np.cos(ang),
                    r_ch * sin_t * np.sin(ang),
                    1.54 - r_ch * cos_t,
                ]
            )
        return np.array(pts, dtype=np.float64)

    rotor_a = _methyl_rot(0.0)
    rotor_ts = _methyl_rot(30.0)
    rotor_b = _methyl_rot(60.0)
    # Tangential rotational displacement of the 3 methyl H atoms around z-axis
    rotor_mode = np.zeros_like(rotor_ts)
    for idx in (2, 3, 4):
        x, y, _ = rotor_ts[idx]
        rotor_mode[idx] = [-y, x, 0.0]
    rotor_mode /= np.linalg.norm(rotor_mode)

    ab_rotor = verify_active_bond_displacement(
        symbols,
        ts_coords=rotor_ts,
        imag_mode_cart=rotor_mode,
        endpoint_a_coords=rotor_a,
        endpoint_b_coords=rotor_b,
    )
    assert ab_rotor["verified"] is False
    assert ab_rotor["max_reactive_bond_delta_ang"] < 0.01

    res_rotor = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-62.0,
        gradient_converged=True,
        geometry_valid=True,
        irc_connected_strict=True,
        active_bond_displacement_verified=ab_rotor["verified"],
    )
    assert res_rotor["ts_saddle_valid"] is False
    assert res_rotor["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert "active_bond_displacement_verified=False" in res_rotor["g3_gate_reason"]


def test_tiered_g3_case_d_conformational_twist_26_5_cm1_always_fails() -> None:
    """(d) |nu_imag| = 26.5 cm^-1 conformational twist fails closed unconditionally (< 50 cm^-1)."""
    res = evaluate_tiered_g3_saddle(
        n_imag=1,
        imag_freq_cm1=-26.5,
        gradient_converged=True,
        geometry_valid=True,
        irc_connected_strict=True,
        active_bond_displacement_verified=True,
    )
    assert res["ts_saddle_valid"] is False
    assert res["is_first_order_saddle"] is False
    assert res["g3_tier"] == "FAIL_IMAG_FREQ_BELOW_TIER2"
    assert res["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert "26.50" in res["g3_gate_reason"]
    assert "50.0" in res["g3_gate_reason"]


# =============================================================================
# 2. Honest Saddle Status Propagation (UX-58, UX-81) & rxn_manifest.json Fields
# =============================================================================


def _make_5pt_profile_fixture() -> tuple[list[str], dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Builds a real, clash-free 5-state C-N/C-O 4-atom model fixture (Q=-1, M=1) with exact RRHO thermo."""
    symbols = ["C", "N", "O", "H"]
    coords_by_state = {
        "R": np.array([[0.0, 0.0, 0.0], [2.80, 0.0, 0.0], [0.0, 1.22, 0.0], [2.80, 0.0, 1.01]], dtype=np.float64),
        "TS1": np.array([[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [0.0, 1.27, 0.0], [1.95, 0.0, 1.01]], dtype=np.float64),
        "Int_tet": np.array([[0.0, 0.0, 0.0], [1.48, 0.0, 0.0], [0.0, 1.38, 0.0], [1.48, 0.0, 1.01]], dtype=np.float64),
        "TS2": np.array([[0.0, 0.0, 0.0], [1.38, 0.0, 0.0], [0.0, 1.92, 0.0], [1.38, 0.0, 1.01]], dtype=np.float64),
        "P": np.array([[0.0, 0.0, 0.0], [1.28, 0.0, 0.0], [0.0, 2.85, 0.0], [1.28, 0.0, 1.01]], dtype=np.float64),
    }
    freqs_min = np.array([320.0, 680.0, 1120.0, 1650.0, 2980.0, 3350.0], dtype=np.float64)
    freqs_ts1 = np.array([-95.0, 410.0, 950.0, 1480.0, 2950.0, 3320.0], dtype=np.float64)
    freqs_ts2 = np.array([-62.0, 390.0, 980.0, 1520.0, 2960.0, 3340.0], dtype=np.float64)

    thermo_map = {
        "R": compute_rrho_thermochemistry(symbols, coords_by_state["R"], freqs_min, phase_mode="pcm"),
        "TS1": compute_rrho_thermochemistry(symbols, coords_by_state["TS1"], freqs_ts1, phase_mode="pcm"),
        "Int_tet": compute_rrho_thermochemistry(symbols, coords_by_state["Int_tet"], freqs_min, phase_mode="pcm"),
        "TS2": compute_rrho_thermochemistry(symbols, coords_by_state["TS2"], freqs_ts2, phase_mode="pcm"),
        "P": compute_rrho_thermochemistry(symbols, coords_by_state["P"], freqs_min, phase_mode="pcm"),
    }
    e_dft_map = {
        "R": -168.420000,
        "TS1": -168.395000,
        "Int_tet": -168.405000,
        "TS2": -168.390000,
        "P": -168.435000,
    }
    stoich = {
        "valid": True,
        "n_atoms": 4,
        "charge": -1,
        "multiplicity": 1,
        "formula": "CHNO-",
        "states_checked": list(STATIONARY_STATES),
    }
    return symbols, coords_by_state, {"thermo": thermo_map, "e_dft": e_dft_map}, stoich


def test_stationary_table_never_prints_converged_on_failed_saddle_or_disconnected_irc(tmp_path: Path) -> None:
    """(e) stationary_table.md & rxn_manifest.json must NEVER show CONVERGED on failed saddle or irc_connected_strict=False."""
    symbols, coords_by_state, data, stoich = _make_5pt_profile_fixture()

    # TS1 fails saddle convergence (|nu_imag|=26.5 conformational twist);
    # TS2 has strong |nu_imag|=180 cm^-1 BUT irc_connected_strict == False!
    thermo_ts1_twist = compute_rrho_thermochemistry(
        symbols,
        coords_by_state["TS1"],
        np.array([-26.5, 410.0, 950.0, 1480.0, 2950.0, 3320.0], dtype=np.float64),
        phase_mode="pcm",
    )
    thermo_ts2_disc = compute_rrho_thermochemistry(
        symbols,
        coords_by_state["TS2"],
        np.array([-180.0, 390.0, 980.0, 1520.0, 2960.0, 3340.0], dtype=np.float64),
        phase_mode="pcm",
    )

    hessians = {
        "R": {"aimnet2_energy_ha": -168.42, "thermo": data["thermo"]["R"]},
        "TS1": {"aimnet2_energy_ha": -168.395, "thermo": thermo_ts1_twist},
        "Int_tet": {"aimnet2_energy_ha": -168.405, "thermo": data["thermo"]["Int_tet"]},
        "TS2": {"aimnet2_energy_ha": -168.390, "thermo": thermo_ts2_disc},
        "P": {"aimnet2_energy_ha": -168.435, "thermo": data["thermo"]["P"]},
    }
    irc_reports = {
        "TS1": {"connected_strict": False, "rmsd_a_ang": 0.42, "rmsd_b_ang": 0.51, "bond_graph_match_a": False, "bond_graph_match_b": False},
        "TS2": {"connected_strict": False, "rmsd_a_ang": 0.35, "rmsd_b_ang": 0.05, "bond_graph_match_a": False, "bond_graph_match_b": True},
    }
    ts_diag = _build_ts_diagnostics(
        ("TS1", "TS2"),
        {
            "TS1": {"converged": True, "fmax_ev_ang": 0.001, "method": "eckart_prfo"},
            "TS2": {"converged": True, "fmax_ev_ang": 0.001, "method": "eckart_prfo"},
        },
        hessians,
        geometries={"TS1": (symbols, coords_by_state["TS1"]), "TS2": (symbols, coords_by_state["TS2"])},
        irc_reports=irc_reports,
        active_bond_reports={"TS1": {"verified": False}, "TS2": {"verified": True}},
    )
    assert ts_diag["TS1"]["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert ts_diag["TS1"]["ts_saddle_valid"] is False

    states_data: dict[str, Any] = {}
    for st in STATIONARY_STATES:
        states_data[st] = {
            "symbols": symbols,
            "coords": coords_by_state[st],
            "hessian": hessians[st],
            # Even when DFT SCF itself converged, TS1 & TS2 MUST NOT print CONVERGED!
            "dft": {
                "converged": True,
                "e_tot_ha": data["e_dft"][st],
                "basis": "def2-tzvppd",
                "engine": "cpu",
                "wall_seconds": 1.2,
            },
        }

    out_dir = tmp_path / "honest_status_run"
    assemble_and_export_profile(
        output_dir=out_dir,
        case_name="honest_status_case",
        reaction_equation="R -> TS1 -> Int_tet -> TS2 -> P",
        states_data=states_data,
        stoich_report=stoich,
        irc_reports=irc_reports,
        metadata={
            "pathway_mode": "stepwise_5pt",
            "input_mode": "5pt_explicit",
            "stationary_points": list(STATIONARY_STATES),
            "ts_diagnostics": ts_diag,
            "temp_k": 298.15,
            "basis": "def2-tzvppd",
            "xc": "wb97m_v",
            "disp": "none",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
        },
    )

    md_text = (out_dir / "stationary_table.md").read_text(encoding="utf-8")
    primary_md = md_text.split("## Bidirectional", 1)[0]
    md_rows = {
        line.split("|")[1].strip(): line.split("|")[2].strip()
        for line in primary_md.splitlines()
        if line.startswith("| ") and not line.startswith("| State") and not line.startswith("| ---")
        and len(line.split("|")) >= 10
    }
    assert md_rows["R"] == "CONVERGED"
    assert md_rows["Int_tet"] == "CONVERGED"
    assert md_rows["P"] == "CONVERGED"
    assert md_rows["TS1"] == "FAILED_SADDLE_CONVERGENCE"
    assert md_rows["TS1"] != "CONVERGED"
    assert md_rows["TS2"] == "FAILED_IRC_DISCONNECTED"
    assert md_rows["TS2"] != "CONVERGED"

    # Verify CSV matches MD
    with open(out_dir / "stationary_table.csv", encoding="utf-8") as fh:
        csv_rows = {r["state"]: r["status"] for r in csv.DictReader(fh)}
    assert csv_rows["TS1"] == "FAILED_SADDLE_CONVERGENCE"
    assert csv_rows["TS2"] == "FAILED_IRC_DISCONNECTED"

    # Verify rxn_export_v1/rxn_manifest.json carries all required per-stationary-point fields
    rxn_manifest = json.loads((out_dir / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    assert rxn_manifest["schema"] == "cochem.rxn-export/1"
    assert rxn_manifest["irc"]["connected"] is False
    for st in STATIONARY_STATES:
        sp = rxn_manifest["stationary_points"][st]
        for req_key in (
            "status",
            "gradient_converged",
            "is_first_order_saddle",
            "n_imag",
            "imag_freq_cm1",
            "irc_connected_strict",
            "active_bond_displacement_verified",
        ):
            assert req_key in sp, f"Missing {req_key!r} on {st}"
    assert rxn_manifest["stationary_points"]["TS1"]["status"] == "FAILED_SADDLE_CONVERGENCE"
    assert rxn_manifest["stationary_points"]["TS1"]["is_first_order_saddle"] is False
    assert rxn_manifest["stationary_points"]["TS1"]["irc_connected_strict"] is False
    assert rxn_manifest["stationary_points"]["TS2"]["status"] == "FAILED_IRC_DISCONNECTED"
    assert rxn_manifest["stationary_points"]["TS2"]["irc_connected_strict"] is False


# =============================================================================
# 3. 5-Job Parallel DFT Shard Merge Parity (`--stage merge_dft`)
# =============================================================================


def test_stage_merge_dft_exact_schema_and_thermodynamics_parity_with_serial_assemble(
    tmp_path: Path,
) -> None:
    """(f) `--stage merge_dft` matches serial `--stage assemble` across dft_stage.json, stationary_table.md, and rxn_export_v1/."""
    symbols, coords_by_state, data, stoich = _make_5pt_profile_fixture()

    mlff_dir = tmp_path / "mlff_stage_out"
    geom_dir = mlff_dir / "mlff_geometries"
    geom_dir.mkdir(parents=True, exist_ok=True)
    for st in STATIONARY_STATES:
        write_xyz(geom_dir / f"{st}.xyz", symbols, coords_by_state[st], f"test {st}")

    hessians = {
        st: {
            "aimnet2_energy_ev": data["e_dft"][st] * 27.211386245988,
            "aimnet2_energy_ha": data["e_dft"][st],
            "fmax_ev_ang": 0.001,
            "thermo": data["thermo"][st],
            "imag_mode_bond_activity": (
                [{"atoms": [0, 1], "label": "C0-N1", "elements": ["C", "N"], "distance_ang": 1.95, "mode_stretch_component": 0.9, "abs_stretch": 0.9}]
                if st == "TS1"
                else (
                    [{"atoms": [0, 2], "label": "C0-O2", "elements": ["C", "O"], "distance_ang": 1.92, "mode_stretch_component": 0.9, "abs_stretch": 0.9}]
                    if st == "TS2"
                    else []
                )
            ),
        }
        for st in STATIONARY_STATES
    }
    irc_reports = {
        "TS1": {
            "connected_strict": True,
            "connected_rmsd": True,
            "orientation": "reverse->A, forward->B",
            "max_com_drift_ang": 1e-12,
            "rmsd_a_ang": 0.012,
            "rmsd_b_ang": 0.018,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
        },
        "TS2": {
            "connected_strict": True,
            "connected_rmsd": True,
            "orientation": "reverse->A, forward->B",
            "max_com_drift_ang": 2e-12,
            "rmsd_a_ang": 0.015,
            "rmsd_b_ang": 0.011,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
        },
    }
    ts_diag = _build_ts_diagnostics(
        ("TS1", "TS2"),
        {
            "TS1": {"converged": True, "fmax_ev_ang": 0.0008, "method": "sella_internal"},
            "TS2": {"converged": True, "fmax_ev_ang": 0.0009, "method": "sella_internal"},
        },
        hessians,
        geometries={"TS1": (symbols, coords_by_state["TS1"]), "TS2": (symbols, coords_by_state["TS2"])},
        irc_reports=irc_reports,
        active_bond_reports={
            "TS1": {"verified": True, "active_pair": [0, 1], "max_reactive_bond_delta_ang": 1.32, "source": "irc_endpoints_and_imag_mode"},
            "TS2": {"verified": True, "active_pair": [0, 2], "max_reactive_bond_delta_ang": 1.47, "source": "irc_endpoints_and_imag_mode"},
        },
    )
    assert ts_diag["TS1"]["ts_saddle_valid"] is True
    assert ts_diag["TS1"]["g3_tier"] == "TIER1_STRONG_SADDLE"
    assert ts_diag["TS2"]["ts_saddle_valid"] is True
    assert ts_diag["TS2"]["g3_tier"] == "TIER2_VERIFIED_SOFT_SADDLE"

    st_status = {
        "R": {"status": "CONVERGED_MINIMUM", "gradient_converged": True, "is_first_order_saddle": False, "n_imag": 0, "imag_freq_cm1": None, "irc_connected_strict": None, "active_bond_displacement_verified": None},
        "TS1": {**ts_diag["TS1"]},
        "Int_tet": {"status": "CONVERGED_MINIMUM", "gradient_converged": True, "is_first_order_saddle": False, "n_imag": 0, "imag_freq_cm1": None, "irc_connected_strict": None, "active_bond_displacement_verified": None},
        "TS2": {**ts_diag["TS2"]},
        "P": {"status": "CONVERGED_MINIMUM", "gradient_converged": True, "is_first_order_saddle": False, "n_imag": 0, "imag_freq_cm1": None, "irc_connected_strict": None, "active_bond_displacement_verified": None},
    }

    mlff_payload = {
        "case_name": "parallel_5pt_parity",
        "course_id": "CHEM312",
        "reaction_equation": "R -> TS1 -> Int_tet -> TS2 -> P",
        "pathway_mode": "stepwise_5pt",
        "input_mode": "5pt_explicit",
        "stationary_points": list(STATIONARY_STATES),
        "stationary_point_status": st_status,
        "dft_gate_passed": True,
        "mlff_gate_strict_passed": True,
        "allow_unconverged_dft": False,
        "dft_gate_reasons": [],
        "charge": -1,
        "multiplicity": 1,
        "temp_k": 298.15,
        "pressure_atm": 1.0,
        "stoichiometry": stoich,
        "ts_diagnostics": ts_diag,
        "hessians": hessians,
        "irc": irc_reports,
    }
    (mlff_dir / "mlff_stage.json").write_text(
        json.dumps(mlff_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # Create 5 per-state DFT shard files inside nested GitHub Actions artifact-style subdirectories
    shards_dir = tmp_path / "downloaded_dft_shards"
    dft_results_serial: dict[str, Any] = {}
    for st in STATIONARY_STATES:
        dft_res = {
            "engine": "cpu",
            "converged": True,
            "e_tot_ha": data["e_dft"][st],
            "e_solvent_ha": -0.092,
            "e_dispersion_ha": 0.0,
            "basis": "def2-tzvppd",
            "basis_requested": "def2-TZVPP",
            "basis_is_diffuse": True,
            "basis_auto_upgraded": True,
            "xc": "wb97m_v",
            "disp": "none",
            "nlc": "vv10",
            "method_label": "DF-wB97M-V",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
            "grid_level": 4,
            "nlc_grid_level": 2,
            "charge": -1,
            "multiplicity": 1,
            "wall_seconds": 12.5,
        }
        dft_results_serial[st] = dft_res
        shard_sub = shards_dir / f"dft-shard-{st}"
        shard_sub.mkdir(parents=True, exist_ok=True)
        shard_obj = {
            "schema": "cochem.kinetic.dft-shard/1",
            "state_name": st,
            "case_name": "parallel_5pt_parity",
            "charge": -1,
            "multiplicity": 1,
            "dft_engine": "cpu",
            "xyz_source": f"mlff_geometries/{st}.xyz",
            "xyz_sha256": sha256_file(geom_dir / f"{st}.xyz"),
            "dft_result": dft_res,
            "cpu_benchmark": None,
        }
        (shard_sub / f"dft_state_{st}.json").write_text(
            json.dumps(shard_obj, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    # Path A: Run CLI `--stage merge_dft` (without --input-dir!)
    merged_out = tmp_path / "merged_out"
    rc_merge = cli_main(
        [
            "rxn-profile",
            "--mlff-dir", str(mlff_dir),
            "--dft-shards-dir", str(shards_dir),
            "--output-dir", str(merged_out),
            "--solvent", "acetonitrile",
            "--temp-k", "298.15",
            "--xc", "wb97m_v",
            "--disp", "none",
            "--basis", "def2-TZVPP",
            "--auto-diffuse-anions",
            "--standard-state", "auto",
            "--dft-engine", "cpu",
            "--stage", "merge_dft",
        ]
    )
    assert rc_merge == 0

    # Path B: Run serial `--stage assemble` on an equivalent directory
    serial_out = tmp_path / "serial_out"
    (serial_out / "mlff_geometries").mkdir(parents=True, exist_ok=True)
    for st in STATIONARY_STATES:
        write_xyz(serial_out / "mlff_geometries" / f"{st}.xyz", symbols, coords_by_state[st], f"test {st}")
    (serial_out / "mlff_stage.json").write_text(
        (mlff_dir / "mlff_stage.json").read_text(encoding="utf-8"), encoding="utf-8", newline="\n"
    )
    (serial_out / "dft_stage.json").write_text(
        json.dumps(
            {
                "dft_engine": "cpu",
                "stationary_points": list(STATIONARY_STATES),
                "dft_results": dft_results_serial,
                "cpu_benchmarks": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_serial = cli_main(
        [
            "rxn-profile",
            "--input-dir", str(serial_out / "mlff_geometries"),
            "--output-dir", str(serial_out),
            "--charge", "-1",
            "--multiplicity", "1",
            "--case-name", "parallel_5pt_parity",
            "--solvent", "acetonitrile",
            "--temp-k", "298.15",
            "--xc", "wb97m_v",
            "--disp", "none",
            "--basis", "def2-TZVPP",
            "--auto-diffuse-anions",
            "--standard-state", "auto",
            "--dft-engine", "cpu",
            "--stage", "assemble",
        ]
    )
    assert rc_serial == 0

    # Verify ALL required rxn_export_v1/ artifacts exist in merged_out
    rxn_dir = merged_out / "rxn_export_v1"
    for required_file in (
        "R.xyz",
        "TS1.xyz",
        "Int_tet.xyz",
        "TS2.xyz",
        "P.xyz",
        "reactant.xyz",
        "ts_guess.xyz",
        "product.xyz",
        "neb_mep.xyz",
        "irc_endpoints.json",
        "rxn_manifest.json",
        "handoff_manifest.json",
    ):
        fpath = rxn_dir / required_file
        assert fpath.is_file(), f"Missing rxn_export_v1/{required_file}"
        # Pure LF check on text outputs
        assert b"\r\n" not in fpath.read_bytes(), f"CRLF detected in rxn_export_v1/{required_file}"

    # Verify exact schema & thermodynamics parity between merged_out and serial_out
    merged_md = (merged_out / "stationary_table.md").read_text(encoding="utf-8")
    serial_md = (serial_out / "stationary_table.md").read_text(encoding="utf-8")
    assert merged_md == serial_md
    assert b"\r\n" not in (merged_out / "stationary_table.md").read_bytes()
    assert b"\r\n" not in (merged_out / "stationary_table.csv").read_bytes()

    merged_manifest = json.loads((merged_out / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    serial_manifest = json.loads((serial_out / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    assert merged_manifest == serial_manifest
    assert merged_manifest["schema"] == "cochem.rxn-export/1"
    assert merged_manifest["dft_basis"] == "def2-tzvppd"
    assert merged_manifest["dft_gate_passed"] is True
    assert merged_manifest["ts_all_tiered_g3_valid"] is True
    assert merged_manifest["stationary_points"]["TS1"]["status"] == "CONVERGED"
    assert merged_manifest["stationary_points"]["TS1"]["g3_tier"] == "TIER1_STRONG_SADDLE"
    assert merged_manifest["stationary_points"]["TS2"]["status"] == "CONVERGED"
    assert merged_manifest["stationary_points"]["TS2"]["g3_tier"] == "TIER2_VERIFIED_SOFT_SADDLE"
    assert merged_manifest["stationary_points"]["TS2"]["irc_connected_strict"] is True
    assert merged_manifest["stationary_points"]["TS2"]["active_bond_displacement_verified"] is True

    merged_results = json.loads((merged_out / "results.json").read_text(encoding="utf-8"))
    serial_results = json.loads((serial_out / "results.json").read_text(encoding="utf-8"))
    assert merged_results["stationary_table"] == serial_results["stationary_table"]
    assert merged_results["barriers"] == serial_results["barriers"]
    assert merged_results["stationary_point_status"] == serial_results["stationary_point_status"]

    # Verify handoff_manifest.json hashes match files on disk
    handoff_m = json.loads((rxn_dir / "handoff_manifest.json").read_text(encoding="utf-8"))
    assert handoff_m["schema"] == "cochem.rxn-export-handoff/1"
    for fname, digest in handoff_m["files_sha256"].items():
        assert sha256_file(rxn_dir / fname) == digest

    # Fail-closed check: missing shard raises FileNotFoundError
    incomplete_shards = tmp_path / "incomplete_shards"
    incomplete_shards.mkdir()
    (incomplete_shards / "dft_state_R.json").write_text(
        (shards_dir / "dft-shard-R" / "dft_state_R.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="TS1"):
        merge_dft_shards(mlff_dir=mlff_dir, dft_shards_dir=incomplete_shards)


# =============================================================================
# 4. `--auto-diffuse-anions` on Q=-1, `--stage dft_single`, `--p-fmax`, TS1/TS2 Guesses
# =============================================================================


def test_auto_diffuse_anions_upgrade_on_q_minus_1_and_dft_single_cli(tmp_path: Path) -> None:
    """(g) `--auto-diffuse-anions` upgrades def2-TZVPP -> def2-tzvppd on Q=-1 and dft_single enforces basis gate."""
    # Direct basis resolver check
    upgraded = resolve_dft_basis("def2-TZVPP", charge=-1, auto_diffuse_anions=True)
    assert upgraded["basis"] == "def2-tzvppd"
    assert upgraded["basis_requested"] == "def2-TZVPP"
    assert upgraded["basis_is_diffuse"] is True
    assert upgraded["basis_auto_upgraded"] is True

    # Set up mlff_dir with Q=-1 and a collapsed TS1 geometry so dft_single exercises
    # mlff_stage.json charge inheritance + basis gate + nuclear-clash fail-closed shard output
    mlff_dir = tmp_path / "anion_mlff"
    geom_dir = mlff_dir / "mlff_geometries"
    geom_dir.mkdir(parents=True)
    collapsed_coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.72]], dtype=np.float64)
    write_xyz(geom_dir / "TS1.xyz", ["C", "N"], collapsed_coords, "collapsed anion TS1")
    (mlff_dir / "mlff_stage.json").write_text(
        json.dumps(
            {
                "case_name": "anion_shard_test",
                "stationary_points": ["R", "TS1", "P"],
                "charge": -1,
                "multiplicity": 1,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Without --auto-diffuse-anions, non-diffuse def2-TZVPP on Q=-1 (inherited from mlff_stage.json!) must fail closed
    shard_out = tmp_path / "shard_out"
    with pytest.raises(ValueError, match="Anionic diffuse basis gate"):
        cli_main(
            [
                "rxn-profile",
                "--mlff-dir", str(mlff_dir),
                "--output-dir", str(shard_out),
                "--state-name", "TS1",
                "--basis", "def2-TZVPP",
                "--stage", "dft_single",
            ]
        )

    # With --auto-diffuse-anions, basis upgrades to def2-tzvppd and writes dft_state_TS1.json
    rc = cli_main(
        [
            "rxn-profile",
            "--mlff-dir", str(mlff_dir),
            "--output-dir", str(shard_out),
            "--state-name", "TS1",
            "--basis", "def2-TZVPP",
            "--auto-diffuse-anions",
            "--stage", "dft_single",
        ]
    )
    assert rc == 0
    shard_path = shard_out / "dft_state_TS1.json"
    assert shard_path.is_file()
    assert b"\r\n" not in shard_path.read_bytes()
    shard = json.loads(shard_path.read_text(encoding="utf-8"))
    assert shard["schema"] == "cochem.kinetic.dft-shard/1"
    assert shard["state_name"] == "TS1"
    assert shard["charge"] == -1
    assert shard["dft_result"]["basis"] == "def2-tzvppd"
    assert shard["dft_result"]["basis_auto_upgraded"] is True
    assert shard["dft_result"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert shard["dft_result"]["wall_seconds"] == 0.0


def test_cli_parser_defaults_p_fmax_and_optional_student_ts1_ts2_loading(tmp_path: Path) -> None:
    """Verify --p-fmax/--min-fmax default 0.005, new stages/flags, and optional TS1.xyz/TS2.xyz discovery."""
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "rxn-profile",
            "--input-dir", str(tmp_path),
            "--output-dir", str(tmp_path / "out"),
            "--stage", "mlff",
            "--allow-unconverged-dft",
        ]
    )
    assert parsed.p_fmax == pytest.approx(0.005)
    assert parsed.min_fmax == pytest.approx(0.005)
    assert parsed.allow_unconverged_dft is True
    assert parsed.stage == "mlff"

    parsed_single = parser.parse_args(
        [
            "rxn-profile",
            "--mlff-dir", str(tmp_path / "mlff"),
            "--output-dir", str(tmp_path / "shard"),
            "--state-name", "TS2",
            "--stage", "dft_single",
        ]
    )
    assert parsed_single.input_dir is None
    assert parsed_single.state_name == "TS2"
    assert parsed_single.stage == "dft_single"

    # Student-supplied TS1.xyz and TS2.xyz inside input_dir are cleanly loaded alongside R, Int_tet, P
    symbols, coords_by_state, _, _ = _make_5pt_profile_fixture()
    in_dir = tmp_path / "student_5pt_with_ts"
    for st in STATIONARY_STATES:
        write_xyz(in_dir / f"{st}.xyz", symbols, coords_by_state[st], f"student {st}")
    loaded = load_reaction_inputs(in_dir)
    assert set(loaded.keys()) == set(STATIONARY_STATES)
    assert loaded["TS1"]["source_filename"] == "TS1.xyz"
    assert loaded["TS2"]["source_filename"] == "TS2.xyz"


# =============================================================================
# 5. Wave D Phase C: POD5-09 (gate_overridden), POD6-05 (Geometric IRC RMSD), POD5-12 (basis_downgrade)
# =============================================================================


def test_pod5_09_gate_overridden_and_publication_eligible_stamps(tmp_path: Path) -> None:
    """POD5-09: Overridden MLFF gate stamps gate_overridden=True & publication_eligible=False in manifest & MD banner."""
    symbols, coords_by_state, data, stoich = _make_5pt_profile_fixture()

    thermo_ts1_twist = compute_rrho_thermochemistry(
        symbols,
        coords_by_state["TS1"],
        np.array([-26.5, 410.0, 950.0, 1480.0, 2950.0, 3320.0], dtype=np.float64),
        phase_mode="pcm",
    )
    hessians = {
        "R": {"aimnet2_energy_ha": -168.42, "thermo": data["thermo"]["R"]},
        "TS1": {"aimnet2_energy_ha": -168.395, "thermo": thermo_ts1_twist},
        "Int_tet": {"aimnet2_energy_ha": -168.405, "thermo": data["thermo"]["Int_tet"]},
        "TS2": {"aimnet2_energy_ha": -168.390, "thermo": data["thermo"]["TS2"]},
        "P": {"aimnet2_energy_ha": -168.435, "thermo": data["thermo"]["P"]},
    }
    states_data = {
        st: {
            "symbols": symbols,
            "coords": coords_by_state[st],
            "hessian": hessians[st],
            "dft": {
                "converged": True,
                "e_tot_ha": data["e_dft"][st],
                "basis": "def2-tzvppd",
                "engine": "cpu",
                "wall_seconds": 1.0,
            },
        }
        for st in STATIONARY_STATES
    }

    out_dir = tmp_path / "gate_overridden_run"
    summary = assemble_and_export_profile(
        output_dir=out_dir,
        case_name="override_teaching_run",
        reaction_equation="R -> TS1 -> Int_tet -> TS2 -> P",
        states_data=states_data,
        stoich_report=stoich,
        irc_reports={"TS1": {"connected_strict": False}, "TS2": {"connected_strict": True}},
        metadata={
            "pathway_mode": "stepwise_5pt",
            "input_mode": "5pt_explicit",
            "stationary_points": list(STATIONARY_STATES),
            "allow_unconverged_dft": True,
            "mlff_gate_strict_passed": False,
            "dft_gate_passed": True,
            "basis": "def2-tzvppd",
            "xc": "wb97m_v",
            "disp": "none",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
        },
    )

    assert summary["gate_overridden"] is True
    assert summary["publication_eligible"] is False
    assert summary["basis_downgrade"] is False

    rxn_manifest = json.loads((out_dir / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    assert rxn_manifest["gate_overridden"] is True
    assert rxn_manifest["allow_unconverged_dft"] is True
    assert rxn_manifest["publication_eligible"] is False
    assert rxn_manifest["basis_downgrade"] is False

    handoff_manifest = json.loads((out_dir / "rxn_export_v1" / "handoff_manifest.json").read_text(encoding="utf-8"))
    assert handoff_manifest["gate_overridden"] is True
    assert handoff_manifest["publication_eligible"] is False

    md_text = (out_dir / "stationary_table.md").read_text(encoding="utf-8")
    assert "MLFF SADDLE GATE OVERRIDDEN" in md_text
    assert "`gate_overridden: true`" in md_text
    assert "`publication_eligible: false`" in md_text


def test_pod6_05_geometric_irc_endpoint_rmsd_and_coords_emission(tmp_path: Path) -> None:
    """POD6-05: Hungarian+Kabsch RMSD and geometric IRC endpoints emitted in irc_endpoints.json & rxn_manifest.json."""
    # Symmetry-permuted heavy atoms (O2 and O3 swapped on asymmetric bent propionate-like C-C-C(=O)O skeleton)
    sym_coo = ["C", "C", "C", "O", "O"]
    coords_a = np.array(
        [
            [0.00, 0.00, 0.00],    # C0 (carboxylate)
            [-1.50, 0.00, 0.00],   # C1
            [-2.20, 1.30, 0.40],   # C2 (off-axis asymmetric tail breaking C2 symmetry)
            [0.70, 1.08, 0.00],    # O3
            [0.70, -1.08, 0.00],   # O4
        ],
        dtype=np.float64,
    )
    coords_swapped = coords_a[[0, 1, 2, 4, 3]].copy()
    direct_rmsd = heavy_atom_rmsd(sym_coo, coords_a, coords_swapped)
    hungarian_rmsd = heavy_atom_kabsch_hungarian_rmsd(sym_coo, coords_a, coords_swapped)
    assert direct_rmsd > 0.5
    assert hungarian_rmsd < 1e-6

    # Full 5-point profile with real forward/reverse IRC endpoint coordinates near adjacent minima
    symbols, coords_by_state, data, stoich = _make_5pt_profile_fixture()
    ts1_rev_ep = coords_by_state["R"] + np.array([[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.0]])
    ts1_fwd_ep = coords_by_state["Int_tet"] + np.array([[0.0, 0.01, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, -0.01], [0.0, 0.0, 0.0]])
    ts2_rev_ep = coords_by_state["Int_tet"] + np.array([[0.01, 0.0, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.0]])
    ts2_fwd_ep = coords_by_state["P"] + np.array([[0.0, 0.01, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.0]])

    irc_reports = {
        "TS1": {
            "connected_strict": True,
            "connected_rmsd": True,
            "orientation": "reverse->A, forward->B",
            "max_com_drift_ang": 1e-12,
            "rmsd_a_ang": 0.01,
            "rmsd_b_ang": 0.01,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
            "reverse_endpoint_coords": ts1_rev_ep,
            "forward_endpoint_coords": ts1_fwd_ep,
        },
        "TS2": {
            "connected_strict": True,
            "connected_rmsd": True,
            "orientation": "reverse->A, forward->B",
            "max_com_drift_ang": 1e-12,
            "rmsd_a_ang": 0.01,
            "rmsd_b_ang": 0.01,
            "bond_graph_match_a": True,
            "bond_graph_match_b": True,
            "reverse_endpoint_coords": ts2_rev_ep,
            "forward_endpoint_coords": ts2_fwd_ep,
        },
    }
    states_data = {
        st: {
            "symbols": symbols,
            "coords": coords_by_state[st],
            "hessian": {"aimnet2_energy_ha": data["e_dft"][st], "thermo": data["thermo"][st]},
            "dft": {
                "converged": True,
                "e_tot_ha": data["e_dft"][st],
                "basis": "def2-tzvppd",
                "engine": "cpu",
                "wall_seconds": 1.0,
            },
        }
        for st in STATIONARY_STATES
    }

    out_dir = tmp_path / "pod6_05_geom_irc"
    summary = assemble_and_export_profile(
        output_dir=out_dir,
        case_name="pod6_05_case",
        reaction_equation="R -> TS1 -> Int_tet -> TS2 -> P",
        states_data=states_data,
        stoich_report=stoich,
        irc_reports=irc_reports,
        metadata={
            "pathway_mode": "stepwise_5pt",
            "input_mode": "5pt_explicit",
            "stationary_points": list(STATIONARY_STATES),
            "basis": "def2-tzvppd",
            "xc": "wb97m_v",
            "disp": "none",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
        },
    )
    assert summary["publication_eligible"] is True
    assert summary["gate_overridden"] is False
    assert summary["basis_downgrade"] is False

    rxn_dir = out_dir / "rxn_export_v1"
    for ep_xyz in (
        "irc_ts1_forward_end.xyz",
        "irc_ts1_reverse_end.xyz",
        "irc_ts2_forward_end.xyz",
        "irc_ts2_reverse_end.xyz",
    ):
        ep_path = rxn_dir / ep_xyz
        assert ep_path.is_file(), f"Missing {ep_xyz}"
        assert b"\r\n" not in ep_path.read_bytes()

    irc_ep_json = json.loads((rxn_dir / "irc_endpoints.json").read_text(encoding="utf-8"))
    assert irc_ep_json["schema"] == "cochem.irc-endpoints/1"
    ts2_ep = irc_ep_json["ts_irc"]["TS2"]
    assert ts2_ep["irc_matched_minima"] == {"reverse": "Int_tet", "forward": "P"}
    assert ts2_ep["irc_forward_rmsd_angstrom"] < 0.05
    assert ts2_ep["irc_reverse_rmsd_angstrom"] < 0.05
    assert ts2_ep["forward_endpoint_xyz_relpath"] == "rxn_export_v1/irc_ts2_forward_end.xyz"
    assert ts2_ep["reverse_endpoint_xyz_relpath"] == "rxn_export_v1/irc_ts2_reverse_end.xyz"
    assert len(ts2_ep["forward_endpoint_coords"]) == 4
    assert len(ts2_ep["reverse_endpoint_coords"]) == 4

    rxn_manifest = json.loads((rxn_dir / "rxn_manifest.json").read_text(encoding="utf-8"))
    ts2_m = rxn_manifest["stationary_points"]["TS2"]
    assert ts2_m["n_imag"] == 1
    assert ts2_m["nu_imag_cm1"] == pytest.approx(-62.0)
    assert ts2_m["imag_freq_cm1"] == pytest.approx(-62.0)
    assert ts2_m["active_bond_displacement_angstrom"] >= 0.15
    assert ts2_m["irc_forward_rmsd_angstrom"] == pytest.approx(ts2_ep["irc_forward_rmsd_angstrom"])
    assert ts2_m["irc_reverse_rmsd_angstrom"] == pytest.approx(ts2_ep["irc_reverse_rmsd_angstrom"])
    assert ts2_m["irc_matched_minima"] == {"reverse": "Int_tet", "forward": "P"}
    assert ts2_m["irc_forward_endpoint_xyz_relpath"] == "rxn_export_v1/irc_ts2_forward_end.xyz"
    assert ts2_m["irc_reverse_endpoint_xyz_relpath"] == "rxn_export_v1/irc_ts2_reverse_end.xyz"


def test_pod5_12_basis_downgrade_stamp_and_docstring_clean(tmp_path: Path) -> None:
    """POD5-12: Stale '(or def2-SVP' docstring removed and smaller basis stamps basis_downgrade=True."""
    import cochem_kinetic.rxn_profile as rp_mod

    assert "(or def2-SVP" not in (rp_mod.__doc__ or "")

    # Basis downgrade classification preserves --auto-diffuse-anions upgrade on Q=-1
    assert is_basis_downgrade("def2-TZVPP", charge=0) is False
    assert is_basis_downgrade("def2-tzvppd", charge=-1) is False
    assert is_basis_downgrade("def2-TZVPP", charge=-1) is True
    assert is_basis_downgrade("def2-SVP", charge=0) is True
    assert is_basis_downgrade("def2-SVPD", charge=-1) is True
    assert is_basis_downgrade("def2-TZVP", charge=0) is True
    assert is_basis_downgrade("sto-3g", charge=0) is True

    upgraded = resolve_dft_basis("def2-TZVPP", charge=-1, auto_diffuse_anions=True)
    assert is_basis_downgrade(upgraded["basis"], charge=-1) is False

    # End-to-end rxn_manifest.json stamp when smaller basis def2-SVPD is passed
    symbols, coords_by_state, data, stoich = _make_5pt_profile_fixture()
    states_data = {
        st: {
            "symbols": symbols,
            "coords": coords_by_state[st],
            "hessian": {"aimnet2_energy_ha": data["e_dft"][st], "thermo": data["thermo"][st]},
            "dft": {
                "converged": True,
                "e_tot_ha": data["e_dft"][st],
                "basis": "def2-svpd",
                "engine": "cpu",
                "wall_seconds": 0.5,
            },
        }
        for st in STATIONARY_STATES
    }
    out_dir = tmp_path / "downgraded_basis_run"
    summary = assemble_and_export_profile(
        output_dir=out_dir,
        case_name="basis_downgrade_case",
        reaction_equation="R -> TS1 -> Int_tet -> TS2 -> P",
        states_data=states_data,
        stoich_report=stoich,
        irc_reports={"TS1": {"connected_strict": True}, "TS2": {"connected_strict": True}},
        metadata={
            "pathway_mode": "stepwise_5pt",
            "input_mode": "5pt_explicit",
            "stationary_points": list(STATIONARY_STATES),
            "basis": "def2-svpd",
            "xc": "wb97m_v",
            "disp": "none",
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
        },
    )
    assert summary["basis_downgrade"] is True
    assert summary["publication_eligible"] is False

    rxn_manifest = json.loads((out_dir / "rxn_export_v1" / "rxn_manifest.json").read_text(encoding="utf-8"))
    assert rxn_manifest["basis_downgrade"] is True
    assert rxn_manifest["publication_eligible"] is False
    md_text = (out_dir / "stationary_table.md").read_text(encoding="utf-8")
    assert "`basis_downgrade=true`" in md_text
