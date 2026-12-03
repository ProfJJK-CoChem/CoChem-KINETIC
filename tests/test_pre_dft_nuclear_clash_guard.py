"""Zero-mock regression tests for FRICTION-410-03 pre-DFT nuclear-clash guard."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from cochem_kinetic.chem312_specs import (
    MIN_H_H_DIST_ANG,
    MIN_H_HEAVY_DIST_ANG,
    MIN_HEAVY_HEAVY_DIST_ANG,
    check_nuclear_clash,
    write_xyz,
)
from cochem_kinetic.cli import _build_ts_diagnostics, main as cli_main
from cochem_kinetic.rxn_profile import run_pyscf_single_point


# Exact collapsed AIMNet2 HCN->HNC TS geometry observed in CHEM 410 real-student E2E
# (C-N distance collapsed to 0.7568 A while H drifted to z = -14.695 A).
COLLAPSED_HCN_TS_SYMBOLS = ["H", "C", "N"]
COLLAPSED_HCN_TS_COORDS = np.array(
    [
        [0.0, -0.0307697465, -14.6954191713],
        [0.0, -0.0913494208, 9.1398495129],
        [0.0, 0.0804968659, 8.4027861980],
    ],
    dtype=np.float64,
)

VALID_HCN_COORDS = np.array(
    [[0.0, 0.0, -1.066], [0.0, 0.0, 0.0], [0.0, 0.0, 1.153]],
    dtype=np.float64,
)
VALID_HNC_COORDS = np.array(
    [[0.0, 0.0, 2.165], [0.0, 0.0, 0.0], [0.0, 0.0, 1.170]],
    dtype=np.float64,
)


def test_element_aware_nuclear_clash_thresholds() -> None:
    """Reject C-N = 0.757 A collapse while permitting physical triple bonds, O-H, and H2."""
    bad = check_nuclear_clash(COLLAPSED_HCN_TS_SYMBOLS, COLLAPSED_HCN_TS_COORDS)
    assert bad["has_clash"] is True
    assert bad["valid"] is False
    assert bad["min_heavy_heavy_dist_ang"] == pytest.approx(0.756831, abs=1e-4)
    assert bad["violations"][0]["pair_type"] == "heavy-heavy"
    assert bad["violations"][0]["threshold_ang"] == MIN_HEAVY_HEAVY_DIST_ANG
    assert "C1-N2" in bad["summary"]

    # Valid HCN (C#N = 1.153 A, H-C = 1.066 A) passes cleanly
    ok_hcn = check_nuclear_clash(COLLAPSED_HCN_TS_SYMBOLS, VALID_HCN_COORDS)
    assert ok_hcn["has_clash"] is False
    assert ok_hcn["valid"] is True

    # Valid H2 (0.74 A > 0.55 A), including PySCF-style lowercase/indexed labels, and H2O pass cleanly
    for h_labels in (["H", "H"], ["h", "h"], ["H1", "H2"], ["d", "D2"]):
        ok_h2 = check_nuclear_clash(h_labels, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.741]]))
        assert ok_h2["has_clash"] is False, h_labels
        assert ok_h2["thresholds_ang"]["h_h"] == MIN_H_H_DIST_ANG
    ok_h2o = check_nuclear_clash(
        ["O", "H", "H"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]]),
    )
    assert ok_h2o["has_clash"] is False
    assert ok_h2o["thresholds_ang"]["h_heavy"] == MIN_H_HEAVY_DIST_ANG

    # Collapsed H-heavy (< 0.65 A) and H-H (< 0.55 A) are also caught
    bad_oh = check_nuclear_clash(["O", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.50]]))
    assert bad_oh["has_clash"] is True
    assert bad_oh["violations"][0]["pair_type"] == "H-heavy"

    bad_hh = check_nuclear_clash(["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.45]]))
    assert bad_hh["has_clash"] is True
    assert bad_hh["violations"][0]["pair_type"] == "H-H"


def test_run_pyscf_single_point_rejects_collapsed_ts_before_scf() -> None:
    """Direct PySCF single-point entrypoint must fail closed before invoking SCF."""
    with pytest.raises(ValueError, match="Unphysical nuclear clash rejected before DFT single point"):
        run_pyscf_single_point(
            symbols=COLLAPSED_HCN_TS_SYMBOLS,
            coords=COLLAPSED_HCN_TS_COORDS,
            charge=0,
            multiplicity=1,
            basis="sto-3g",
            xc="b3lyp",
            disp="none",
            solvation_model="gas",
            engine="cpu",
        )


def test_ts_diagnostics_flags_unphysical_geometry_even_if_n_imag_is_one() -> None:
    """TS diagnostics must never report CONVERGED_FIRST_ORDER_SADDLE for a collapsed geometry."""
    diag = _build_ts_diagnostics(
        ("TS",),
        {"TS": {"converged": True, "fmax_ev_ang": 0.0004, "method": "eckart_prfo"}},
        {"TS": {"thermo": {"n_imag": 1, "imag_freqs_cm1": [-350.0]}}},
        geometries={"TS": (COLLAPSED_HCN_TS_SYMBOLS, COLLAPSED_HCN_TS_COORDS)},
    )
    assert diag["TS"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert diag["TS"]["geometry_valid"] is False
    assert diag["TS"]["is_first_order_saddle"] is False
    assert "Unphysical nuclear clash" in diag["TS"]["diagnostic_message"]


def test_cli_dft_and_assemble_stages_reject_collapsed_ts_without_wasting_dft(tmp_path: Path) -> None:
    """Real PySCF CLI dft + assemble stages run R/P authentically and fail-close collapsed TS."""
    pytest.importorskip("pyscf")

    out_dir = tmp_path / "hcn_clash_run"
    geom_dir = out_dir / "mlff_geometries"
    write_xyz(geom_dir / "R.xyz", COLLAPSED_HCN_TS_SYMBOLS, VALID_HCN_COORDS, "HCN R")
    write_xyz(geom_dir / "TS.xyz", COLLAPSED_HCN_TS_SYMBOLS, COLLAPSED_HCN_TS_COORDS, "Collapsed TS")
    write_xyz(geom_dir / "P.xyz", COLLAPSED_HCN_TS_SYMBOLS, VALID_HNC_COORDS, "HNC P")

    zero_thermo = {
        "n_imag": 0,
        "imag_freqs_cm1": [],
        "zpe_ha": 0.015,
        "h_corr_ha": 0.018,
        "g_corr_rrho_ha": -0.004,
        "g_corr_qrrho_ha": -0.004,
    }
    ts_thermo = {**zero_thermo, "n_imag": 1, "imag_freqs_cm1": [-350.0]}
    mlff_payload = {
        "case_name": "hcn_clash_guard",
        "reaction_equation": "HCN -> TS -> HNC",
        "pathway_mode": "elementary_3pt",
        "input_mode": "2pt_elementary",
        "stationary_points": ["R", "TS", "P"],
        "charge": 0,
        "multiplicity": 1,
        "temp_k": 298.15,
        "pressure_atm": 1.0,
        "stoichiometry": {
            "valid": True,
            "n_atoms": 3,
            "charge": 0,
            "multiplicity": 1,
            "formula": "CHN",
        },
        "hessians": {
            "R": {"aimnet2_energy_ha": -93.0, "thermo": zero_thermo},
            "TS": {"aimnet2_energy_ha": -92.9, "thermo": ts_thermo},
            "P": {"aimnet2_energy_ha": -92.98, "thermo": zero_thermo},
        },
        "irc": {"TS": {"connected_strict": False}},
    }
    (out_dir / "mlff_stage.json").write_text(json.dumps(mlff_payload, indent=2) + "\n", encoding="utf-8")

    common = [
        "rxn-profile",
        "--input-dir",
        str(geom_dir),
        "--output-dir",
        str(out_dir),
        "--charge",
        "0",
        "--multiplicity",
        "1",
        "--basis",
        "sto-3g",
        "--xc",
        "b3lyp",
        "--disp",
        "none",
        "--solvation-model",
        "gas",
        "--solvent",
        "gas",
        "--dft-engine",
        "cpu",
    ]
    assert cli_main([*common, "--stage", "dft"]) == 0
    dft_stage = json.loads((out_dir / "dft_stage.json").read_text(encoding="utf-8"))
    assert dft_stage["dft_results"]["R"]["converged"] is True
    assert dft_stage["dft_results"]["P"]["converged"] is True
    assert dft_stage["dft_results"]["TS"]["converged"] is False
    assert dft_stage["dft_results"]["TS"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert dft_stage["dft_results"]["TS"]["wall_seconds"] == 0.0
    assert dft_stage["dft_results"]["TS"]["e_tot_ha"] is None

    assert cli_main([*common, "--stage", "assemble"]) == 0
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results["ts_all_first_order"] is False
    assert "TS" in results["unphysical_geometries"]

    with open(out_dir / "stationary_table.csv", encoding="utf-8") as fh:
        rows = {r["state"]: r for r in csv.DictReader(fh)}
    assert rows["R"]["status"] == "CONVERGED"
    assert rows["P"]["status"] == "CONVERGED"
    assert rows["TS"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert rows["TS"]["e_dft_ha"] == "NaN"
    assert rows["TS"]["delta_e_kcal"] == "NaN"
    assert not (out_dir / "ts_polished.xyz").exists()
    assert "ts_polished_rejected_reason" in results

    # Even if a stale dft_stage.json claimed TS converged (with a spoofed clean nuclear_clash dict),
    # assemble_and_export_profile must recheck live coordinates on disk and refuse CONVERGED & ts_polished.xyz.
    dft_stage["dft_results"]["TS"] = {
        "engine": "cpu",
        "converged": True,
        "e_tot_ha": -92.5,
        "nuclear_clash": {"has_clash": False},
        "wall_seconds": 1.0,
    }
    (out_dir / "dft_stage.json").write_text(json.dumps(dft_stage, indent=2) + "\n", encoding="utf-8")
    (out_dir / "ts_polished.xyz").write_text("stale\n", encoding="utf-8")
    assert cli_main([*common, "--stage", "assemble"]) == 0
    results_recheck = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results_recheck["ts_all_first_order"] is False
    assert "TS" in results_recheck["unphysical_geometries"]
    assert results_recheck["states"]["TS"]["dft"]["converged"] is False
    assert results_recheck["states"]["TS"]["dft"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert results_recheck["states"]["TS"]["dft"]["e_tot_ha"] is None
    assert results_recheck["states"]["TS"]["dft"]["nuclear_clash"]["has_clash"] is True
    assert results_recheck["states"]["TS"]["dft_cpu_benchmark"] is None
    assert not (out_dir / "ts_polished.xyz").exists()
    with open(out_dir / "stationary_table.csv", encoding="utf-8") as fh:
        rows_recheck = {r["state"]: r for r in csv.DictReader(fh)}
    assert rows_recheck["TS"]["status"] == "FAILED_UNPHYSICAL_GEOMETRY"
    assert rows_recheck["TS"]["e_dft_ha"] == "NaN"
