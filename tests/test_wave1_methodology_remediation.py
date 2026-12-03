"""Real zero-mock tests for Wave 1 C14 scientific methodology remediations.

Covers:
  1. Anionic diffuse basis gate (`def2-tzvppd` default, non-diffuse refusal, auto-upgrade provenance).
  2. Elevated DFT grid (`grid_level=4`) and explicit VV10 NLC grid (`nlc_grid_level=2`).
  3. Open-shell AIMNet2 safety guard (`multiplicity > 1` refused on closed-shell `aimnet2`).
  4. Solution 1 atm -> 1 M standard-state shift (`+R*T*ln(R_L_atm*T/P) = +1.894 kcal/mol` at 298.15 K),
     bimolecular `Delta n * 1.894 kcal/mol` barrier assembly, and explicit `geometry_phase_caveat`.
  5. Real PySCF anionic single-point (`OH-`, Q=-1) with DF-wB97M-V/def2-tzvppd + C-PCM(acetonitrile).
"""

from __future__ import annotations

import csv
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cochem_kinetic.chem312_specs import write_xyz
from cochem_kinetic.cli import build_parser, main as cli_main
from cochem_kinetic.rxn_profile import (
    DEFAULT_ANION_DFT_BASIS,
    DEFAULT_DFT_BASIS,
    DEFAULT_DFT_GRID_LEVEL,
    DEFAULT_DFT_NLC_GRID_LEVEL,
    GEOMETRY_PHASE_CAVEAT,
    R_KCAL_MOL_K,
    R_L_ATM_MOL_K,
    assemble_and_export_profile,
    assemble_barrier_thermochemistry,
    build_aimnet2_calculator,
    compute_rrho_thermochemistry,
    compute_standard_state_shift_kcal,
    count_covalent_fragments,
    infer_state_molecularity,
    is_diffuse_basis,
    resolve_dft_basis,
    run_pyscf_single_point,
    validate_aimnet2_spin_model,
)

OH_SYMBOLS = ["O", "H"]
OH_COORDS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.964]], dtype=np.float64)

H2O_SYMBOLS = ["O", "H", "H"]
H2O_COORDS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.757, 0.586, 0.0],
        [-0.757, 0.586, 0.0],
    ],
    dtype=np.float64,
)
H2O_FREQS_CM1 = np.array([1595.0, 3657.0, 3756.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Anionic diffuse basis gate
# ---------------------------------------------------------------------------


def test_is_diffuse_basis_classification() -> None:
    for diffuse in (
        "def2-tzvppd",
        "def2-TZVPPD",
        "def2-tzvpd",
        "def2-svpd",
        "def2-qzvppd",
        "ma-def2-tzvpp",
        "ma-def2-tzvp",
        "aug-cc-pvtz",
        "aug-cc-pvdz",
        "6-31+g*",
        "6-311++g**",
    ):
        assert is_diffuse_basis(diffuse) is True, diffuse

    for non_diffuse in (
        "def2-tzvpp",
        "def2-tzvp",
        "def2-svp",
        "def2-qzvpp",
        "cc-pvtz",
        "sto-3g",
        "6-31g*",
    ):
        assert is_diffuse_basis(non_diffuse) is False, non_diffuse


def test_resolve_dft_basis_defaults_refusal_auto_upgrade_and_override() -> None:
    # Default basis depends on charge sign
    neutral_default = resolve_dft_basis(None, charge=0)
    assert neutral_default["basis"] == DEFAULT_DFT_BASIS == "def2-tzvpp"

    anion_default = resolve_dft_basis(None, charge=-1)
    assert anion_default["basis"] == DEFAULT_ANION_DFT_BASIS == "def2-tzvppd"
    assert anion_default["basis_is_diffuse"] is True
    assert anion_default["basis_provenance_note"] is not None

    # Non-diffuse anion fails closed by default
    for bad_basis in ("def2-tzvpp", "def2-tzvp", "def2-svp", "cc-pvtz"):
        with pytest.raises(ValueError, match="Anionic diffuse basis gate"):
            resolve_dft_basis(bad_basis, charge=-1)

    # Auto-upgrade with provenance
    upgraded_tzvpp = resolve_dft_basis("def2-tzvpp", charge=-1, auto_diffuse_anions=True)
    assert upgraded_tzvpp["basis"] == "def2-tzvppd"
    assert upgraded_tzvpp["basis_requested"] == "def2-tzvpp"
    assert upgraded_tzvpp["basis_is_diffuse"] is True
    assert upgraded_tzvpp["basis_auto_upgraded"] is True
    assert "def2-tzvppd" in str(upgraded_tzvpp["basis_provenance_note"])

    upgraded_tzvp = resolve_dft_basis("def2-tzvp", charge=-1, auto_diffuse_anions=True)
    assert upgraded_tzvp["basis"] == "def2-tzvpd"
    assert upgraded_tzvp["basis_auto_upgraded"] is True

    # Explicit override allowed with provenance flag
    override = resolve_dft_basis("def2-tzvpp", charge=-1, allow_non_diffuse_anion=True)
    assert override["basis"] == "def2-tzvpp"
    assert override["basis_is_diffuse"] is False
    assert override["non_diffuse_anion_override"] is True
    assert "allow_non_diffuse_anion=True" in str(override["basis_provenance_note"])


@pytest.mark.parametrize("bad_basis", ["def2-tzvpp", "def2-tzvp", "def2-svp"])
def test_run_pyscf_single_point_refuses_non_diffuse_anion_fail_closed(bad_basis: str) -> None:
    """Anionic single-point with non-diffuse basis fails closed before importing PySCF."""
    with pytest.raises(ValueError, match="Anionic diffuse basis gate"):
        run_pyscf_single_point(
            symbols=OH_SYMBOLS,
            coords=OH_COORDS,
            charge=-1,
            multiplicity=1,
            basis=bad_basis,
            solvation_model="pcm",
            solvent_name="acetonitrile",
        )


def test_cli_dft_stage_refuses_non_diffuse_anion_fail_closed(tmp_path: Path) -> None:
    out_dir = tmp_path / "anion_refused"
    with pytest.raises(ValueError, match="Anionic diffuse basis gate"):
        cli_main(
            [
                "rxn-profile",
                "--input-dir",
                str(tmp_path / "missing"),
                "--output-dir",
                str(out_dir),
                "--charge",
                "-1",
                "--multiplicity",
                "1",
                "--basis",
                "def2-tzvpp",
                "--stage",
                "dft",
            ]
        )
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 2. Grid defaults & real PySCF anionic single-point verification
# ---------------------------------------------------------------------------


def test_dft_grid_and_nlc_grid_defaults() -> None:
    assert DEFAULT_DFT_GRID_LEVEL == 4
    assert DEFAULT_DFT_NLC_GRID_LEVEL == 2

    sig = inspect.signature(run_pyscf_single_point)
    assert sig.parameters["grid_level"].default == 4
    assert sig.parameters["nlc_grid_level"].default == 2

    args = build_parser().parse_args(["rxn-profile", "--input-dir", "in_dir", "--output-dir", "out_dir"])
    assert args.grid_level == 4
    assert args.nlc_grid_level == 2
    assert args.basis is None
    assert args.standard_state == "auto"


def test_real_pyscf_anionic_oh_minus_diffuse_grid4_nlc2_cpcm_acetonitrile() -> None:
    """Real PySCF 2.14.0 calculation on OH- (Q=-1): def2-tzvppd, grid=4, nlc_grid=2, C-PCM(MeCN)."""
    pytest.importorskip("pyscf")
    res = run_pyscf_single_point(
        symbols=OH_SYMBOLS,
        coords=OH_COORDS,
        charge=-1,
        multiplicity=1,
        basis=None,  # Must default to def2-tzvppd for anions
        xc="wb97m_v",
        disp="none",
        solvent_name="acetonitrile",
        solvation_model="pcm",
        engine="cpu",
    )
    assert res["converged"] is True
    assert res["basis"] == "def2-tzvppd"
    assert res["basis_is_diffuse"] is True
    assert res["grid_level"] == 4
    assert res["nlc_grid_level"] == 2
    assert res["nlc"] == "vv10"
    assert res["disp"] == "none"
    assert res["method_label"] == "DF-wB97M-V"
    assert res["solvation_model"] == "pcm"
    assert res["solvent_name"] == "acetonitrile"
    assert res["eps"] == pytest.approx(35.688)
    assert res["charge"] == -1
    assert res["multiplicity"] == 1
    assert res["n_electrons"] == 10
    assert res["n_ao"] == 57
    assert res["e_solvent_ha"] < -0.05  # Strong anionic solvation stabilization in MeCN
    assert -76.1 < res["e_tot_ha"] < -75.7


def test_real_pyscf_anionic_auto_diffuse_upgrade_with_provenance() -> None:
    """Passing non-diffuse def2-tzvpp with auto_diffuse_anions=True upgrades to def2-tzvppd cleanly."""
    pytest.importorskip("pyscf")
    res = run_pyscf_single_point(
        symbols=OH_SYMBOLS,
        coords=OH_COORDS,
        charge=-1,
        multiplicity=1,
        basis="def2-tzvpp",
        auto_diffuse_anions=True,
        xc="wb97m_v",
        disp="none",
        solvent_name="acetonitrile",
        solvation_model="pcm",
        engine="cpu",
    )
    assert res["converged"] is True
    assert res["basis"] == "def2-tzvppd"
    assert res["basis_requested"] == "def2-tzvpp"
    assert res["basis_auto_upgraded"] is True
    assert res["basis_is_diffuse"] is True
    assert "def2-tzvppd" in str(res["basis_provenance_note"])
    assert res["grid_level"] == 4
    assert res["nlc_grid_level"] == 2


# ---------------------------------------------------------------------------
# 3. Open-shell AIMNet2 safety guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mult", [2, 3, 4])
@pytest.mark.parametrize(
    "model",
    [
        "aimnet2",
        "aimnet2_wb97m",
        "aimnet2_b973c",
        "aimnet2_nse_custom.jpt",
        "/tmp/aimnet2_nse.pt",
        "C:/models/aimnet2_nse_unverified.pt",
        "aimnet2_nse_v2",
    ],
)
def test_open_shell_aimnet2_safety_guard_refuses_closed_shell_model(mult: int, model: str) -> None:
    """Standard closed-shell aimnet2 and arbitrary aimnet2_nse*-prefixed local paths fail closed for mult > 1."""
    with pytest.raises(ValueError, match="Open-shell AIMNet2 safety guard"):
        validate_aimnet2_spin_model(multiplicity=mult, model=model)
    with pytest.raises(ValueError, match="Open-shell AIMNet2 safety guard"):
        build_aimnet2_calculator(charge=0, multiplicity=mult, model=model)


def test_open_shell_aimnet2_safety_guard_allows_nse_and_singlet() -> None:
    assert validate_aimnet2_spin_model(multiplicity=1, model="aimnet2") == "aimnet2"
    assert validate_aimnet2_spin_model(multiplicity=2, model="aimnet2_nse") == "aimnet2_nse"
    assert validate_aimnet2_spin_model(multiplicity=3, model="aimnet2-nse") == "aimnet2-nse"
    assert (
        validate_aimnet2_spin_model(
            multiplicity=2,
            model="/tmp/aimnet2_nse_verified.jpt",
            open_shell_qualified=True,
        )
        == "/tmp/aimnet2_nse_verified.jpt"
    )
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
        validate_aimnet2_spin_model(multiplicity=0, model="aimnet2")


@pytest.mark.parametrize("bad_model", ["aimnet2", "/tmp/aimnet2_nse.pt"])
def test_cli_mlff_stage_refuses_open_shell_standard_aimnet2(tmp_path: Path, bad_model: str) -> None:
    out_dir = tmp_path / "open_shell_refused"
    with pytest.raises(ValueError, match="Open-shell AIMNet2 safety guard"):
        cli_main(
            [
                "rxn-profile",
                "--input-dir",
                str(tmp_path / "missing"),
                "--output-dir",
                str(out_dir),
                "--charge",
                "0",
                "--multiplicity",
                "2",
                "--aimnet-model",
                bad_model,
                "--stage",
                "mlff",
            ]
        )
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 4. Solution 1 atm -> 1 M standard-state correction & geometry/phase caveat
# ---------------------------------------------------------------------------


def test_standard_state_1atm_to_1M_shift_exact_formula() -> None:
    shift_298 = compute_standard_state_shift_kcal(temp_k=298.15, pressure_atm=1.0, delta_n=1.0)
    expected_298 = R_KCAL_MOL_K * 298.15 * math.log(R_L_ATM_MOL_K * 298.15 / 1.0)
    assert shift_298 == pytest.approx(expected_298, rel=1e-12)
    assert shift_298 == pytest.approx(1.894328, abs=1e-5)
    assert round(shift_298, 3) == 1.894

    # Bimolecular association (Delta n = -1)
    shift_bimol = compute_standard_state_shift_kcal(temp_k=298.15, pressure_atm=1.0, delta_n=-1.0)
    assert shift_bimol == pytest.approx(-shift_298, rel=1e-12)

    # Temperature dependence at 350 K
    shift_350 = compute_standard_state_shift_kcal(temp_k=350.0, pressure_atm=1.0, delta_n=1.0)
    expected_350 = R_KCAL_MOL_K * 350.0 * math.log(R_L_ATM_MOL_K * 350.0 / 1.0)
    assert shift_350 == pytest.approx(expected_350, rel=1e-12)
    assert shift_350 > shift_298


def test_compute_rrho_thermochemistry_solution_standard_state_and_caveat() -> None:
    thermo_gas = compute_rrho_thermochemistry(
        symbols=H2O_SYMBOLS,
        coords=H2O_COORDS,
        freqs_cm1=H2O_FREQS_CM1,
        temp_k=298.15,
        pressure_atm=1.0,
        phase_mode="gas",
    )
    thermo_sol = compute_rrho_thermochemistry(
        symbols=H2O_SYMBOLS,
        coords=H2O_COORDS,
        freqs_cm1=H2O_FREQS_CM1,
        temp_k=298.15,
        pressure_atm=1.0,
        phase_mode="pcm",
    )
    thermo_sol_10atm = compute_rrho_thermochemistry(
        symbols=H2O_SYMBOLS,
        coords=H2O_COORDS,
        freqs_cm1=H2O_FREQS_CM1,
        temp_k=298.15,
        pressure_atm=10.0,
        phase_mode="pcm",
    )

    expected_shift = compute_standard_state_shift_kcal(298.15, 1.0, delta_n=1.0)
    assert thermo_gas["standard_state"] == "1atm_gas"
    assert thermo_gas["standard_state_shift_applied_kcal_mol"] == pytest.approx(0.0)
    assert thermo_gas["geometry_phase_caveat"] is None

    assert thermo_sol["standard_state"] == "1M_solution"
    assert thermo_sol["standard_state_shift_applied_kcal_mol"] == pytest.approx(expected_shift, rel=1e-12)
    assert (thermo_sol["g_corr_rrho_kcal"] - thermo_gas["g_corr_rrho_kcal"]) == pytest.approx(
        expected_shift, rel=1e-12
    )
    assert (thermo_sol["g_corr_qrrho_kcal"] - thermo_gas["g_corr_qrrho_kcal"]) == pytest.approx(
        expected_shift, rel=1e-12
    )
    assert thermo_sol["geometry_phase_caveat"] == GEOMETRY_PHASE_CAVEAT

    # Physical invariance: 1 M standard-state free energy is independent of ideal-gas reference pressure P
    assert thermo_sol_10atm["g_corr_rrho_1M_kcal"] == pytest.approx(
        thermo_sol["g_corr_rrho_1M_kcal"], abs=1e-11
    )
    assert thermo_sol_10atm["g_corr_qrrho_1M_kcal"] == pytest.approx(
        thermo_sol["g_corr_qrrho_1M_kcal"], abs=1e-11
    )


def test_barrier_and_profile_assembly_1atm_vs_1M_bimolecular_and_caveat(tmp_path: Path) -> None:
    expected_shift = compute_standard_state_shift_kcal(298.15, 1.0, delta_n=1.0)

    # Direct barrier helper: bimolecular association A + B -> TS (delta_n = -1)
    bimol = assemble_barrier_thermochemistry(
        delta_g_1atm_kcal_mol=18.500,
        delta_n=-1,
        temp_k=298.15,
        pressure_atm=1.0,
        phase_mode="pcm",
    )
    assert bimol["standard_state"] == "1M_solution"
    assert bimol["delta_g_1atm_kcal_mol"] == pytest.approx(18.500)
    assert bimol["delta_g_1M_kcal_mol"] == pytest.approx(18.500 - expected_shift, rel=1e-12)
    assert bimol["delta_g_active_kcal_mol"] == pytest.approx(bimol["delta_g_1M_kcal_mol"], rel=1e-12)
    assert bimol["geometry_phase_caveat"] == GEOMETRY_PHASE_CAVEAT

    # Full profile assembly with solution-phase thermo (must NOT double-count 1 atm -> 1 M shift)
    thermo_r = compute_rrho_thermochemistry(
        symbols=H2O_SYMBOLS, coords=H2O_COORDS, freqs_cm1=H2O_FREQS_CM1, temp_k=298.15, phase_mode="pcm"
    )
    thermo_ts = compute_rrho_thermochemistry(
        symbols=H2O_SYMBOLS,
        coords=H2O_COORDS,
        freqs_cm1=np.array([-420.0, 3657.0, 3756.0], dtype=np.float64),
        temp_k=298.15,
        phase_mode="pcm",
    )
    states_data = {
        "R": {
            "symbols": H2O_SYMBOLS,
            "coords": H2O_COORDS,
            "n_molecules": 2,
            "hessian": {"thermo": thermo_r, "aimnet2_energy_ha": -76.40},
            "dft": {"converged": True, "e_tot_ha": -76.42, "wall_seconds": 0.1, "engine": "cpu"},
        },
        "TS": {
            "symbols": H2O_SYMBOLS,
            "coords": H2O_COORDS,
            "n_molecules": 1,
            "hessian": {"thermo": thermo_ts, "aimnet2_energy_ha": -76.38},
            "dft": {"converged": True, "e_tot_ha": -76.40, "wall_seconds": 0.1, "engine": "cpu"},
        },
        "P": {
            "symbols": H2O_SYMBOLS,
            "coords": H2O_COORDS,
            "n_molecules": 1,
            "hessian": {"thermo": thermo_r, "aimnet2_energy_ha": -76.43},
            "dft": {"converged": True, "e_tot_ha": -76.45, "wall_seconds": 0.1, "engine": "cpu"},
        },
    }
    exported = assemble_and_export_profile(
        output_dir=tmp_path / "bimol_sol",
        case_name="bimol_solution_test",
        reaction_equation="A + B -> TS -> P",
        states_data=states_data,
        stoich_report={"formula": "H2O", "n_atoms": 3, "charge": -1, "multiplicity": 1},
        irc_reports={},
        metadata={
            "temp_k": 298.15,
            "pressure_atm": 1.0,
            "solvation_model": "pcm",
            "solvent_name": "acetonitrile",
            "eps": 35.688,
            "stationary_points": ["R", "TS", "P"],
        },
    )

    results = json.loads(Path(exported["results_path"]).read_text(encoding="utf-8"))
    assert results["phase_mode"] == "pcm"
    assert results["standard_state"] == "1M_solution"
    assert results["standard_state_shift_1atm_to_1M_kcal_mol"] == pytest.approx(expected_shift, rel=1e-12)
    assert results["geometry_phase_caveat"] == GEOMETRY_PHASE_CAVEAT

    ts_barrier = results["barriers"]["TS"]
    assert ts_barrier["delta_n"] == -1
    assert (ts_barrier["delta_g_1M_kcal_mol"] - ts_barrier["delta_g_1atm_kcal_mol"]) == pytest.approx(
        -expected_shift, rel=1e-12
    )
    assert ts_barrier["geometry_phase_caveat"] == GEOMETRY_PHASE_CAVEAT

    with open(exported["csv_path"], encoding="utf-8") as fh:
        rows_by_state = {r["state"]: r for r in csv.DictReader(fh)}
    dg_1atm_ts = float(rows_by_state["TS"]["delta_g_1atm_kcal_mol"])
    dg_1M_ts = float(rows_by_state["TS"]["delta_g_1M_kcal_mol"])
    assert (dg_1M_ts - dg_1atm_ts) == pytest.approx(-expected_shift, abs=1e-3)
    assert float(rows_by_state["TS"]["delta_g_qrrho_kcal"]) == pytest.approx(dg_1M_ts, abs=1e-4)

    md_text = Path(exported["md_path"]).read_text(encoding="utf-8")
    assert "1M_solution" in md_text
    assert GEOMETRY_PHASE_CAVEAT in md_text
    assert "`DF-wB97M-V/def2-tzvppd`" in md_text


def test_cli_end_to_end_bimolecular_standard_state_auto_fragment_and_explicit_flags(
    tmp_path: Path,
) -> None:
    """Real zero-mock CLI-path test verifying bimolecular -1.894328 kcal/mol flows end-to-end through cli.py."""
    expected_shift = compute_standard_state_shift_kcal(298.15, 1.0, delta_n=1.0)

    # Bimolecular reactant R: separated OH- + H2CO (5 atoms, 2 covalent connected components)
    syms = ["C", "O", "H", "H", "O", "H"]
    # Separated R: H2CO near origin + OH- shifted 5.0 A along +x
    r_separated = np.array(
        [
            [0.000, 0.000, 0.000],   # C
            [0.000, 1.210, 0.000],   # O (carbonyl)
            [-0.940, -0.580, 0.000], # H
            [0.940, -0.580, 0.000],  # H
            [5.000, 0.000, 0.000],   # O (hydroxide, separated by 5 A)
            [5.964, 0.000, 0.000],   # H (hydroxide)
        ],
        dtype=np.float64,
    )
    # TS: forming C...O bond at 2.05 A (beyond 1.25*(0.76+0.66)=1.775 A covalent cutoff, yet TS must be 1 activated complex!)
    ts_coords = np.array(
        [
            [0.000, 0.000, 0.000],
            [0.000, 1.240, 0.000],
            [-0.940, -0.580, 0.150],
            [0.940, -0.580, 0.150],
            [0.000, -0.350, 2.020],
            [0.000, -1.300, 2.200],
        ],
        dtype=np.float64,
    )
    # Product adduct P: tetrahedral gem-diolate HOCH2O- (1 covalent connected component)
    p_adduct = np.array(
        [
            [0.000, 0.000, 0.000],
            [0.000, 1.360, -0.450],
            [-0.900, -0.550, -0.350],
            [0.900, -0.550, -0.350],
            [0.000, -0.150, 1.430],
            [0.000, -1.080, 1.680],
        ],
        dtype=np.float64,
    )

    # Verify covalent fragment counter directly
    assert count_covalent_fragments(syms, r_separated) == 2
    assert count_covalent_fragments(syms, p_adduct) == 1
    inferred = infer_state_molecularity(
        {
            "R": {"symbols": syms, "coords": r_separated},
            "TS": {"symbols": syms, "coords": ts_coords},
            "P": {"symbols": syms, "coords": p_adduct},
        }
    )
    assert inferred == {"R": 2, "TS": 1, "P": 1}

    freqs_min = np.array([250.0, 520.0, 980.0, 1150.0, 1280.0, 1450.0, 1680.0, 2900.0, 2980.0, 3650.0], dtype=np.float64)
    freqs_ts = np.array([-320.0, 480.0, 920.0, 1120.0, 1250.0, 1420.0, 1620.0, 2910.0, 2990.0, 3640.0], dtype=np.float64)

    thermo_r = compute_rrho_thermochemistry(syms, r_separated, freqs_min, temp_k=298.15, pressure_atm=1.0, phase_mode="pcm")
    thermo_ts = compute_rrho_thermochemistry(syms, ts_coords, freqs_ts, temp_k=298.15, pressure_atm=1.0, phase_mode="pcm")
    thermo_p = compute_rrho_thermochemistry(syms, p_adduct, freqs_min, temp_k=298.15, pressure_atm=1.0, phase_mode="pcm")

    def _stage_cli_dir(run_dir: Path, r_geom: np.ndarray) -> Path:
        geom_dir = run_dir / "mlff_geometries"
        write_xyz(geom_dir / "R.xyz", syms, r_geom, "R")
        write_xyz(geom_dir / "TS.xyz", syms, ts_coords, "TS")
        write_xyz(geom_dir / "P.xyz", syms, p_adduct, "P")
        mlff_payload = {
            "case_name": "bimol_cli_test",
            "reaction_equation": "H2CO + OH- -> TS -> HOCH2O-",
            "pathway_mode": "elementary_3pt",
            "input_mode": "2pt_elementary",
            "stationary_points": ["R", "TS", "P"],
            "charge": -1,
            "multiplicity": 1,
            "temp_k": 298.15,
            "pressure_atm": 1.0,
            "stoichiometry": {
                "valid": True,
                "n_atoms": 6,
                "charge": -1,
                "multiplicity": 1,
                "formula": "CH3O2-",
            },
            "hessians": {
                "R": {"aimnet2_energy_ha": -190.10, "thermo": thermo_r},
                "TS": {"aimnet2_energy_ha": -190.08, "thermo": thermo_ts},
                "P": {"aimnet2_energy_ha": -190.12, "thermo": thermo_p},
            },
            "irc": {"TS": {"connected_strict": True}},
        }
        dft_payload = {
            "dft_engine": "cpu",
            "stationary_points": ["R", "TS", "P"],
            "dft_results": {
                "R": {"converged": True, "e_tot_ha": -190.2000, "basis": "def2-tzvppd", "wall_seconds": 1.0, "engine": "cpu"},
                "TS": {"converged": True, "e_tot_ha": -190.1750, "basis": "def2-tzvppd", "wall_seconds": 1.0, "engine": "cpu"},
                "P": {"converged": True, "e_tot_ha": -190.2200, "basis": "def2-tzvppd", "wall_seconds": 1.0, "engine": "cpu"},
            },
            "cpu_benchmarks": {},
        }
        (run_dir / "mlff_stage.json").write_text(json.dumps(mlff_payload, indent=2) + "\n", encoding="utf-8")
        (run_dir / "dft_stage.json").write_text(json.dumps(dft_payload, indent=2) + "\n", encoding="utf-8")
        return geom_dir

    # Mode A: Zero molecularity flags -> CLI infers R=2 (covalent fragments), TS=1, P=1 automatically!
    auto_dir = tmp_path / "cli_bimol_auto"
    auto_geom = _stage_cli_dir(auto_dir, r_separated)
    rc_auto = cli_main(
        [
            "rxn-profile",
            "--input-dir", str(auto_geom),
            "--output-dir", str(auto_dir),
            "--charge", "-1",
            "--multiplicity", "1",
            "--solvation-model", "pcm",
            "--solvent", "acetonitrile",
            "--stage", "assemble",
        ]
    )
    assert rc_auto == 0
    res_auto = json.loads((auto_dir / "results.json").read_text(encoding="utf-8"))
    assert res_auto["state_molecularity"] == {"R": 2, "TS": 1, "P": 1}
    assert res_auto["standard_state"] == "1M_solution"
    assert res_auto["geometry_phase_caveat"] == GEOMETRY_PHASE_CAVEAT
    assert res_auto["barriers"]["TS"]["delta_n"] == -1
    assert (
        res_auto["barriers"]["TS"]["delta_g_1M_kcal_mol"]
        - res_auto["barriers"]["TS"]["delta_g_1atm_kcal_mol"]
    ) == pytest.approx(-expected_shift, rel=1e-12)
    with open(auto_dir / "stationary_table.csv", encoding="utf-8") as fh:
        csv_auto = {row["state"]: row for row in csv.DictReader(fh)}
    assert int(csv_auto["R"]["n_molecules"]) == 2
    assert int(csv_auto["TS"]["n_molecules"]) == 1
    assert int(csv_auto["TS"]["delta_n"]) == -1
    assert (
        float(csv_auto["TS"]["delta_g_1M_kcal_mol"]) - float(csv_auto["TS"]["delta_g_1atm_kcal_mol"])
    ) == pytest.approx(-expected_shift, abs=1e-3)

    # Mode B: Explicit --reactant-molecularity 2 and --state-molecularity overrides on a bonded geometry
    explicit_dir = tmp_path / "cli_bimol_explicit"
    explicit_geom = _stage_cli_dir(explicit_dir, p_adduct)  # single connected component, overridden via CLI flag
    rc_exp = cli_main(
        [
            "rxn-profile",
            "--input-dir", str(explicit_geom),
            "--output-dir", str(explicit_dir),
            "--charge", "-1",
            "--multiplicity", "1",
            "--solvation-model", "pcm",
            "--solvent", "acetonitrile",
            "--reactant-molecularity", "2",
            "--product-molecularity", "1",
            "--stage", "assemble",
        ]
    )
    assert rc_exp == 0
    res_exp = json.loads((explicit_dir / "results.json").read_text(encoding="utf-8"))
    assert res_exp["state_molecularity"] == {"R": 2, "TS": 1, "P": 1}
    assert res_exp["barriers"]["TS"]["delta_n"] == -1
    assert (
        res_exp["barriers"]["TS"]["delta_g_1M_kcal_mol"]
        - res_exp["barriers"]["TS"]["delta_g_1atm_kcal_mol"]
    ) == pytest.approx(-expected_shift, rel=1e-12)

    # Mode C: Explicit --state-molecularity JSON & key=value syntax
    json_dir = tmp_path / "cli_bimol_json"
    json_geom = _stage_cli_dir(json_dir, p_adduct)
    rc_json = cli_main(
        [
            "rxn-profile",
            "--input-dir", str(json_geom),
            "--output-dir", str(json_dir),
            "--charge", "-1",
            "--multiplicity", "1",
            "--solvation-model", "pcm",
            "--solvent", "acetonitrile",
            "--state-molecularity", '{"R": 2, "TS": 1, "P": 2}',
            "--stage", "assemble",
        ]
    )
    assert rc_json == 0
    res_json = json.loads((json_dir / "results.json").read_text(encoding="utf-8"))
    assert res_json["state_molecularity"] == {"R": 2, "TS": 1, "P": 2}
    assert res_json["barriers"]["TS"]["delta_n"] == -1
    assert (
        res_json["barriers"]["TS"]["delta_g_1M_kcal_mol"]
        - res_json["barriers"]["TS"]["delta_g_1atm_kcal_mol"]
    ) == pytest.approx(-expected_shift, rel=1e-12)
