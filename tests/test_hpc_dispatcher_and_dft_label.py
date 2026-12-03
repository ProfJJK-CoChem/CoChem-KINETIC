"""Zero-mock tests for KineticHPCDispatcher and Method Matrix v4 DFT method labeling / Guard G7."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from cochem_kinetic.chem312_specs import write_xyz
from cochem_kinetic.cli import build_parser, main as cli_main
from cochem_kinetic.engine.hpc_dispatcher import (
    DEFAULT_ENTRYPOINT_MODULE,
    KineticHPCDispatcher as PackageHPCDispatcher,
)
from cochem_kinetic.rxn_profile import (
    DEFAULT_DFT_DISP,
    DEFAULT_DFT_XC,
    R_KCAL_MOL_K,
    VV10_FUNCTIONALS,
    assemble_and_export_profile,
    compute_rrho_thermochemistry,
    format_dft_method_label,
    resolve_dft_dispersion,
    run_pyscf_single_point,
)
from kinetic_core.engine.hpc_dispatcher import (
    KineticHPCDispatcher as CoreHPCDispatcher,
)

H2_SYMBOLS = ["H", "H"]
H2_COORDS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.741]], dtype=np.float64)


def test_format_dft_method_label_distinguishes_wb97x_d3_zero() -> None:
    """Explicit non-Matrix bare 2008 wB97X + d3zero is still labeled honestly as D3(0)."""
    label = format_dft_method_label("wb97x", "d3zero")
    assert label == "DF-wB97X-D3(0)"
    assert label != "DF-wB97X-D3"
    assert format_dft_method_label("wb97x", "d3bj") == "DF-wB97X-D3BJ"
    assert format_dft_method_label("wb97x", "none") == "DF-wB97X"


def test_format_dft_method_label_method_matrix_v4() -> None:
    """Method Matrix v4 functionals: wB97M-V, wB97X-V, r2SCAN-D4, B3LYP-D3BJ."""
    for xc in ("wb97m_v", "wb97m-v", "WB97M_V"):
        for disp in (None, "", "none", "NONE"):
            assert format_dft_method_label(xc, disp) == "DF-wB97M-V"
    for xc in ("wb97x_v", "wb97x-v"):
        assert format_dft_method_label(xc, "none") == "DF-wB97X-V"
    assert format_dft_method_label("r2scan", "d4") == "DF-r2SCAN-D4"
    assert format_dft_method_label("b3lypg", "d3bj") == "DF-B3LYP-D3BJ"
    assert format_dft_method_label("b3lyp", "D3BJ") == "DF-B3LYP-D3BJ"
    # Missing xc falls back to the Method Matrix v4 default, never bare wB97X-D3(0)
    assert format_dft_method_label(None, None) == "DF-wB97M-V"


def test_method_matrix_v4_defaults_enable_vv10_without_grimme() -> None:
    assert DEFAULT_DFT_XC == "wb97m_v"
    assert DEFAULT_DFT_DISP == "none"
    assert VV10_FUNCTIONALS == {"wb97m_v", "wb97m-v", "wb97x_v", "wb97x-v"}
    assert resolve_dft_dispersion(DEFAULT_DFT_XC, DEFAULT_DFT_DISP) == {
        "xc": "wb97m_v",
        "disp": "none",
        "nlc": "vv10",
    }
    assert resolve_dft_dispersion("wb97x-v", None)["nlc"] == "vv10"
    assert resolve_dft_dispersion("r2scan", "D4") == {"xc": "r2scan", "disp": "d4", "nlc": ""}
    assert resolve_dft_dispersion("b3lypg", "d3bj") == {"xc": "b3lypg", "disp": "d3bj", "nlc": ""}
    assert resolve_dft_dispersion("wb97x", "d3zero") == {"xc": "wb97x", "disp": "d3zero", "nlc": ""}

    args = build_parser().parse_args(["rxn-profile", "--input-dir", "in_dir", "--output-dir", "out_dir"])
    assert args.xc == "wb97m_v"
    assert args.disp == "none"
    assert format_dft_method_label(args.xc, args.disp) == "DF-wB97M-V"


@pytest.mark.parametrize("xc", ["wb97m_v", "wb97m-v", "wb97x_v", "wb97x-v", "WB97M_V"])
@pytest.mark.parametrize("disp", ["d3zero", "d3bj", "d4", "D3BJ"])
def test_guard_g7_rejects_vv10_plus_grimme_dispersion(xc: str, disp: str) -> None:
    """Guard G7: VV10 functionals + any Grimme D3/D4 double-counts dispersion -> ValueError."""
    with pytest.raises(ValueError, match="Guard G7"):
        resolve_dft_dispersion(xc, disp)
    with pytest.raises(ValueError, match="Guard G7"):
        format_dft_method_label(xc, disp)
    # Real single-point entrypoint fails closed before importing PySCF or running SCF
    with pytest.raises(ValueError, match="Guard G7"):
        run_pyscf_single_point(
            symbols=H2_SYMBOLS,
            coords=H2_COORDS,
            basis="def2-svp",
            xc=xc,
            disp=disp,
            solvation_model="gas",
            solvent_name="gas",
        )


def test_cli_guard_g7_fails_closed_before_any_stage_work(tmp_path: Path) -> None:
    out_dir = tmp_path / "g7_out"
    with pytest.raises(ValueError, match="Guard G7"):
        cli_main(
            [
                "rxn-profile",
                "--input-dir",
                str(tmp_path / "missing_in"),
                "--output-dir",
                str(out_dir),
                "--xc",
                "wb97m_v",
                "--disp",
                "d3bj",
                "--stage",
                "validate",
            ]
        )
    assert not out_dir.exists()


def test_pyscf_default_single_point_is_df_wb97m_v_with_native_vv10() -> None:
    """Real PySCF run of the Method Matrix v4 default: DF-wB97M-V, nlc=vv10, zero Grimme dispersion."""
    pytest.importorskip("pyscf")
    res = run_pyscf_single_point(
        symbols=H2_SYMBOLS,
        coords=H2_COORDS,
        basis="def2-svp",
        solvation_model="gas",
        solvent_name="gas",
        grid_level=2,
    )
    assert res["converged"] is True
    assert res["xc"] == "wb97m_v"
    assert res["disp"] == "none"
    assert res["nlc"] == "vv10"
    assert res["method_label"] == "DF-wB97M-V"
    assert res["e_dispersion_ha"] == 0.0
    assert -1.25 < res["e_tot_ha"] < -1.05


def test_hpc_dispatcher_rejects_nonexistent_worker_module() -> None:
    with pytest.raises(RuntimeError, match="not importable"):
        PackageHPCDispatcher(entrypoint_module="cochem_kinetic.worker")
    with pytest.raises(RuntimeError, match="not importable"):
        CoreHPCDispatcher(entrypoint_module="kinetic_core.worker")


def test_hpc_dispatcher_builds_real_cli_command() -> None:
    disp = PackageHPCDispatcher(execution_mode="slurm")
    cmd = disp.build_command({"cli_args": ["list-specs"]})
    assert cmd[0] == "sbatch"
    assert DEFAULT_ENTRYPOINT_MODULE in cmd[-1]
    assert "cochem_kinetic.worker" not in cmd[-1]
    assert "list-specs" in cmd[-1]


def test_hpc_dispatcher_fails_closed_when_slurm_unavailable() -> None:
    if shutil.which("sbatch") is not None:
        pytest.skip("SLURM sbatch is installed on this host")

    pkg_disp = PackageHPCDispatcher(execution_mode="slurm")
    with pytest.raises(RuntimeError, match="sbatch executable not found"):
        asyncio.run(
            pkg_disp.dispatch_reaction_network([{"cli_args": ["list-specs"]}])
        )

    core_disp = CoreHPCDispatcher(execution_mode="slurm")
    with pytest.raises(RuntimeError, match="sbatch executable not found"):
        asyncio.run(
            core_disp.dispatch_reaction_network([{"cli_args": ["list-specs"]}])
        )


def test_hpc_dispatcher_local_mode_runs_real_cli_entrypoint() -> None:
    disp = PackageHPCDispatcher(
        execution_mode="local",
        python_executable=sys.executable,
    )

    async def _run() -> list[str]:
        payloads, workers = await disp.dispatch_reaction_network(
            [{"cli_args": ["list-specs"]}]
        )
        assert len(payloads) == 1
        return list(await asyncio.gather(*workers))

    outputs = asyncio.run(_run())
    assert len(outputs) == 1
    assert len(outputs[0]) > 0


def test_hpc_dispatcher_requires_cli_args_for_payloads() -> None:
    disp = PackageHPCDispatcher(execution_mode="local")
    with pytest.raises(ValueError, match="cli_args"):
        disp.build_command({"task": "transition_state_rate_calculation"})


def test_aimd_hoover_source_has_no_main_stub() -> None:
    import ast

    aimd_path = (
        Path(__file__).resolve().parents[1] / "kinetic_core" / "aimd_hoover.py"
    )
    tree = ast.parse(aimd_path.read_text(encoding="utf-8"))
    defined_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert all(not name.startswith("dummy") for name in defined_names)


def test_cli_pressure_atm_argument_validation() -> None:
    """M4 regression: CLI rxn-profile exposes --pressure-atm (default 1.0, must be > 0)."""
    parser = build_parser()
    args_default = parser.parse_args(
        ["rxn-profile", "--input-dir", "in_dir", "--output-dir", "out_dir"]
    )
    assert args_default.pressure_atm == pytest.approx(1.0)

    args_high_p = parser.parse_args(
        [
            "rxn-profile",
            "--input-dir",
            "in_dir",
            "--output-dir",
            "out_dir",
            "--pressure-atm",
            "10.0",
        ]
    )
    assert args_high_p.pressure_atm == pytest.approx(10.0)

    for bad_val in ("0", "0.0", "-1.5", "nan", "inf"):
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "rxn-profile",
                    "--input-dir",
                    "in_dir",
                    "--output-dir",
                    "out_dir",
                    "--pressure-atm",
                    bad_val,
                ]
            )


def test_dispatch_tp_grid_passes_distinct_pressure_atm_to_real_cli(tmp_path: Path) -> None:
    """M4 regression: dispatch_tp_grid in both dispatchers passes distinct --pressure-atm flags."""
    in_dir = tmp_path / "rxn_in"
    in_dir.mkdir()
    out_dir = tmp_path / "rxn_out"
    coords_r = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], dtype=np.float64)
    coords_p = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.78]], dtype=np.float64)
    write_xyz(in_dir / "R.xyz", ["H", "H"], coords_r, "H2 reactant")
    write_xyz(in_dir / "P.xyz", ["H", "H"], coords_p, "H2 product")

    base_args = [
        "rxn-profile",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--charge",
        "0",
        "--multiplicity",
        "1",
        "--stage",
        "validate",
    ]
    t_grid = [298.15, 400.0]
    p_grid = [1.0, 10.0]

    # 1. Package dispatcher (cochem_kinetic.engine.hpc_dispatcher)
    pkg_disp = PackageHPCDispatcher(
        execution_mode="local",
        python_executable=sys.executable,
    )

    async def _run_pkg() -> tuple[list[dict], list[str]]:
        payloads, workers = await pkg_disp.dispatch_tp_grid(
            t_grid, p_grid, base_cli_args=base_args
        )
        outputs = list(await asyncio.gather(*workers))
        return payloads, outputs

    pkg_payloads, pkg_outputs = asyncio.run(_run_pkg())
    assert len(pkg_payloads) == 4
    pkg_tp_pairs: set[tuple[float, float]] = set()
    for payload, stdout_text in zip(pkg_payloads, pkg_outputs):
        cli_args = payload["cli_args"]
        assert "--temp-k" in cli_args
        assert "--pressure-atm" in cli_args
        p_idx = cli_args.index("--pressure-atm")
        t_idx = cli_args.index("--temp-k")
        assert float(cli_args[p_idx + 1]) == pytest.approx(payload["P"])
        assert float(cli_args[t_idx + 1]) == pytest.approx(payload["T"])
        parsed_out = json.loads(stdout_text)
        assert parsed_out["pressure_atm"] == pytest.approx(payload["P"])
        assert parsed_out["temp_k"] == pytest.approx(payload["T"])
        pkg_tp_pairs.add((parsed_out["temp_k"], parsed_out["pressure_atm"]))
    assert pkg_tp_pairs == {(298.15, 1.0), (298.15, 10.0), (400.0, 1.0), (400.0, 10.0)}

    # 2. Core dispatcher (kinetic_core.engine.hpc_dispatcher)
    core_disp = CoreHPCDispatcher(
        execution_mode="local",
        python_executable=sys.executable,
    )

    async def _run_core() -> list[dict]:
        payloads, workers = await core_disp.dispatch_tp_grid(
            t_grid, p_grid, base_cli_args=base_args
        )
        await core_disp.swarm_queue.join()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        return payloads

    core_payloads = asyncio.run(_run_core())
    assert len(core_payloads) == 4
    core_tp_pairs: set[tuple[float, float]] = set()
    for payload in core_payloads:
        cli_args = payload["cli_args"]
        assert "--temp-k" in cli_args
        assert "--pressure-atm" in cli_args
        p_val = float(cli_args[cli_args.index("--pressure-atm") + 1])
        t_val = float(cli_args[cli_args.index("--temp-k") + 1])
        assert p_val == pytest.approx(payload["pressure"])
        assert t_val == pytest.approx(payload["temperature"])
        core_tp_pairs.add((t_val, p_val))
    assert core_tp_pairs == {(298.15, 1.0), (298.15, 10.0), (400.0, 1.0), (400.0, 10.0)}

    # Non-positive pressure must fail closed in both dispatchers
    with pytest.raises(ValueError, match="Pressure must be finite and > 0"):
        asyncio.run(pkg_disp.dispatch_tp_grid([298.15], [0.0], base_cli_args=base_args))
    with pytest.raises(ValueError, match="Pressure must be finite and > 0"):
        asyncio.run(core_disp.dispatch_tp_grid([298.15], [-2.0], base_cli_args=base_args))


def test_rrho_thermochemistry_pressure_shift_matches_ideal_gas_rt_ln_p(tmp_path: Path) -> None:
    """M4 regression: RRHO/qRRHO Gibbs free energy shifts by exact +R*T*ln(10) from 1.0 atm to 10.0 atm."""
    symbols = ["O", "H", "H"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.757, 0.586, 0.0],
            [-0.757, 0.586, 0.0],
        ],
        dtype=np.float64,
    )
    freqs_cm1 = np.array([1595.0, 3657.0, 3756.0], dtype=np.float64)

    for temp_k in (298.15, 500.0):
        thermo_1 = compute_rrho_thermochemistry(
            symbols=symbols,
            coords=coords,
            freqs_cm1=freqs_cm1,
            temp_k=temp_k,
            pressure_atm=1.0,
        )
        thermo_10 = compute_rrho_thermochemistry(
            symbols=symbols,
            coords=coords,
            freqs_cm1=freqs_cm1,
            temp_k=temp_k,
            pressure_atm=10.0,
        )
        expected_dg_kcal = R_KCAL_MOL_K * temp_k * math.log(10.0)
        expected_ds_cal = -R_KCAL_MOL_K * 1000.0 * math.log(10.0)

        assert thermo_1["pressure_atm"] == pytest.approx(1.0)
        assert thermo_10["pressure_atm"] == pytest.approx(10.0)
        assert thermo_10["h_corr_kcal"] == pytest.approx(thermo_1["h_corr_kcal"], abs=1e-12)
        assert (thermo_10["s_rrho_cal_mol_k"] - thermo_1["s_rrho_cal_mol_k"]) == pytest.approx(
            expected_ds_cal, rel=1e-12
        )
        assert (thermo_10["s_qrrho_cal_mol_k"] - thermo_1["s_qrrho_cal_mol_k"]) == pytest.approx(
            expected_ds_cal, rel=1e-12
        )
        assert (thermo_10["g_corr_rrho_kcal"] - thermo_1["g_corr_rrho_kcal"]) == pytest.approx(
            expected_dg_kcal, rel=1e-12
        )
        assert (thermo_10["g_corr_qrrho_kcal"] - thermo_1["g_corr_qrrho_kcal"]) == pytest.approx(
            expected_dg_kcal, rel=1e-12
        )

    with pytest.raises(ValueError, match="pressure_atm"):
        compute_rrho_thermochemistry(symbols, coords, freqs_cm1, temp_k=298.15, pressure_atm=0.0)
    with pytest.raises(ValueError, match="pressure_atm"):
        compute_rrho_thermochemistry(symbols, coords, freqs_cm1, temp_k=298.15, pressure_atm=-5.0)

    # Verify pressure_atm is persisted in exported results.json and stationary_table.md
    thermo_10 = compute_rrho_thermochemistry(
        symbols=symbols, coords=coords, freqs_cm1=freqs_cm1, temp_k=298.15, pressure_atm=10.0
    )
    states_data = {
        "R": {
            "symbols": symbols,
            "coords": coords,
            "hessian": {"thermo": thermo_10, "aimnet2_energy_ha": -76.4},
            "dft": {"converged": True, "e_tot_ha": -76.42, "wall_seconds": 0.1, "engine": "cpu"},
        },
        "P": {
            "symbols": symbols,
            "coords": coords,
            "hessian": {"thermo": thermo_10, "aimnet2_energy_ha": -76.4},
            "dft": {"converged": True, "e_tot_ha": -76.42, "wall_seconds": 0.1, "engine": "cpu"},
        },
    }
    exported = assemble_and_export_profile(
        output_dir=tmp_path / "profile_10atm",
        case_name="h2o_10atm",
        reaction_equation="R -> P",
        states_data=states_data,
        stoich_report={"formula": "H2O", "n_atoms": 3, "charge": 0, "multiplicity": 1},
        irc_reports={},
        metadata={"temp_k": 298.15, "pressure_atm": 10.0, "stationary_points": ["R", "P"]},
    )
    results_json = json.loads(Path(exported["results_path"]).read_text(encoding="utf-8"))
    assert results_json["pressure_atm"] == pytest.approx(10.0)
    assert results_json["metadata"]["pressure_atm"] == pytest.approx(10.0)
    assert results_json["states"]["R"]["hessian"]["thermo"]["pressure_atm"] == pytest.approx(10.0)
    md_text = Path(exported["md_path"]).read_text(encoding="utf-8")
    assert "10.0 atm" in md_text
    # Metadata without xc/disp falls back to the Method Matrix v4 default label
    assert "`DF-wB97M-V/def2-tzvpp`" in md_text
    assert "D3(0)" not in md_text
