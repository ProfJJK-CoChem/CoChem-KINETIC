"""
CoChem-KINETIC Command-Line Interface (`cochem-kinetic`)
--------------------------------------------------------
Registered via [project.scripts] in pyproject.toml.

Subcommands:
  - rxn-profile     : Run or stage a 5-stationary-point charge-aware reaction profile
                      (AIMNet2 CI-NEB + P-RFO/Sella TS + Hessian + IRC + PySCF Method Matrix v4
                      DF-wB97M-V/def2-TZVPP [native VV10, no Grimme D3/D4] + PCM).
  - validate-stoich : Strictly validate atom, element, charge, spin, and clash balance across XYZs.
  - list-specs      : List built-in CHEM 312 Spring 2027 balanced reaction specifications.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from cochem_kinetic.chem312_specs import (
    ELEMENTARY_STATIONARY_STATES,
    STATIONARY_STATES,
    check_nuclear_clash,
    get_builtin_spec,
    list_builtin_specs,
    read_xyz,
    resolve_solvent_eps,
    validate_stationary_stoichiometry,
    write_multi_xyz,
    write_xyz,
)
from cochem_kinetic.rxn_profile import (
    ALL_CANDIDATE_STATES,
    DEFAULT_DFT_DISP,
    DEFAULT_DFT_GRID_LEVEL,
    DEFAULT_DFT_NLC_GRID_LEVEL,
    DEFAULT_DFT_XC,
    analyze_stationary_point_aimnet2,
    assemble_and_export_profile,
    build_aimnet2_calculator,
    detect_input_mode,
    discover_midpoint_intermediate_aimnet2,
    evaluate_tiered_g3_saddle,
    infer_state_molecularity,
    load_reaction_inputs,
    merge_dft_shards,
    optimize_ts_aimnet2,
    relax_minimum_aimnet2,
    resolve_dft_basis,
    resolve_dft_dispersion,
    resolve_standard_state,
    resolve_state_xyz_path,
    run_cineb_aimnet2,
    run_pyscf_single_point,
    sha256_file,
    validate_aimnet2_spin_model,
    verify_active_bond_displacement,
    verify_ts_irc_aimnet2,
)

logger = logging.getLogger("cochem_kinetic.cli")


def _positive_float(value: str) -> float:
    """Argparse type enforcing a finite strictly positive floating-point value (> 0)."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive float, got {value!r}.") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(f"Value must be finite and > 0, got {value!r}.")
    return parsed


def _positive_int(value: str) -> int:
    """Argparse type enforcing a strictly positive integer (>= 1)."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got {value!r}.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {value!r}.")
    return parsed


def _parse_state_molecularity_arg(raw: str | None) -> dict[str, int]:
    """
    Parses `--state-molecularity` accepting either a JSON object
    (e.g. `'{"R": 2, "TS": 1, "P": 1}'`) or comma-separated `STATE=N` pairs
    (e.g. `'R=2,TS=1,P=1'`). Fails closed on invalid syntax or molecularity < 1.
    """
    if raw is None or not str(raw).strip():
        return {}
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid --state-molecularity JSON: {text!r} ({exc}).") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"--state-molecularity JSON must be an object, got {type(obj).__name__}.")
        parsed: dict[str, int] = {}
        for k, v in obj.items():
            iv = int(v)
            if iv < 1:
                raise ValueError(f"--state-molecularity value for '{k}' must be >= 1, got {v!r}.")
            parsed[str(k).strip()] = iv
        return parsed

    parsed_pairs: dict[str, int] = {}
    for token in text.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid --state-molecularity token {item!r}. Expected 'STATE=N' or JSON object."
            )
        k_str, v_str = item.split("=", 1)
        iv = int(v_str.strip())
        if iv < 1:
            raise ValueError(f"--state-molecularity value for '{k_str.strip()}' must be >= 1, got {iv!r}.")
        parsed_pairs[k_str.strip()] = iv
    return parsed_pairs


def _validated_pressure_atm(args: argparse.Namespace, fallback: float = 1.0) -> float:
    pressure_atm = float(getattr(args, "pressure_atm", fallback))
    if not math.isfinite(pressure_atm) or pressure_atm <= 0.0:
        raise ValueError(f"--pressure-atm must be a finite value > 0, got {pressure_atm!r}.")
    return pressure_atm


def _load_input_geometries(
    input_dir: Path,
    required_states: tuple[str, ...],
    candidate_states: tuple[str, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    return load_reaction_inputs(
        input_dir,
        required_states=required_states,
        candidate_states=candidate_states if candidate_states is not None else STATIONARY_STATES,
    )


def _build_ts_diagnostics(
    ts_states: tuple[str, ...],
    opt_logs: dict[str, Any],
    hessians: dict[str, Any],
    geometries: dict[str, tuple[list[str], np.ndarray]] | None = None,
    irc_reports: dict[str, Any] | None = None,
    active_bond_reports: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Builds honest TS convergence diagnostics using Locked Owner Decision 1a
    tiered G3 saddle gating (`evaluate_tiered_g3_saddle`) without fabricating
    N_imag == 1 or masking clashes.
    """
    diag: dict[str, Any] = {}
    for ts_name in ts_states:
        opt_info = opt_logs.get(ts_name, {})
        thermo = hessians.get(ts_name, {}).get("thermo", {})
        n_imag = int(thermo.get("n_imag", -1)) if thermo else -1
        imag_freqs = thermo.get("imag_freqs_cm1", []) if isinstance(thermo, dict) else []
        imag_freq_cm1: float | None = float(imag_freqs[0]) if imag_freqs else None
        fmax_val = float(opt_info.get("fmax_ev_ang", hessians.get(ts_name, {}).get("fmax_ev_ang", float("nan"))))
        grad_ok = bool(opt_info.get("converged", False))
        clash_report: dict[str, Any] | None = None
        geom_ok = True
        if geometries is not None and ts_name in geometries:
            syms, coords = geometries[ts_name]
            clash_report = check_nuclear_clash(syms, coords)
            geom_ok = not clash_report["has_clash"]

        irc_info = (irc_reports or {}).get(ts_name) if irc_reports is not None else None
        irc_connected_strict: bool | None = (
            bool(irc_info["connected_strict"])
            if isinstance(irc_info, dict) and isinstance(irc_info.get("connected_strict"), bool)
            else None
        )
        ab_info = (active_bond_reports or {}).get(ts_name) if active_bond_reports is not None else None
        active_bond_verified: bool | None = (
            bool(ab_info["verified"])
            if isinstance(ab_info, dict) and isinstance(ab_info.get("verified"), bool)
            else None
        )

        g3_eval = evaluate_tiered_g3_saddle(
            n_imag=n_imag if n_imag >= 0 else None,
            imag_freq_cm1=imag_freq_cm1,
            gradient_converged=grad_ok,
            geometry_valid=geom_ok,
            irc_connected_strict=irc_connected_strict,
            active_bond_displacement_verified=active_bond_verified,
        )
        ts_saddle_valid = bool(g3_eval["ts_saddle_valid"])
        status = str(g3_eval["status"])

        entry: dict[str, Any] = {
            "status": status,
            "method": opt_info.get("method", "unknown"),
            "gradient_converged": grad_ok,
            "geometry_valid": geom_ok,
            "fmax_ev_ang": fmax_val,
            "n_imag": n_imag,
            "imag_freqs_cm1": imag_freqs,
            "imag_freq_cm1": imag_freq_cm1,
            "is_first_order_saddle": ts_saddle_valid,
            "ts_saddle_valid": ts_saddle_valid,
            "g3_tier": g3_eval["g3_tier"],
            "g3_gate_reason": g3_eval["g3_gate_reason"],
            "irc_connected_strict": irc_connected_strict,
            "active_bond_displacement_verified": active_bond_verified,
        }
        if ab_info is not None:
            entry["active_bond_displacement"] = ab_info
        if clash_report is not None:
            entry["nuclear_clash"] = clash_report
        if not ts_saddle_valid:
            reasons: list[str] = []
            if not geom_ok and clash_report is not None:
                reasons.append(f"Unphysical nuclear clash detected: {clash_report['summary']}")
            if not grad_ok:
                reasons.append(f"TS optimizer did not meet gradient fmax tolerance (fmax={fmax_val:.5f} eV/A)")
            if n_imag != 1:
                reasons.append(f"Eckart-projected Hessian found N_imag={n_imag} (expected 1; imag={imag_freqs})")
            if g3_eval["g3_gate_reason"] not in "; ".join(reasons):
                reasons.append(str(g3_eval["g3_gate_reason"]))
            entry["diagnostic_message"] = "; ".join(reasons)
        diag[ts_name] = entry
    return diag


def _run_mlff_stage(
    args: argparse.Namespace,
    out_dir: Path,
    charge: int,
    mult: int,
    case_name: str,
    eq: str | None,
) -> dict[str, Any]:
    pressure_atm = _validated_pressure_atm(args)
    input_dir = Path(args.input_dir)
    loaded = load_reaction_inputs(
        input_dir,
        required_states=("R", "P"),
        candidate_states=ALL_CANDIDATE_STATES,
    )
    # Support explicit student-supplied TS1/TS2/TS guess XYZ path flags in addition to input_dir auto-discovery
    for ts_key, attr_name in (("TS1", "ts1_xyz"), ("TS2", "ts2_xyz"), ("TS", "ts_xyz")):
        raw_override = getattr(args, attr_name, None)
        if raw_override:
            ov_path = Path(raw_override)
            if not ov_path.is_file():
                raise FileNotFoundError(f"Explicit --{attr_name.replace('_', '-')} file not found: {ov_path}")
            syms_ov, coords_ov, comment_ov = read_xyz(ov_path)
            loaded[ts_key] = {
                "symbols": syms_ov,
                "coords": coords_ov,
                "comment": comment_ov,
                "source": str(ov_path),
                "source_filename": ov_path.name,
            }

    validate_stationary_stoichiometry(
        loaded,
        expected_charge=charge,
        expected_multiplicity=mult,
        expected_formula=args.expected_formula,
        require_same_atom_order=True,
    )

    calc = build_aimnet2_calculator(
        charge=charge,
        multiplicity=mult,
        model=args.aimnet_model,
        open_shell_qualified=bool(getattr(args, "open_shell_aimnet", False)),
    )
    eff_solvent, eff_eps = resolve_solvent_eps(args.solvent, args.eps)
    raw_phase = "gas" if (args.solvation_model.lower() == "gas" or eff_solvent in {"gas", "vacuum"}) else args.solvation_model.lower()
    phase_mode, standard_state = resolve_standard_state(getattr(args, "standard_state", "auto"), raw_phase)
    symbols = loaded["R"]["symbols"]
    work_xyz_dir = out_dir / "mlff_geometries"
    work_xyz_dir.mkdir(parents=True, exist_ok=True)

    detected_mode = detect_input_mode(loaded)
    requested_pathway = getattr(args, "pathway_mode", "auto")
    min_fmax = float(getattr(args, "min_fmax", 0.005) or 0.005)
    p_fmax = float(getattr(args, "p_fmax", 0.005) or 0.005)

    relaxed: dict[str, np.ndarray] = {}
    opt_logs: dict[str, Any] = {}

    # 1. Relax endpoints R and P (and explicit Int_tet if present and not forced to 3pt)
    endpoint_minima = ["R", "P"]
    if "Int_tet" in loaded and requested_pathway != "3pt":
        endpoint_minima.insert(1, "Int_tet")

    for st in endpoint_minima:
        target_fmax = p_fmax if st == "P" else min_fmax
        if args.skip_min_opt:
            relaxed[st] = np.asarray(loaded[st]["coords"], dtype=np.float64)
            opt_logs[st] = {
                "skipped": True,
                "converged": True,
                "target_fmax_ev_ang": target_fmax,
                "source_filename": loaded[st].get("source_filename"),
            }
        else:
            pos, e_ev, fmax = relax_minimum_aimnet2(
                symbols,
                loaded[st]["coords"],
                charge=charge,
                multiplicity=mult,
                calc=calc,
                fmax=target_fmax,
                max_steps=500,
            )
            relaxed[st] = pos
            opt_logs[st] = {
                "energy_ev": e_ev,
                "fmax_ev_ang": fmax,
                "target_fmax_ev_ang": target_fmax,
                "converged": bool(fmax <= target_fmax),
                "source_filename": loaded[st].get("source_filename"),
            }

    # 2. Pathway determination: explicit 5pt, 2pt midpoint intermediate discovery, or elementary 3pt
    intermediate_discovery: dict[str, Any] | None = None
    if requested_pathway == "3pt":
        pathway_mode = "elementary_3pt"
        input_mode = "2pt_elementary_forced" if detected_mode == "2pt_auto" else "3pt_forced"
        active_states: tuple[str, ...] = ELEMENTARY_STATIONARY_STATES
        ts_pairs: tuple[tuple[str, str, str], ...] = (("TS", "R", "P"),)
    elif "Int_tet" in relaxed:
        pathway_mode = "stepwise_5pt"
        input_mode = "5pt_explicit"
        active_states = STATIONARY_STATES
        ts_pairs = (("TS1", "R", "Int_tet"), ("TS2", "Int_tet", "P"))
    else:
        # 2-endpoint folder without Int_tet.xyz: test midpoint relaxation for a true local minimum
        disc = discover_midpoint_intermediate_aimnet2(
            symbols=symbols,
            r_coords=relaxed["R"],
            p_coords=relaxed["P"],
            charge=charge,
            multiplicity=mult,
            temp_k=args.temp_k,
            pressure_atm=pressure_atm,
            calc=calc,
            rmsd_threshold_ang=0.25,
            fmax_threshold_ev_ang=0.02,
            opt_fmax=min_fmax,
            standard_state=standard_state,
            phase_mode=phase_mode,
        )
        intermediate_discovery = {
            k: v for k, v in disc.items() if k not in {"coords", "hessian"}
        }
        if disc["discovered"] and disc["coords"] is not None:
            pathway_mode = "stepwise_5pt"
            input_mode = "2pt_auto_discovered_intermediate"
            active_states = STATIONARY_STATES
            ts_pairs = (("TS1", "R", "Int_tet"), ("TS2", "Int_tet", "P"))
            relaxed["Int_tet"] = np.asarray(disc["coords"], dtype=np.float64)
            opt_logs["Int_tet"] = {
                "energy_ev": disc["energy_ev"],
                "fmax_ev_ang": disc["fmax_ev_ang"],
                "target_fmax_ev_ang": min_fmax,
                "converged": True,
                "auto_discovered": True,
                "source_candidate": disc["source_candidate"],
                "rmsd_from_r_ang": disc["rmsd_from_r_ang"],
                "rmsd_from_p_ang": disc["rmsd_from_p_ang"],
            }
            logger.info(
                "2-endpoint auto-discovery found distinct intermediate minimum Int_tet "
                "(source=%s, RMSD_R=%.3f A, RMSD_P=%.3f A, N_imag=0) -> running 5-point pathway.",
                disc["source_candidate"],
                disc["rmsd_from_r_ang"],
                disc["rmsd_from_p_ang"],
            )
        elif requested_pathway == "5pt":
            raise RuntimeError(
                "pathway_mode='5pt' requested, but Int_tet.xyz is absent and midpoint relaxation "
                "did not discover a distinct local minimum (RMSD > 0.25 A, fmax < 0.02 eV/A, N_imag == 0)."
            )
        else:
            pathway_mode = "elementary_3pt"
            input_mode = "2pt_elementary"
            active_states = ELEMENTARY_STATIONARY_STATES
            ts_pairs = (("TS", "R", "P"),)
            logger.info(
                "2-endpoint auto-discovery found no distinct intermediate minimum -> running elementary 3-point pathway (R -> TS -> P)."
            )

    eff_eq = eq if eq else ("R -> TS -> P" if pathway_mode == "elementary_3pt" else "R -> TS1 -> Int_tet -> TS2 -> P")

    # 3. Obtain TS guess(es) via optional student-supplied TS1/TS2/TS XYZ or 11-image CI-NEB, then polish
    neb_logs: dict[str, Any] = {}
    neb_frames_combined: list[np.ndarray] = []
    neb_comments_combined: list[str] = []
    for ts_name, left_st, right_st in ts_pairs:
        if (ts_name not in loaded) or args.force_neb:
            neb_res = run_cineb_aimnet2(
                symbols,
                relaxed[left_st],
                relaxed[right_st],
                charge=charge,
                multiplicity=mult,
                n_images=args.neb_images,
                calc=calc,
            )
            ts_guess = neb_res["peak_coords"]
            guess_source = "cineb_peak"
            neb_logs[ts_name] = {
                "guess_source": guess_source,
                "n_images": neb_res["n_images"],
                "peak_index": neb_res["peak_index"],
                "peak_energy_ev": neb_res["peak_energy_ev"],
                "energies_ev": neb_res["energies_ev"],
                "wall_seconds": neb_res["wall_seconds"],
            }
            seg_comments = [
                f"{case_name} | NEB {left_st}->{right_st} ({ts_name}) image {idx}/{neb_res['n_images'] - 1} | E_eV={e_val:.8f}"
                for idx, e_val in enumerate(neb_res["energies_ev"])
            ]
            if len(ts_pairs) > 1:
                write_multi_xyz(
                    out_dir / f"neb_{ts_name.lower()}_path.xyz",
                    symbols,
                    neb_res["all_coords"],
                    seg_comments,
                )
            neb_frames_combined.extend(neb_res["all_coords"])
            neb_comments_combined.extend(seg_comments)
        else:
            ts_guess = np.asarray(loaded[ts_name]["coords"], dtype=np.float64)
            guess_source = "user_supplied_xyz"
            neb_logs[ts_name] = {
                "guess_source": guess_source,
                "source_filename": loaded[ts_name].get("source_filename"),
                "neb_skipped": True,
            }
            logger.info(
                "Using student-supplied initial saddle guess '%s' (%s) for %s polish.",
                loaded[ts_name].get("source_filename"),
                loaded[ts_name].get("source"),
                ts_name,
            )

        ts_opt = optimize_ts_aimnet2(
            symbols,
            ts_guess,
            charge=charge,
            multiplicity=mult,
            calc=calc,
            method=args.ts_method,
            fmax=0.002,
            max_steps=args.ts_max_steps,
        )
        relaxed[ts_name] = ts_opt["coords"]
        opt_logs[ts_name] = {
            **{k: v for k, v in ts_opt.items() if k != "coords"},
            "guess_source": guess_source,
        }
        if guess_source == "user_supplied_xyz":
            opt_logs[ts_name]["source_filename"] = loaded[ts_name].get("source_filename")

    if neb_frames_combined:
        write_multi_xyz(out_dir / "neb_path.xyz", symbols, neb_frames_combined, neb_comments_combined)

    # 4. Validate final stoichiometry across all active stationary states
    final_states_check = {st: {"symbols": symbols, "coords": relaxed[st]} for st in active_states}
    stoich_final = validate_stationary_stoichiometry(
        final_states_check,
        expected_charge=charge,
        expected_multiplicity=mult,
        expected_formula=args.expected_formula,
        require_same_atom_order=True,
    )

    # 5. Hessians + RRHO/qRRHO thermo for all active states (with automatic soft-imag escape on minima)
    ts_names = tuple(ts_name for ts_name, _, _ in ts_pairs)
    hessians: dict[str, Any] = {}
    for st in active_states:
        hessians[st] = analyze_stationary_point_aimnet2(
            symbols,
            relaxed[st],
            charge=charge,
            multiplicity=mult,
            temp_k=args.temp_k,
            pressure_atm=pressure_atm,
            calc=calc,
            standard_state=standard_state,
            phase_mode=phase_mode,
        )
        # If a minimum (especially product P) retains a soft residual imaginary mode (e.g. -22 cm^-1),
        # displace along the imaginary eigenvector and re-relax tightly to eliminate it.
        if (not args.skip_min_opt) and (st not in ts_names):
            target_fmax = p_fmax if st == "P" else min_fmax
            for escape_round in range(2):
                cur_nimag = int(hessians[st]["thermo"]["n_imag"])
                imag_vec = hessians[st].get("imag_mode_cart")
                if cur_nimag <= 0 or imag_vec is None:
                    break
                logger.info(
                    "Minimum '%s' has residual N_imag=%d (%s cm^-1); running mode-escape re-opt round %d (fmax=%.4f).",
                    st,
                    cur_nimag,
                    hessians[st]["thermo"].get("imag_freqs_cm1"),
                    escape_round + 1,
                    target_fmax,
                )
                mode_arr = np.asarray(imag_vec, dtype=np.float64)
                best_pos = relaxed[st]
                best_hess = hessians[st]
                best_e = float(hessians[st]["aimnet2_energy_ev"])
                best_nimag = cur_nimag
                best_fmax = float(opt_logs.get(st, {}).get("fmax_ev_ang", hessians[st]["fmax_ev_ang"]))
                for sign in (+1.0, -1.0):
                    cand_init = relaxed[st] + sign * 0.08 * mode_arr
                    cand_pos, cand_e, cand_fmax = relax_minimum_aimnet2(
                        symbols,
                        cand_init,
                        charge=charge,
                        multiplicity=mult,
                        calc=calc,
                        fmax=target_fmax,
                        max_steps=600,
                    )
                    cand_hess = analyze_stationary_point_aimnet2(
                        symbols,
                        cand_pos,
                        charge=charge,
                        multiplicity=mult,
                        temp_k=args.temp_k,
                        pressure_atm=pressure_atm,
                        calc=calc,
                        standard_state=standard_state,
                        phase_mode=phase_mode,
                    )
                    cand_nimag = int(cand_hess["thermo"]["n_imag"])
                    if (cand_nimag < best_nimag) or (cand_nimag == best_nimag and cand_e < best_e - 1e-5):
                        best_pos = cand_pos
                        best_hess = cand_hess
                        best_e = cand_e
                        best_nimag = cand_nimag
                        best_fmax = cand_fmax
                relaxed[st] = best_pos
                hessians[st] = best_hess
                opt_logs.setdefault(st, {}).update(
                    {
                        "energy_ev": best_e,
                        "fmax_ev_ang": best_fmax,
                        "target_fmax_ev_ang": target_fmax,
                        "converged": bool(best_fmax <= target_fmax),
                        "mode_escape_rounds": escape_round + 1,
                    }
                )
                if best_nimag == 0:
                    break
        write_xyz(work_xyz_dir / f"{st}.xyz", symbols, relaxed[st], f"{case_name} {st} AIMNet2")

    # 6. Bidirectional mass-weighted IRC verification & active-bond displacement check for every TS
    def _ref_energy_ev(st_name: str) -> float | None:
        opt_e = opt_logs.get(st_name, {}).get("energy_ev")
        if isinstance(opt_e, (int, float)) and not isinstance(opt_e, bool) and math.isfinite(float(opt_e)):
            return float(opt_e)
        hess_e = hessians.get(st_name, {}).get("aimnet2_energy_ev")
        if isinstance(hess_e, (int, float)) and not isinstance(hess_e, bool) and math.isfinite(float(hess_e)):
            return float(hess_e)
        return None

    irc_reports: dict[str, Any] = {}
    active_bond_reports: dict[str, Any] = {}
    irc_frames_combined: list[np.ndarray] = []
    irc_comments_combined: list[str] = []
    for ts_name, left_st, right_st in ts_pairs:
        imag_vec = hessians[ts_name].get("imag_mode_cart")
        ep_a_coords: np.ndarray | None = None
        ep_b_coords: np.ndarray | None = None
        if imag_vec is not None:
            irc = verify_ts_irc_aimnet2(
                symbols=symbols,
                ts_coords=relaxed[ts_name],
                imag_mode_cart=np.asarray(imag_vec, dtype=np.float64),
                ref_a_coords=relaxed[left_st],
                ref_b_coords=relaxed[right_st],
                charge=charge,
                multiplicity=mult,
                calc=calc,
                rmsd_tol=0.15,
                ref_a_energy=_ref_energy_ev(left_st),
                ref_b_energy=_ref_energy_ev(right_st),
            )
            ep_a_coords = irc.get("endpoint_a_coords")
            ep_b_coords = irc.get("endpoint_b_coords")
            fwd_end_coords = irc.get("forward_endpoint_coords")
            rev_end_coords = irc.get("reverse_endpoint_coords")
            ref_to_state = {"A": left_st, "B": right_st}
            fwd_matched = ref_to_state.get(str(irc.get("forward_matched_ref", "B")), right_st)
            rev_matched = ref_to_state.get(str(irc.get("reverse_matched_ref", "A")), left_st)
            irc_entry: dict[str, Any] = {
                k: v
                for k, v in irc.items()
                if k
                not in {
                    "path_coords",
                    "endpoint_a_coords",
                    "endpoint_b_coords",
                    "forward_endpoint_coords",
                    "reverse_endpoint_coords",
                }
            }
            irc_entry["irc_matched_minima"] = {"reverse": rev_matched, "forward": fwd_matched}
            if fwd_end_coords is not None:
                fwd_arr = np.asarray(fwd_end_coords, dtype=np.float64)
                fwd_xyz_name = f"irc_{ts_name.lower()}_forward_end.xyz"
                write_xyz(out_dir / fwd_xyz_name, symbols, fwd_arr, f"{case_name} | {ts_name} IRC forward -> {fwd_matched}")
                irc_entry["forward_endpoint_xyz"] = fwd_xyz_name
                irc_entry["forward_endpoint_coords"] = [[round(float(c), 8) for c in row] for row in fwd_arr.tolist()]
            if rev_end_coords is not None:
                rev_arr = np.asarray(rev_end_coords, dtype=np.float64)
                rev_xyz_name = f"irc_{ts_name.lower()}_reverse_end.xyz"
                write_xyz(out_dir / rev_xyz_name, symbols, rev_arr, f"{case_name} | {ts_name} IRC reverse -> {rev_matched}")
                irc_entry["reverse_endpoint_xyz"] = rev_xyz_name
                irc_entry["reverse_endpoint_coords"] = [[round(float(c), 8) for c in row] for row in rev_arr.tolist()]
            irc_reports[ts_name] = irc_entry
            if "path_energies" in irc:
                irc_reports[ts_name]["path_energies"] = [float(x) for x in irc["path_energies"]]
            if "path_coords" in irc and len(irc["path_coords"]) > 0:
                irc_energies = irc.get("path_energies", [float("nan")] * len(irc["path_coords"]))
                seg_comments = [
                    f"{case_name} | IRC {ts_name} ({left_st}<->{right_st}) step {idx}/{len(irc['path_coords']) - 1} | E_eV={float(e_val):.8f}"
                    for idx, e_val in enumerate(irc_energies)
                ]
                if len(ts_pairs) > 1:
                    write_multi_xyz(
                        out_dir / f"irc_{ts_name.lower()}_path.xyz",
                        symbols,
                        irc["path_coords"],
                        seg_comments,
                    )
                irc_frames_combined.extend(list(irc["path_coords"]))
                irc_comments_combined.extend(seg_comments)
        else:
            irc_reports[ts_name] = {"connected_strict": False, "error": f"No imaginary mode found for {ts_name}."}

        active_bond_reports[ts_name] = verify_active_bond_displacement(
            symbols,
            ts_coords=relaxed[ts_name],
            imag_mode_cart=np.asarray(imag_vec, dtype=np.float64) if imag_vec is not None else None,
            endpoint_a_coords=ep_a_coords if ep_a_coords is not None else relaxed[left_st],
            endpoint_b_coords=ep_b_coords if ep_b_coords is not None else relaxed[right_st],
        )

    if irc_frames_combined:
        write_multi_xyz(out_dir / "irc_path.xyz", symbols, irc_frames_combined, irc_comments_combined)

    # 7. Locked Owner Decision 1a Tiered G3 diagnostics + per-stationary-point status & DFT gate
    ts_diagnostics = _build_ts_diagnostics(
        ts_names,
        opt_logs,
        hessians,
        geometries={ts_name: (symbols, relaxed[ts_name]) for ts_name in ts_names},
        irc_reports=irc_reports,
        active_bond_reports=active_bond_reports,
    )

    stationary_point_status: dict[str, dict[str, Any]] = {}
    dft_gate_reasons: list[str] = []
    for st in active_states:
        clash_rep = check_nuclear_clash(symbols, relaxed[st])
        geom_valid = not clash_rep["has_clash"]
        thermo_st = hessians[st]["thermo"]
        n_imag_st = int(thermo_st.get("n_imag", -1))
        imag_list_st = thermo_st.get("imag_freqs_cm1", [])
        imag_freq_st = float(imag_list_st[0]) if imag_list_st else None
        opt_st = opt_logs.get(st, {})
        fmax_st = opt_st.get("fmax_ev_ang", hessians[st].get("fmax_ev_ang"))

        if st in ts_diagnostics:
            td = ts_diagnostics[st]
            ab = active_bond_reports.get(st, {})
            stationary_point_status[st] = {
                "status": td["status"],
                "gradient_converged": bool(td["gradient_converged"]),
                "geometry_valid": bool(td["geometry_valid"]),
                "is_first_order_saddle": bool(td["is_first_order_saddle"]),
                "n_imag": n_imag_st,
                "imag_freq_cm1": imag_freq_st,
                "irc_connected_strict": td.get("irc_connected_strict"),
                "active_bond_displacement_verified": td.get("active_bond_displacement_verified"),
                "ts_saddle_valid": bool(td["ts_saddle_valid"]),
                "g3_tier": td.get("g3_tier"),
                "g3_gate_reason": td.get("g3_gate_reason"),
                "active_atom_indices": ab.get("active_pair"),
                "active_atom_indices_source": ab.get("source"),
                "active_bond_delta_ang": ab.get("max_reactive_bond_delta_ang"),
                "fmax_ev_ang": float(fmax_st) if fmax_st is not None else None,
            }
            if not td["ts_saddle_valid"]:
                dft_gate_reasons.append(f"{st}: {td['g3_gate_reason']}")
        else:
            grad_conv_min = bool(opt_st.get("converged", True))
            if not geom_valid:
                min_status = "FAILED_UNPHYSICAL_GEOMETRY"
                dft_gate_reasons.append(f"{st}: unphysical nuclear clash ({clash_rep['summary']})")
            elif n_imag_st != 0:
                min_status = "FAILED_MINIMUM_IMAGINARY_MODE"
                dft_gate_reasons.append(
                    f"{st}: minimum has N_imag={n_imag_st} ({imag_list_st} cm^-1; expected 0)"
                )
            else:
                min_status = "CONVERGED_MINIMUM"
            stationary_point_status[st] = {
                "status": min_status,
                "gradient_converged": grad_conv_min,
                "geometry_valid": geom_valid,
                "is_first_order_saddle": False,
                "n_imag": n_imag_st,
                "imag_freq_cm1": imag_freq_st,
                "irc_connected_strict": None,
                "active_bond_displacement_verified": None,
                "ts_saddle_valid": None,
                "g3_tier": None,
                "g3_gate_reason": None,
                "active_atom_indices": None,
                "active_atom_indices_source": None,
                "active_bond_delta_ang": None,
                "fmax_ev_ang": float(fmax_st) if fmax_st is not None else None,
            }

    mlff_gate_strict_passed = len(dft_gate_reasons) == 0
    allow_unconverged_dft = bool(getattr(args, "allow_unconverged_dft", False))
    gate_overridden = bool(allow_unconverged_dft and not mlff_gate_strict_passed)
    dft_gate_passed = bool(mlff_gate_strict_passed or allow_unconverged_dft)
    publication_eligible = bool(mlff_gate_strict_passed and not gate_overridden)

    # Write top-level ts_polished.xyz ONLY if the primary TS has no nuclear clash
    primary_ts = "TS" if "TS" in relaxed else max(ts_names, key=lambda s: float(hessians[s]["aimnet2_energy_ev"]))
    if stationary_point_status[primary_ts]["geometry_valid"]:
        p_thermo = hessians[primary_ts]["thermo"]
        p_imag = p_thermo.get("imag_freqs_cm1", [])
        p_imag_str = f"{p_imag[0]:.2f} cm^-1" if p_imag else "none"
        write_xyz(
            out_dir / "ts_polished.xyz",
            symbols,
            relaxed[primary_ts],
            f"{case_name} | {primary_ts} AIMNet2 ({pathway_mode}) | N_imag={p_thermo['n_imag']} ({p_imag_str})",
        )

    explicit_mol = _parse_state_molecularity_arg(getattr(args, "state_molecularity", None))
    state_molecularity = infer_state_molecularity(
        {st: {"symbols": symbols, "coords": relaxed[st]} for st in active_states},
        explicit_molecularity=explicit_mol or None,
        reactant_molecularity=getattr(args, "reactant_molecularity", None),
        product_molecularity=getattr(args, "product_molecularity", None),
    )

    mlff_stage_payload: dict[str, Any] = {
        "case_name": case_name,
        "course_id": str(getattr(args, "course_id", "CHEM312") or "CHEM312"),
        "reaction_equation": eff_eq,
        "pathway_mode": pathway_mode,
        "input_mode": input_mode,
        "stationary_points": list(active_states),
        "stationary_point_status": stationary_point_status,
        "dft_gate_passed": dft_gate_passed,
        "mlff_gate_strict_passed": mlff_gate_strict_passed,
        "allow_unconverged_dft": allow_unconverged_dft,
        "gate_overridden": gate_overridden,
        "publication_eligible": publication_eligible,
        "dft_gate_reasons": dft_gate_reasons,
        "state_molecularity": state_molecularity,
        "charge": charge,
        "multiplicity": mult,
        "temp_k": args.temp_k,
        "pressure_atm": pressure_atm,
        "solvent_name": eff_solvent,
        "eps": eff_eps,
        "solvation_model": args.solvation_model,
        "standard_state": standard_state,
        "aimnet_model": args.aimnet_model,
        "min_fmax_ev_ang": min_fmax,
        "p_fmax_ev_ang": p_fmax,
        "stoichiometry": stoich_final,
        "intermediate_discovery": intermediate_discovery,
        "optimization": opt_logs,
        "ts_diagnostics": ts_diagnostics,
        "active_bond_verification": active_bond_reports,
        "neb": neb_logs,
        "hessians": hessians,
        "irc": irc_reports,
    }
    (out_dir / "mlff_stage.json").write_text(
        json.dumps(mlff_stage_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return mlff_stage_payload


def _resolve_active_states(out_dir: Path, geom_dir: Path) -> tuple[str, ...]:
    mlff_json = out_dir / "mlff_stage.json"
    if mlff_json.is_file():
        mlff_data = json.loads(mlff_json.read_text(encoding="utf-8"))
        pts = mlff_data.get("stationary_points")
        if pts:
            return tuple(str(s) for s in pts)
    if (geom_dir / "TS.xyz").is_file() and not (geom_dir / "Int_tet.xyz").is_file():
        return ELEMENTARY_STATIONARY_STATES
    return STATIONARY_STATES


def _run_dft_stage(args: argparse.Namespace, out_dir: Path, charge: int, mult: int) -> None:
    geom_dir = out_dir / "mlff_geometries"
    if not geom_dir.is_dir():
        geom_dir = Path(args.input_dir)
    active_states = _resolve_active_states(out_dir, geom_dir)
    loaded = load_reaction_inputs(geom_dir, required_states=active_states, candidate_states=active_states)

    dft_results: dict[str, Any] = {}
    cpu_benchmarks: dict[str, Any] = {}
    dft_disp = resolve_dft_dispersion(args.xc, args.disp)
    basis_info = resolve_dft_basis(
        args.basis,
        charge=charge,
        auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
        allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
    )
    eff_basis = str(basis_info["basis"])

    for st in active_states:
        syms = loaded[st]["symbols"]
        coords = loaded[st]["coords"]
        primary_engine = "gpu" if args.dft_engine in {"gpu", "both"} else "cpu"
        clash_report = check_nuclear_clash(syms, coords)
        if clash_report["has_clash"]:
            msg = f"Pre-DFT nuclear clash guard rejected state '{st}': {clash_report['summary']}"
            logger.warning("%s — skipping PySCF DFT single point.", msg)
            dft_results[st] = {
                "engine": primary_engine,
                "converged": False,
                "status": "FAILED_UNPHYSICAL_GEOMETRY",
                "error": msg,
                "nuclear_clash": clash_report,
                "e_tot_ha": None,
                "basis": eff_basis,
                "xc": args.xc,
                "disp": dft_disp["disp"],
                "nlc": dft_disp["nlc"] or "none",
                "grid_level": int(args.grid_level),
                "nlc_grid_level": int(args.nlc_grid_level) if dft_disp["nlc"] else None,
                "wall_seconds": 0.0,
            }
            continue
        dft_results[st] = run_pyscf_single_point(
            symbols=syms,
            coords=coords,
            charge=charge,
            multiplicity=mult,
            basis=args.basis,
            xc=args.xc,
            disp=args.disp,
            solvent_name=args.solvent,
            eps=args.eps,
            solvation_model=args.solvation_model,
            engine=primary_engine,
            grid_level=args.grid_level,
            nlc_grid_level=args.nlc_grid_level,
            gas_phase_ftmw_lock=args.gas_phase_ftmw_lock,
            auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
            allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
        )
        if args.dft_engine == "both" and (args.benchmark_all_cpu or st == "R"):
            cpu_benchmarks[st] = run_pyscf_single_point(
                symbols=syms,
                coords=coords,
                charge=charge,
                multiplicity=mult,
                basis=args.basis,
                xc=args.xc,
                disp=args.disp,
                solvent_name=args.solvent,
                eps=args.eps,
                solvation_model=args.solvation_model,
                engine="cpu",
                grid_level=args.grid_level,
                nlc_grid_level=args.nlc_grid_level,
                gas_phase_ftmw_lock=args.gas_phase_ftmw_lock,
                auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
                allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
            )

    payload = {
        "dft_engine": args.dft_engine,
        "stationary_points": list(active_states),
        "dft_results": dft_results,
        "cpu_benchmarks": cpu_benchmarks,
    }
    (out_dir / "dft_stage.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _write_gate_skipped_dft_stage(
    args: argparse.Namespace,
    out_dir: Path,
    mlff_data: dict[str, Any],
    charge: int,
) -> None:
    """Writes an honest unexecuted dft_stage.json when MLFF tiered G3 gate blocks DFT."""
    active_states = tuple(str(s) for s in mlff_data.get("stationary_points", STATIONARY_STATES))
    st_status_map = mlff_data.get("stationary_point_status") or {}
    dft_disp = resolve_dft_dispersion(args.xc, args.disp)
    basis_info = resolve_dft_basis(
        args.basis,
        charge=charge,
        auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
        allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
    )
    eff_basis = str(basis_info["basis"])
    primary_engine = "gpu" if args.dft_engine in {"gpu", "both"} else "cpu"
    gate_reasons = mlff_data.get("dft_gate_reasons") or ["MLFF tiered G3 saddle/minimum gate failed."]

    dft_results: dict[str, Any] = {}
    for st in active_states:
        st_info = st_status_map.get(st, {})
        st_mlff_status = str(st_info.get("status") or "")
        if st_mlff_status.startswith("FAILED_"):
            st_dft_status = st_mlff_status
        else:
            st_dft_status = "SKIPPED_MLFF_GATE_FAILED"
        dft_results[st] = {
            "engine": primary_engine,
            "converged": False,
            "status": st_dft_status,
            "error": "; ".join(str(r) for r in gate_reasons),
            "e_tot_ha": None,
            "basis": eff_basis,
            "xc": args.xc,
            "disp": dft_disp["disp"],
            "nlc": dft_disp["nlc"] or "none",
            "grid_level": int(args.grid_level),
            "nlc_grid_level": int(args.nlc_grid_level) if dft_disp["nlc"] else None,
            "wall_seconds": 0.0,
        }
    payload = {
        "dft_engine": args.dft_engine,
        "stationary_points": list(active_states),
        "dft_gate_blocked": True,
        "dft_gate_reasons": gate_reasons,
        "dft_results": dft_results,
        "cpu_benchmarks": {},
    }
    (out_dir / "dft_stage.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _run_dft_single_stage(
    args: argparse.Namespace,
    out_dir: Path,
    charge: int,
    mult: int,
    case_name: str,
) -> dict[str, Any]:
    """
    Executes a single stationary-point PySCF DFT calculation for parallel GitHub Actions
    matrix shards (`--stage dft_single --state-name <R|TS1|Int_tet|TS2|P|TS> --mlff-dir <dir>`),
    preserving full DF-wB97M-V/def2-TZVPP(D)+PCM accuracy and `--auto-diffuse-anions`.
    """
    state_name = str(getattr(args, "state_name", None) or "").strip()
    if not state_name:
        raise ValueError("--stage dft_single requires --state-name (e.g., R, TS1, Int_tet, TS2, P, or TS).")

    mlff_dir = Path(args.mlff_dir) if getattr(args, "mlff_dir", None) else out_dir
    geom_candidates: list[Path] = [
        mlff_dir / "mlff_geometries" / f"{state_name}.xyz",
        mlff_dir / f"{state_name}.xyz",
    ]
    if getattr(args, "input_dir", None):
        in_cand = resolve_state_xyz_path(Path(args.input_dir), state_name)
        if in_cand is not None:
            geom_candidates.append(in_cand)

    xyz_path = next((p for p in geom_candidates if p.is_file()), None)
    if xyz_path is None:
        raise FileNotFoundError(
            f"Geometry XYZ for --state-name '{state_name}' not found in {mlff_dir / 'mlff_geometries'} "
            f"(checked {[str(p) for p in geom_candidates]})."
        )

    syms, coords, _ = read_xyz(xyz_path)
    dft_disp = resolve_dft_dispersion(args.xc, args.disp)
    basis_info = resolve_dft_basis(
        args.basis,
        charge=charge,
        auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
        allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
    )
    eff_basis = str(basis_info["basis"])
    primary_engine = "gpu" if args.dft_engine in {"gpu", "both"} else "cpu"

    cpu_benchmark: dict[str, Any] | None = None
    clash_report = check_nuclear_clash(syms, coords)
    if clash_report["has_clash"]:
        msg = f"Pre-DFT nuclear clash guard rejected state '{state_name}': {clash_report['summary']}"
        logger.warning("%s — skipping PySCF DFT single point.", msg)
        dft_res: dict[str, Any] = {
            "engine": primary_engine,
            "converged": False,
            "status": "FAILED_UNPHYSICAL_GEOMETRY",
            "error": msg,
            "nuclear_clash": clash_report,
            "e_tot_ha": None,
            "basis": eff_basis,
            "basis_requested": basis_info["basis_requested"],
            "basis_is_diffuse": bool(basis_info["basis_is_diffuse"]),
            "basis_auto_upgraded": bool(basis_info["basis_auto_upgraded"]),
            "non_diffuse_anion_override": bool(basis_info["non_diffuse_anion_override"]),
            "basis_provenance_note": basis_info["basis_provenance_note"],
            "xc": args.xc,
            "disp": dft_disp["disp"],
            "nlc": dft_disp["nlc"] or "none",
            "grid_level": int(args.grid_level),
            "nlc_grid_level": int(args.nlc_grid_level) if dft_disp["nlc"] else None,
            "charge": int(charge),
            "multiplicity": int(mult),
            "wall_seconds": 0.0,
        }
    else:
        dft_res = run_pyscf_single_point(
            symbols=syms,
            coords=coords,
            charge=charge,
            multiplicity=mult,
            basis=args.basis,
            xc=args.xc,
            disp=args.disp,
            solvent_name=args.solvent,
            eps=args.eps,
            solvation_model=args.solvation_model,
            engine=primary_engine,
            grid_level=args.grid_level,
            nlc_grid_level=args.nlc_grid_level,
            gas_phase_ftmw_lock=args.gas_phase_ftmw_lock,
            auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
            allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
        )
        if args.dft_engine == "both" and (args.benchmark_all_cpu or state_name == "R"):
            cpu_benchmark = run_pyscf_single_point(
                symbols=syms,
                coords=coords,
                charge=charge,
                multiplicity=mult,
                basis=args.basis,
                xc=args.xc,
                disp=args.disp,
                solvent_name=args.solvent,
                eps=args.eps,
                solvation_model=args.solvation_model,
                engine="cpu",
                grid_level=args.grid_level,
                nlc_grid_level=args.nlc_grid_level,
                gas_phase_ftmw_lock=args.gas_phase_ftmw_lock,
                auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
                allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
            )

    try:
        xyz_rel = xyz_path.relative_to(mlff_dir).as_posix()
    except ValueError:
        xyz_rel = xyz_path.name

    shard_payload: dict[str, Any] = {
        "schema": "cochem.kinetic.dft-shard/1",
        "state_name": state_name,
        "case_name": case_name,
        "charge": int(charge),
        "multiplicity": int(mult),
        "dft_engine": args.dft_engine,
        "xyz_source": xyz_rel,
        "xyz_sha256": sha256_file(xyz_path),
        "dft_result": dft_res,
        "cpu_benchmark": cpu_benchmark,
    }
    shard_path = out_dir / f"dft_state_{state_name}.json"
    shard_path.write_text(json.dumps(shard_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "schema": shard_payload["schema"],
        "state_name": state_name,
        "shard_path": str(shard_path),
        "converged": bool(dft_res.get("converged", False)),
        "status": dft_res.get("status") or ("CONVERGED" if dft_res.get("converged") else "FAILED"),
        "basis": dft_res.get("basis"),
        "e_tot_ha": dft_res.get("e_tot_ha"),
        "wall_seconds": dft_res.get("wall_seconds"),
    }


def _run_merge_dft_stage(
    args: argparse.Namespace,
    out_dir: Path,
    charge: int,
    mult: int,
    case_name: str,
    eq: str | None,
) -> dict[str, Any]:
    """
    Merges parallel `dft_state_<state>.json` shards into `dft_stage.json` and runs
    canonical `_run_assemble_stage` so `stationary_table.md`, `results.json`, and
    `rxn_export_v1/` match serial `--stage all` 100%.
    """
    mlff_dir = Path(args.mlff_dir) if getattr(args, "mlff_dir", None) else out_dir
    shards_dir = Path(args.dft_shards_dir) if getattr(args, "dft_shards_dir", None) else out_dir

    if not (mlff_dir / "mlff_stage.json").is_file():
        raise FileNotFoundError(f"mlff_stage.json not found in --mlff-dir: {mlff_dir}")

    # Stage MLFF artifacts into out_dir when mlff_dir != out_dir so out_dir is self-contained
    if mlff_dir.resolve() != out_dir.resolve():
        shutil.copyfile(mlff_dir / "mlff_stage.json", out_dir / "mlff_stage.json")
        src_geom_dir = mlff_dir / "mlff_geometries"
        if src_geom_dir.is_dir():
            dst_geom_dir = out_dir / "mlff_geometries"
            dst_geom_dir.mkdir(parents=True, exist_ok=True)
            for xyz_f in sorted(src_geom_dir.glob("*.xyz")):
                shutil.copyfile(xyz_f, dst_geom_dir / xyz_f.name)
        for pattern in (
            "neb_path.xyz",
            "irc_path.xyz",
            "neb_*_path.xyz",
            "irc_*_path.xyz",
            "irc_*_forward_end.xyz",
            "irc_*_reverse_end.xyz",
        ):
            for traj_f in sorted(mlff_dir.glob(pattern)):
                if traj_f.is_file():
                    shutil.copyfile(traj_f, out_dir / traj_f.name)

    merge_dft_shards(
        mlff_dir=out_dir,
        dft_shards_dir=shards_dir,
        output_dir=out_dir,
    )
    return _run_assemble_stage(args, out_dir, charge, mult, case_name, eq)


def _run_assemble_stage(
    args: argparse.Namespace,
    out_dir: Path,
    charge: int,
    mult: int,
    case_name: str,
    eq: str | None,
) -> dict[str, Any]:
    mlff_data = json.loads((out_dir / "mlff_stage.json").read_text(encoding="utf-8"))
    dft_data = json.loads((out_dir / "dft_stage.json").read_text(encoding="utf-8"))
    geom_dir = out_dir / "mlff_geometries"
    if not geom_dir.is_dir() and getattr(args, "mlff_dir", None):
        cand_mlff_geom = Path(args.mlff_dir) / "mlff_geometries"
        if cand_mlff_geom.is_dir():
            geom_dir = cand_mlff_geom
    if not geom_dir.is_dir() and getattr(args, "input_dir", None):
        geom_dir = Path(args.input_dir)
    if not geom_dir.is_dir():
        raise FileNotFoundError(
            f"Stationary geometries directory not found in {out_dir / 'mlff_geometries'} or --input-dir."
        )
    active_states = tuple(str(s) for s in mlff_data.get("stationary_points", STATIONARY_STATES))
    loaded = load_reaction_inputs(geom_dir, required_states=active_states, candidate_states=active_states)

    explicit_mol_cli = _parse_state_molecularity_arg(getattr(args, "state_molecularity", None))
    merged_explicit_mol: dict[str, int] = {}
    if isinstance(mlff_data.get("state_molecularity"), dict):
        for k, v in mlff_data["state_molecularity"].items():
            merged_explicit_mol[str(k)] = int(v)
    merged_explicit_mol.update(explicit_mol_cli)

    resolved_molecularity = infer_state_molecularity(
        loaded,
        explicit_molecularity=merged_explicit_mol or None,
        reactant_molecularity=getattr(args, "reactant_molecularity", None),
        product_molecularity=getattr(args, "product_molecularity", None),
    )

    states_data: dict[str, Any] = {}
    for st in active_states:
        states_data[st] = {
            "symbols": loaded[st]["symbols"],
            "coords": loaded[st]["coords"],
            "n_molecules": resolved_molecularity[st],
            "hessian": mlff_data["hessians"][st],
            "dft": dft_data["dft_results"][st],
            "dft_cpu_benchmark": dft_data.get("cpu_benchmarks", {}).get(st),
        }

    eff_solvent, eff_eps = resolve_solvent_eps(args.solvent, args.eps)
    dft_disp = resolve_dft_dispersion(args.xc, args.disp)
    eff_eq = eq or mlff_data.get("reaction_equation") or (
        "R -> TS -> P" if active_states == ELEMENTARY_STATIONARY_STATES else "R -> TS1 -> Int_tet -> TS2 -> P"
    )
    pressure_atm = _validated_pressure_atm(args, fallback=float(mlff_data.get("pressure_atm", 1.0)))
    ref_dft_basis = (dft_data.get("dft_results", {}).get("R") or {}).get("basis")
    if ref_dft_basis:
        eff_basis = str(ref_dft_basis)
    else:
        eff_basis = str(
            resolve_dft_basis(
                args.basis,
                charge=charge,
                auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
                allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
            )["basis"]
        )
    metadata = {
        "case_name": case_name,
        "course_id": str(getattr(args, "course_id", None) or mlff_data.get("course_id") or "CHEM312"),
        "pathway_mode": mlff_data.get(
            "pathway_mode",
            "elementary_3pt" if active_states == ELEMENTARY_STATIONARY_STATES else "stepwise_5pt",
        ),
        "input_mode": mlff_data.get("input_mode", "5pt_explicit"),
        "stationary_points": list(active_states),
        "stationary_point_status": mlff_data.get("stationary_point_status"),
        "dft_gate_passed": mlff_data.get("dft_gate_passed"),
        "mlff_gate_strict_passed": mlff_data.get("mlff_gate_strict_passed"),
        "allow_unconverged_dft": bool(
            getattr(args, "allow_unconverged_dft", False) or mlff_data.get("allow_unconverged_dft", False)
        ),
        "gate_overridden": bool(mlff_data.get("gate_overridden", False)),
        "intermediate_discovery": mlff_data.get("intermediate_discovery"),
        "ts_diagnostics": mlff_data.get("ts_diagnostics"),
        "temp_k": args.temp_k,
        "pressure_atm": pressure_atm,
        "standard_state": getattr(args, "standard_state", "auto"),
        "state_molecularity": resolved_molecularity,
        "basis": eff_basis,
        "xc": args.xc,
        "disp": dft_disp["disp"],
        "nlc": dft_disp["nlc"] or "none",
        "grid_level": int(args.grid_level),
        "nlc_grid_level": int(args.nlc_grid_level) if dft_disp["nlc"] else None,
        "solvation_model": args.solvation_model,
        "solvent_name": eff_solvent,
        "eps": eff_eps,
        "dft_engine": args.dft_engine,
        "aimnet_model": args.aimnet_model,
    }
    return assemble_and_export_profile(
        output_dir=out_dir,
        case_name=case_name,
        reaction_equation=eff_eq,
        states_data=states_data,
        stoich_report=mlff_data["stoichiometry"],
        irc_reports=mlff_data["irc"],
        metadata=metadata,
    )


def _cmd_list_specs(_args: argparse.Namespace) -> int:
    for name in list_builtin_specs():
        spec = get_builtin_spec(name)
        print(
            f"{name}: {spec['formula']} ({spec['n_atoms']} atoms, Q={spec['charge']}, M={spec['multiplicity']}) | "
            f"{spec['reaction_equation']}"
        )
    return 0


def _cmd_validate_stoich(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    spec = get_builtin_spec(args.spec) if args.spec else None
    charge = args.charge if args.charge is not None else (spec["charge"] if spec else 0)
    mult = args.multiplicity if args.multiplicity is not None else (spec["multiplicity"] if spec else 1)
    expected_formula = args.expected_formula or (spec["formula"] if spec else None)

    if args.states:
        required_states = tuple(args.states)
        candidate_states = required_states
    elif spec is not None and "required_states" in spec:
        required_states = tuple(spec["required_states"])
        candidate_states = tuple(spec.get("stationary_states", required_states))
    elif resolve_state_xyz_path(input_dir, "Int_tet") is None and resolve_state_xyz_path(input_dir, "R") is not None and resolve_state_xyz_path(input_dir, "P") is not None:
        required_states = ("R", "P")
        candidate_states = ALL_CANDIDATE_STATES
    else:
        required_states = STATIONARY_STATES
        candidate_states = STATIONARY_STATES

    loaded = _load_input_geometries(
        input_dir,
        required_states=required_states,
        candidate_states=candidate_states,
    )
    report = validate_stationary_stoichiometry(
        loaded,
        expected_charge=charge,
        expected_multiplicity=mult,
        expected_formula=expected_formula,
        require_same_atom_order=not args.allow_reordered,
    )
    print(json.dumps(report, indent=2))
    return 0


def _default_aimnet_python() -> str | None:
    """Return non-empty $COCHEM_AIMNET_PYTHON from the environment, or None."""
    raw = os.environ.get("COCHEM_AIMNET_PYTHON", "").strip()
    return raw or None


def _require_executable_python(executable: str, label: str) -> str:
    """Fail closed if a configured isolated Python interpreter does not exist."""
    if not Path(executable).is_file() and shutil.which(executable) is None:
        raise FileNotFoundError(
            f"{label} Python executable not found: {executable!r}. "
            "Pass a valid interpreter path or update COCHEM_AIMNET_PYTHON."
        )
    return executable


def _cmd_rxn_profile(args: argparse.Namespace) -> int:
    pressure_atm = _validated_pressure_atm(args)
    # Method Matrix v4 Guard G7: fail closed on VV10 + Grimme dispersion before any MLFF/DFT work
    resolve_dft_dispersion(args.xc, args.disp)

    if args.stage not in {"dft_single", "merge_dft"} and not getattr(args, "input_dir", None):
        raise ValueError(f"--stage {args.stage} requires --input-dir.")

    # For shard/merge stages, inherit charge/multiplicity/case defaults from mlff_stage.json if available
    mlff_meta_defaults: dict[str, Any] = {}
    if args.stage in {"dft_single", "merge_dft"}:
        mlff_dir_hint = Path(args.mlff_dir) if getattr(args, "mlff_dir", None) else Path(args.output_dir)
        mlff_json_hint = mlff_dir_hint / "mlff_stage.json"
        if mlff_json_hint.is_file():
            mlff_meta_defaults = json.loads(mlff_json_hint.read_text(encoding="utf-8"))

    spec = get_builtin_spec(args.spec) if args.spec else None
    if args.charge is not None:
        charge = int(args.charge)
        if "charge" in mlff_meta_defaults and int(mlff_meta_defaults["charge"]) != charge:
            raise ValueError(
                f"CLI --charge={charge} mismatches mlff_stage.json charge={mlff_meta_defaults['charge']}."
            )
    elif "charge" in mlff_meta_defaults:
        charge = int(mlff_meta_defaults["charge"])
    elif spec is not None:
        charge = int(spec["charge"])
    else:
        charge = 0

    if args.multiplicity is not None:
        mult = int(args.multiplicity)
        if "multiplicity" in mlff_meta_defaults and int(mlff_meta_defaults["multiplicity"]) != mult:
            raise ValueError(
                f"CLI --multiplicity={mult} mismatches mlff_stage.json multiplicity={mlff_meta_defaults['multiplicity']}."
            )
    elif "multiplicity" in mlff_meta_defaults:
        mult = int(mlff_meta_defaults["multiplicity"])
    elif spec is not None:
        mult = int(spec["multiplicity"])
    else:
        mult = 1

    case_name = (
        args.case_name
        or mlff_meta_defaults.get("case_name")
        or (spec["name"] if spec else Path(args.output_dir).name)
    )
    eq: str | None = (
        args.reaction_equation
        or mlff_meta_defaults.get("reaction_equation")
        or (spec["reaction_equation"] if spec else None)
    )
    if args.expected_formula is None and spec is not None:
        args.expected_formula = spec["formula"]

    # Fail-closed safety gates before creating output directory or running MLFF/DFT work
    if args.stage in {"all", "mlff"}:
        validate_aimnet2_spin_model(
            multiplicity=mult,
            model=args.aimnet_model,
            open_shell_qualified=bool(getattr(args, "open_shell_aimnet", False)),
        )
    if args.stage in {"all", "dft", "dft_single"}:
        resolve_dft_basis(
            args.basis,
            charge=charge,
            auto_diffuse_anions=bool(getattr(args, "auto_diffuse_anions", False)),
            allow_non_diffuse_anion=bool(getattr(args, "allow_non_diffuse_anion", False)),
        )
    if getattr(args, "state_molecularity", None) is not None:
        _parse_state_molecularity_arg(args.state_molecularity)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "validate":
        loaded = load_reaction_inputs(
            Path(args.input_dir),
            required_states=("R", "P"),
            candidate_states=ALL_CANDIDATE_STATES,
        )
        report = validate_stationary_stoichiometry(
            loaded,
            expected_charge=charge,
            expected_multiplicity=mult,
            expected_formula=args.expected_formula,
            require_same_atom_order=True,
        )
        report["input_mode"] = detect_input_mode(loaded)
        report["temp_k"] = float(args.temp_k)
        report["pressure_atm"] = pressure_atm
        print(json.dumps(report, indent=2))
        return 0

    if args.stage == "mlff":
        mlff_payload = _run_mlff_stage(args, out_dir, charge, mult, case_name, eq)
        print(
            json.dumps(
                {
                    "case_name": mlff_payload["case_name"],
                    "pathway_mode": mlff_payload["pathway_mode"],
                    "stationary_points": mlff_payload["stationary_points"],
                    "dft_gate_passed": mlff_payload["dft_gate_passed"],
                    "mlff_gate_strict_passed": mlff_payload["mlff_gate_strict_passed"],
                    "dft_gate_reasons": mlff_payload["dft_gate_reasons"],
                    "mlff_stage_json": str(out_dir / "mlff_stage.json"),
                },
                indent=2,
            )
        )
        return 0

    if args.stage == "dft":
        _run_dft_stage(args, out_dir, charge, mult)
        return 0

    if args.stage == "dft_single":
        shard_summary = _run_dft_single_stage(args, out_dir, charge, mult, case_name)
        print(json.dumps(shard_summary, indent=2))
        return 0

    if args.stage == "merge_dft":
        summary = _run_merge_dft_stage(args, out_dir, charge, mult, case_name, eq)
        print(json.dumps(summary, indent=2))
        return 0

    if args.stage == "assemble":
        summary = _run_assemble_stage(args, out_dir, charge, mult, case_name, eq)
        print(json.dumps(summary, indent=2))
        return 0

    # stage == "all": allow separate Python silos if --aimnet-python, $COCHEM_AIMNET_PYTHON, or --pyscf-python supplied
    resolved_aimnet_py = (args.aimnet_python or "").strip() or _default_aimnet_python()
    resolved_pyscf_py = (args.pyscf_python or "").strip() or None
    if resolved_aimnet_py or resolved_pyscf_py:
        aimnet_py = (
            _require_executable_python(resolved_aimnet_py, "AIMNet2")
            if resolved_aimnet_py
            else sys.executable
        )
        pyscf_py = (
            _require_executable_python(resolved_pyscf_py, "PySCF")
            if resolved_pyscf_py
            else sys.executable
        )
        base_flags = [
            "-m", "cochem_kinetic.cli", "rxn-profile",
            "--input-dir", str(args.input_dir),
            "--output-dir", str(out_dir),
            "--charge", str(charge),
            "--multiplicity", str(mult),
            "--solvent", str(args.solvent),
            "--temp-k", str(args.temp_k),
            "--pressure-atm", str(pressure_atm),
            "--standard-state", str(args.standard_state),
            "--xc", str(args.xc),
            "--disp", str(args.disp),
            "--solvation-model", str(args.solvation_model),
            "--dft-engine", str(args.dft_engine),
            "--grid-level", str(args.grid_level),
            "--nlc-grid-level", str(args.nlc_grid_level),
            "--ts-method", str(args.ts_method),
            "--ts-max-steps", str(args.ts_max_steps),
            "--neb-images", str(args.neb_images),
            "--aimnet-model", str(args.aimnet_model),
            "--pathway-mode", str(args.pathway_mode),
            "--min-fmax", str(args.min_fmax),
            "--p-fmax", str(args.p_fmax),
            "--course-id", str(args.course_id),
            "--case-name", case_name,
        ]
        if args.basis is not None:
            base_flags.extend(["--basis", str(args.basis)])
        if args.auto_diffuse_anions:
            base_flags.append("--auto-diffuse-anions")
        if args.allow_non_diffuse_anion:
            base_flags.append("--allow-non-diffuse-anion")
        if getattr(args, "allow_unconverged_dft", False):
            base_flags.append("--allow-unconverged-dft")
        if getattr(args, "open_shell_aimnet", False):
            base_flags.append("--open-shell-aimnet")
        if getattr(args, "ts1_xyz", None):
            base_flags.extend(["--ts1-xyz", str(args.ts1_xyz)])
        if getattr(args, "ts2_xyz", None):
            base_flags.extend(["--ts2-xyz", str(args.ts2_xyz)])
        if getattr(args, "ts_xyz", None):
            base_flags.extend(["--ts-xyz", str(args.ts_xyz)])
        if getattr(args, "reactant_molecularity", None) is not None:
            base_flags.extend(["--reactant-molecularity", str(args.reactant_molecularity)])
        if getattr(args, "product_molecularity", None) is not None:
            base_flags.extend(["--product-molecularity", str(args.product_molecularity)])
        if getattr(args, "state_molecularity", None):
            base_flags.extend(["--state-molecularity", str(args.state_molecularity)])
        if eq is not None:
            base_flags.extend(["--reaction-equation", eq])
        if args.eps is not None:
            base_flags.extend(["--eps", str(args.eps)])
        if args.expected_formula:
            base_flags.extend(["--expected-formula", args.expected_formula])
        if args.skip_min_opt:
            base_flags.append("--skip-min-opt")
        if args.force_neb:
            base_flags.append("--force-neb")
        if args.benchmark_all_cpu:
            base_flags.append("--benchmark-all-cpu")
        if args.gas_phase_ftmw_lock:
            base_flags.append("--gas-phase-ftmw-lock")

        subprocess.run([aimnet_py, *base_flags, "--stage", "mlff"], check=True)
        mlff_data = json.loads((out_dir / "mlff_stage.json").read_text(encoding="utf-8"))
        if mlff_data.get("dft_gate_passed", True) or getattr(args, "allow_unconverged_dft", False):
            subprocess.run([pyscf_py, *base_flags, "--stage", "dft"], check=True)
        else:
            logger.warning(
                "MLFF tiered G3 gate failed (%s) — skipping PySCF DFT stage (pass --allow-unconverged-dft to override).",
                mlff_data.get("dft_gate_reasons"),
            )
            _write_gate_skipped_dft_stage(args, out_dir, mlff_data, charge)
        summary = _run_assemble_stage(args, out_dir, charge, mult, case_name, eq)
        print(json.dumps(summary, indent=2))
        return 0

    mlff_data = _run_mlff_stage(args, out_dir, charge, mult, case_name, eq)
    if mlff_data.get("dft_gate_passed", True) or getattr(args, "allow_unconverged_dft", False):
        _run_dft_stage(args, out_dir, charge, mult)
    else:
        logger.warning(
            "MLFF tiered G3 gate failed (%s) — skipping PySCF DFT stage (pass --allow-unconverged-dft to override).",
            mlff_data.get("dft_gate_reasons"),
        )
        _write_gate_skipped_dft_stage(args, out_dir, mlff_data, charge)
    summary = _run_assemble_stage(args, out_dir, charge, mult, case_name, eq)
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cochem-kinetic",
        description="CoChem-KINETIC: Charge-Aware Reaction Profile, IRC & Thermochemistry CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-specs", help="List built-in CHEM 312 reaction specifications.")
    p_list.set_defaults(func=_cmd_list_specs)

    p_val = sub.add_parser("validate-stoich", help="Validate atom/charge/spin balance across stationary or monomer XYZ files.")
    p_val.add_argument("--input-dir", required=True, help="Directory containing XYZ files (e.g. R.xyz/P.xyz, 5-state set, or monomer.xyz)")
    p_val.add_argument("--spec", choices=list_builtin_specs(), default=None)
    p_val.add_argument("--charge", type=int, default=None)
    p_val.add_argument("--multiplicity", type=int, default=None)
    p_val.add_argument("--expected-formula", type=str, default=None)
    p_val.add_argument("--states", nargs="+", default=None, help="Explicit state basenames to validate (e.g. --states R P or --states monomer)")
    p_val.add_argument("--allow-reordered", action="store_true")
    p_val.set_defaults(func=_cmd_validate_stoich)

    p_rxn = sub.add_parser(
        "rxn-profile",
        help="Run AIMNet2 + PySCF/PCM reaction profile (5-point stepwise or 2-endpoint auto 3pt/5pt).",
    )
    p_rxn.add_argument(
        "--input-dir",
        required=False,
        default=None,
        help="Directory with R.xyz + P.xyz (or reactant.xyz + product.xyz), plus optional Int_tet.xyz / TS*.xyz (not required for --stage dft_single or merge_dft).",
    )
    p_rxn.add_argument("--output-dir", required=True, help="Output directory for XYZs, tables, logs, and SHA-256 manifest")
    p_rxn.add_argument("--spec", choices=list_builtin_specs(), default=None, help="Built-in CHEM 312 specification")
    p_rxn.add_argument("--case-name", type=str, default=None)
    p_rxn.add_argument("--course-id", type=str, default="CHEM312", help="Course identifier for rxn_export_v1/rxn_manifest.json (default: CHEM312).")
    p_rxn.add_argument("--reaction-equation", type=str, default=None)
    p_rxn.add_argument("--expected-formula", type=str, default=None)
    p_rxn.add_argument("--charge", type=int, default=None)
    p_rxn.add_argument("--multiplicity", type=int, default=None)
    p_rxn.add_argument("--solvent", type=str, default="acetonitrile")
    p_rxn.add_argument("--eps", type=float, default=None)
    p_rxn.add_argument("--temp-k", type=float, default=298.15)
    p_rxn.add_argument(
        "--pressure-atm",
        type=_positive_float,
        default=1.0,
        help="Ideal-gas reference pressure in atm for RRHO/qRRHO thermochemistry (must be > 0; default: 1.0).",
    )
    p_rxn.add_argument(
        "--standard-state",
        choices=["auto", "1M_solution", "1atm_gas"],
        default="auto",
        help="Thermochemistry standard state: 'auto' uses '1M_solution' (+1.894 kcal/mol at 298.15 K) for solvated runs and '1atm_gas' for gas phase.",
    )
    p_rxn.add_argument(
        "--reactant-molecularity",
        type=_positive_int,
        default=None,
        help="Explicit reactant molecularity (n_molecules for R; defaults to covalent-graph fragment count).",
    )
    p_rxn.add_argument(
        "--product-molecularity",
        type=_positive_int,
        default=None,
        help="Explicit product molecularity (n_molecules for P; defaults to covalent-graph fragment count).",
    )
    p_rxn.add_argument(
        "--state-molecularity",
        type=str,
        default=None,
        help="Explicit per-state molecularity map as JSON ('{\"R\": 2, \"TS\": 1, \"P\": 1}') or 'R=2,TS=1,P=1'.",
    )
    p_rxn.add_argument(
        "--basis",
        "--dft-basis",
        dest="basis",
        type=str,
        default=None,
        help="PySCF AO basis (defaults to 'def2-tzvppd' for charge < 0 anions and 'def2-tzvpp' for charge >= 0).",
    )
    p_rxn.add_argument(
        "--auto-diffuse-anions",
        action="store_true",
        help="Automatically upgrade non-diffuse basis sets (e.g., def2-tzvpp -> def2-tzvppd) for anionic calculations (charge < 0) with provenance logging.",
    )
    p_rxn.add_argument(
        "--allow-non-diffuse-anion",
        action="store_true",
        help="Explicitly override the anionic diffuse basis gate and run a non-diffuse basis with charge < 0.",
    )
    p_rxn.add_argument(
        "--xc",
        type=str,
        default=DEFAULT_DFT_XC,
        help=(
            "PySCF exchange-correlation functional (default: wb97m_v, Method Matrix v4 wB97M-V). "
            "VV10 functionals (wb97m_v, wb97x_v) automatically enable nonlocal VV10 (mf.nlc='vv10'). "
            "Other Method Matrix v4 options: r2scan (+ --disp d4), b3lypg (+ --disp d3bj)."
        ),
    )
    p_rxn.add_argument(
        "--disp",
        type=str,
        default=DEFAULT_DFT_DISP,
        help=(
            "Grimme dispersion for non-VV10 functionals: none, d3bj, d4, d3zero (default: none). "
            "Guard G7 rejects any Grimme dispersion with wb97m_v/wb97x_v (VV10 double-counting)."
        ),
    )
    p_rxn.add_argument("--solvation-model", choices=["pcm", "ddcosmo", "gas"], default="pcm")
    p_rxn.add_argument("--dft-engine", choices=["cpu", "gpu", "both"], default="cpu")
    p_rxn.add_argument("--grid-level", type=int, default=DEFAULT_DFT_GRID_LEVEL)
    p_rxn.add_argument("--nlc-grid-level", type=int, default=DEFAULT_DFT_NLC_GRID_LEVEL)
    p_rxn.add_argument("--aimnet-model", type=str, default="aimnet2")
    p_rxn.add_argument(
        "--open-shell-aimnet",
        action="store_true",
        help="Explicitly declare that a custom local AIMNet2 checkpoint is open-shell qualified for multiplicity > 1.",
    )
    p_rxn.add_argument("--pathway-mode", choices=["auto", "5pt", "3pt"], default="auto")
    p_rxn.add_argument("--ts-method", choices=["auto", "prfo", "sella"], default="auto")
    p_rxn.add_argument("--ts-max-steps", type=int, default=60)
    p_rxn.add_argument("--neb-images", type=int, default=11)
    p_rxn.add_argument(
        "--min-fmax",
        type=_positive_float,
        default=0.005,
        help="MLFF force convergence tolerance (eV/A) for minima R and Int_tet (default: 0.005).",
    )
    p_rxn.add_argument(
        "--p-fmax",
        type=_positive_float,
        default=0.005,
        help="MLFF force convergence tolerance (eV/A) for product P to prevent soft residual imaginary modes (default: 0.005).",
    )
    p_rxn.add_argument("--ts1-xyz", type=str, default=None, help="Optional path to student-supplied TS1 initial saddle guess XYZ.")
    p_rxn.add_argument("--ts2-xyz", type=str, default=None, help="Optional path to student-supplied TS2 initial saddle guess XYZ.")
    p_rxn.add_argument("--ts-xyz", type=str, default=None, help="Optional path to student-supplied elementary TS initial saddle guess XYZ.")
    p_rxn.add_argument("--skip-min-opt", action="store_true")
    p_rxn.add_argument("--force-neb", action="store_true")
    p_rxn.add_argument("--benchmark-all-cpu", action="store_true")
    p_rxn.add_argument("--gas-phase-ftmw-lock", action="store_true")
    p_rxn.add_argument(
        "--allow-unconverged-dft",
        action="store_true",
        help="Override the MLFF tiered G3 gate so DFT single points still run (stationary_table.md still marks failed saddles honestly).",
    )
    p_rxn.add_argument(
        "--stage",
        choices=["all", "validate", "mlff", "dft", "dft_single", "merge_dft", "assemble"],
        default="all",
    )
    p_rxn.add_argument(
        "--state-name",
        type=str,
        default=None,
        help="Stationary state name for --stage dft_single (e.g., R, TS1, Int_tet, TS2, P, or TS).",
    )
    p_rxn.add_argument(
        "--mlff-dir",
        type=str,
        default=None,
        help="Directory containing mlff_stage.json and mlff_geometries/*.xyz for --stage dft_single / merge_dft.",
    )
    p_rxn.add_argument(
        "--dft-shards-dir",
        type=str,
        default=None,
        help="Directory containing dft_state_<state>.json shard outputs for --stage merge_dft.",
    )
    p_rxn.add_argument(
        "--aimnet-python",
        type=str,
        default=_default_aimnet_python(),
        help="Optional isolated Python executable for AIMNet2 stage (defaults to $COCHEM_AIMNET_PYTHON when set)",
    )
    p_rxn.add_argument("--pyscf-python", type=str, default=None, help="Optional isolated Python executable for PySCF stage")
    p_rxn.set_defaults(func=_cmd_rxn_profile)

    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
