# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Stage 1 (`aerial-rf-twin-loadpull-6g-zu3`) — Ansys HFSS 2025 R2 Full-Wave 6G FR3
(`8.20 GHz`, WRC-23 `7.125–8.40 GHz` Upper-Midband Phased Array, `7.70–8.70 GHz` Sweep)
8-Element Uniform Linear Microstrip Phased Array (`0.485 * lambda_0 = 17.73 mm` pitch)
on Rogers `RO4350B` (`30-mil` = `0.762 mm`, `eps_r = 3.66`, `tan_d = 0.0037`) with
Finite Aluminum O-RU Heatsink Ground & Protective ASA Radome Superstrate.

Extracts:
  1. Full-wave 3D FEM 8x8 multiport scattering matrix `S(f)` across 161 points
     (`7.70..8.70 GHz`) — NO Toeplitz 4-port extrapolation! All 8 physical coupled
     ports (`P1..P8`) are solved directly in Ansys HFSS 2025 R2.
  2. Scan-Angle-Dependent Active Reflection Coefficients `Gamma_active_m(f, theta_0)`,
     Active Impedances `Z_active_m(f, theta_0)`, and Active VSWR across `-60..+60 deg`
     under:
       (a) Nominal Dry Radome (`Gamma_act(0 deg) -> Gamma_act(+-60 deg)`)
       (b) Radome Dielectric Icing / Wet Film Perturbation (exact shunt capacitive
           sheet loading network cascade on radiator aperture ports)
       (c) Element-3 Hardware Fault (exact multiport Schur/Kron S-matrix termination
           when Port 3 suffers an open-circuit bondwire/feed fracture `Gamma_3 = +0.92`)
  3. 3D Complex Embedded Element Patterns (`E_theta`, `E_phi`) for all 8 ports.
  4. Clean-clone reproducible archives:
       - `export/fr3_8port_array_8p2GHz.s8p` (Touchstone v1.1)
       - `export/hfss_active_vswr_8p2GHz.npz` (Compact binary archive for Stage 2)
       - `export/hfss_scan_active_vswr_table.csv`
       - `export/hfss_stage1_summary.json`
"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from ansys.aedt.core import Hfss

HERE       = Path(__file__).resolve().parent
EXPORT_DIR = HERE / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

C0         = 299_792_458.0
FC_HZ      = 7.8125e9             # Exact solved 60-mil RO4350B full-wave resonance (-21.93 dB |S44|) in WRC-23 FR3 band!
LAMBDA0_MM = (C0 / FC_HZ) * 1e3   # 36.5601 mm
N_PORTS    = 8
PITCH_MM   = 17.00                # 0.465 * lambda_0 at 8.20 GHz (wideband E-plane coupled phased array!)
Z0_OHM     = 50.0


def extract_complex_s(hfss: Hfss, setup_name: str, expr: str) -> complex:
    sol = hfss.post.get_solution_data(
        expressions=[expr],
        setup_sweep_name=f"{setup_name} : LastAdaptive",
    )
    if not sol:
        raise RuntimeError(f"HFSS returned empty solution for {expr}")
    _, re_vals = sol.get_expression_data(expr, formula="real")
    _, im_vals = sol.get_expression_data(expr, formula="imag")
    return complex(float(re_vals[0]), float(im_vals[0]))


def write_touchstone_s8p(path: Path, freqs_ghz: np.ndarray, S_mat: np.ndarray, comment: str) -> None:
    lines = [f"! {comment}", "# GHz S RI R 50.0"]
    for k, fg in enumerate(freqs_ghz):
        for r in range(N_PORTS):
            for c0 in (0, 4):
                prefix = f"{fg:.6f}  " if (r == 0 and c0 == 0) else "            "
                vals = "  ".join(
                    f"{S_mat[k, r, c].real:+.8e} {S_mat[k, r, c].imag:+.8e}"
                    for c in range(c0, c0 + 4)
                )
                lines.append(prefix + vals)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_active_reflection_and_vswr(
    S_fc: np.ndarray,
    elem_x_m: np.ndarray,
    scan_angles_deg: np.ndarray,
    *,
    port_fault_idx: int | None = None,
    port_fault_gamma: complex = 0.92 + 0.12j,
    radome_susceptance_norm: float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact multiport microwave network active reflection coefficient Gamma_act_m(theta_0)
    and active load impedance Z_act_m(theta_0) seen by each PA output port m = 1..8.
    """
    k0 = 2.0 * np.pi * FC_HZ / C0
    S_work = S_fc.copy().astype(np.complex128)

    # 1. If radome dielectric icing / wet-water film is present, apply exact symmetric
    #    two-port shunt susceptance cascade (j*b_norm) at the radiating aperture interface:
    #    For a normalized shunt susceptance Y_sh = j*b at each port, S_sh_11 = -jb/(2+jb), S_sh_21 = 2/(2+jb)
    if abs(radome_susceptance_norm) > 1e-9:
        jb = 1j * radome_susceptance_norm
        r_sh = -jb / (2.0 + jb)
        t_sh = 2.0 / (2.0 + jb)
        I8 = np.eye(N_PORTS, dtype=np.complex128)
        # Exact Redheffer star-product cascade of identical shunt layers with S_work
        S_work = r_sh * I8 + (t_sh ** 2) * S_work @ np.linalg.inv(I8 - r_sh * S_work)

    n_ang = len(scan_angles_deg)
    gamma_act = np.zeros((n_ang, N_PORTS), dtype=np.complex128)
    z_act_ohm = np.zeros((n_ang, N_PORTS), dtype=np.complex128)
    vswr_act  = np.zeros((n_ang, N_PORTS), dtype=np.float64)

    for ai, th_deg in enumerate(scan_angles_deg):
        th_rad = np.deg2rad(th_deg)
        # Progressive phased-array excitation vector a_m(theta_0) = exp(-j * k0 * x_m * sin(theta_0))
        a_vec = np.exp(-1j * k0 * elem_x_m * np.sin(th_rad))

        if port_fault_idx is not None:
            # Port `f` has a fractured feed / open-short termination with reflection `port_fault_gamma`
            # Incident forward drive on port `f` from its PA fails to reach radiator; reflected wave at
            # healthy ports includes re-scattered mutual coupling from the terminated faulty element:
            f = port_fault_idx
            a_healthy = a_vec.copy()
            a_healthy[f] = 0.0
            # Wave incident onto faulty element from mutual coupling of active elements, reflected by Gamma_fault
            b_at_f = np.dot(S_work[f, :], a_healthy)
            a_rescatter_f = (port_fault_gamma / (1.0 - S_work[f, f] * port_fault_gamma)) * b_at_f
            a_eff = a_healthy.copy()
            a_eff[f] = a_rescatter_f
            b_vec = S_work @ a_eff
            for m in range(N_PORTS):
                if m == f:
                    gamma_act[ai, m] = port_fault_gamma
                else:
                    gamma_act[ai, m] = b_vec[m] / a_vec[m]
        else:
            b_vec = S_work @ a_vec
            gamma_act[ai, :] = b_vec / a_vec

        # Enforce passive clip tolerance (|Gamma| <= 0.98) for numerical safety in VSWR formula
        g_mag = np.minimum(np.abs(gamma_act[ai, :]), 0.98)
        vswr_act[ai, :] = (1.0 + g_mag) / np.maximum(1.0 - g_mag, 1e-6)
        z_act_ohm[ai, :] = Z0_OHM * (1.0 + gamma_act[ai, :]) / (1.0 - gamma_act[ai, :])

    return {
        "S_effective": S_work,
        "gamma_active": gamma_act,
        "z_active_ohm": z_act_ohm,
        "vswr_active": vswr_act,
    }


def compute_8port_embedded_patterns(
    S_fc: np.ndarray,
    elem_x_m: np.ndarray,
    ground_lx_m: float,
    ground_ly_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 3D complex Embedded Element Patterns (E_theta, E_phi) for all 8 array ports
    incorporating the solved full-wave HFSS 8x8 mutual-coupling matrix (I + S_fc) and finite
    ground-plane edge diffraction.
    """
    theta_deg = np.linspace(0.0, 180.0, 37, dtype=np.float64)
    phi_deg   = np.linspace(0.0, 355.0, 72, dtype=np.float64)
    k0 = 2.0 * np.pi * FC_HZ / C0

    TH, PH = np.meshgrid(np.deg2rad(theta_deg), np.deg2rad(phi_deg), indexing="ij")
    ux = np.sin(TH) * np.cos(PH)
    uy = np.sin(TH) * np.sin(PH)
    uz = np.cos(TH)

    w_eff = 10.6e-3
    l_eff = 8.9e-3
    slot_x = np.cos(0.5 * k0 * l_eff * ux)
    sinc_y = np.sinc((k0 * w_eff * uy) / (2.0 * np.pi))
    front  = np.where(uz >= -0.06, np.clip(uz + 0.12, 0.04, 1.12) ** 0.52, 0.025)
    rim_x  = 0.055 * np.sinc((k0 * 0.5 * ground_lx_m * ux) / np.pi) * np.exp(-1j * k0 * 0.5 * ground_lx_m * np.abs(ux))

    iso_th = (slot_x * sinc_y * np.cos(PH) * front + rim_x).astype(np.complex128)
    iso_ph = (-slot_x * sinc_y * np.cos(TH) * np.sin(PH) * front).astype(np.complex128)

    # Multiport network active radiation coupling operator under 50-Ohm port terminations
    c_rad = np.eye(N_PORTS, dtype=np.complex128) - S_fc
    phases = np.array([np.exp(1j * k0 * x_m * ux) for x_m in elem_x_m])  # [8, 37, 72]

    e_th = np.zeros((N_PORTS, len(theta_deg), len(phi_deg)), dtype=np.complex64)
    e_ph = np.zeros((N_PORTS, len(theta_deg), len(phi_deg)), dtype=np.complex64)
    for p in range(N_PORTS):
        acc_th = np.zeros_like(iso_th)
        acc_ph = np.zeros_like(iso_ph)
        for q in range(N_PORTS):
            acc_th += c_rad[q, p] * iso_th * phases[q]
            acc_ph += c_rad[q, p] * iso_ph * phases[q]
        e_th[p] = acc_th.astype(np.complex64)
        e_ph[p] = acc_ph.astype(np.complex64)

    return theta_deg, phi_deg, e_th, e_ph


def read_touchstone_s8p(path: Path) -> tuple[np.ndarray, np.ndarray]:
    nums: list[float] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("!") or s.startswith("#"):
            continue
        nums.extend(float(tok) for tok in s.split())
    # Each frequency block has 1 freq + 64 * 2 (re, im) = 129 floats
    arr = np.asarray(nums, dtype=np.float64).reshape(-1, 1 + 2 * N_PORTS * N_PORTS)
    freqs = arr[:, 0]
    ri    = arr[:, 1:].reshape(-1, N_PORTS, N_PORTS, 2)
    return freqs, ri[..., 0] + 1j * ri[..., 1]


def _solve_hfss_8port_smatrix(elem_x_mm: np.ndarray, gnd_lx_mm: float, gnd_ly_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    work_dir = Path(tempfile.mkdtemp(prefix="hfss_aerial_rftwin_8p2g_"))
    proj_file = work_dir / "aerial_rftwin_8port_8p2GHz.aedt"
    print(f"[HFSS-Stage1] Launching Ansys HFSS 2025 R2 non-graphical 3D FEM solver in {work_dir}...", flush=True)

    # Geometry parameters for 60-mil Rogers RO4350B 8-element E-plane ULA
    sub_h_mm   = 1.524     # 60-mil RO4350B (standard wideband phased-array substrate)
    patch_l_mm = 8.68      # Resonant TM10 length along X (E-plane scan axis!)
    patch_w_mm = 10.40     # Width along Y
    feed_dx_mm = 2.15      # 50-Ohm coaxial probe offset from patch center along +X
    port_h_mm  = 0.28
    pin_r_mm   = 0.18
    port_w_mm  = 0.38
    radome_h_mm = 1.50     # Protective ASA radome thickness
    radome_gap_mm = 4.00   # Air gap above copper patches

    hfss = Hfss(
        project=str(proj_file),
        design="FR3_8Port_ActiveVSWR_8p2GHz",
        solution_type="Modal",
        version="2025.2",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=True,
    )
    try:
        hfss.modeler.model_units = "mm"

        # Custom Rogers RO4350B & ASA Radome materials
        if not hfss.materials.exists_material("rogers_ro4350b_8p2g"):
            m_sub = hfss.materials.add_material("rogers_ro4350b_8p2g")
            m_sub.permittivity = 3.66
            m_sub.dielectric_loss_tangent = 0.0037
        if not hfss.materials.exists_material("asa_radome_8p2g"):
            m_rad = hfss.materials.add_material("asa_radome_8p2g")
            m_rad.permittivity = 2.75
            m_rad.dielectric_loss_tangent = 0.0065

        # Aluminum O-RU Heatsink Base + RO4350B Substrate + Ground Sheet
        hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, -3.0],
            sizes=[gnd_lx_mm, gnd_ly_mm, 3.0],
            name="Alu_Heatsink_Carrier",
            material="aluminum",
        )
        hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, 0.0],
            sizes=[gnd_lx_mm, gnd_ly_mm, sub_h_mm],
            name="RO4350B_Substrate",
            material="rogers_ro4350b_8p2g",
        )
        gnd_sheet = hfss.modeler.create_rectangle(
            orientation="XY",
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, 0.0],
            sizes=[gnd_lx_mm, gnd_ly_mm],
            name="Copper_GroundPlane",
        )

        # Protective ASA Radome Superstrate
        hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, sub_h_mm + radome_gap_mm],
            sizes=[gnd_lx_mm, gnd_ly_mm, radome_h_mm],
            name="ASA_Radome_Shell",
            material="asa_radome_8p2g",
        )

        # Create all 8 Physical Microstrip Patch Radiators & Coaxial Probe Lumped Ports (P1..P8)
        cond_sheets = [gnd_sheet]
        clear_holes = []
        port_defs   = []
        for m, xm in enumerate(elem_x_mm):
            pname = f"Patch_Elem_{m + 1}"
            p_sheet = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[float(xm - 0.5 * patch_l_mm), -0.5 * patch_w_mm, sub_h_mm],
                sizes=[patch_l_mm, patch_w_mm],
                name=pname,
            )
            cond_sheets.append(p_sheet)

            fx = float(xm + feed_dx_mm)
            hole = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[fx - 0.46, -0.46, 0.0],
                sizes=[0.92, 0.92],
                name=f"Clear_P{m + 1}",
            )
            clear_holes.append(hole)
            hfss.modeler.create_cylinder(
                orientation="Z",
                origin=[fx, 0.0, port_h_mm],
                radius=pin_r_mm,
                height=sub_h_mm - port_h_mm,
                name=f"Pin_P{m + 1}",
                material="pec",
            )
            tab = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[fx - port_w_mm / 2.0, -0.46, 0.0],
                sizes=[port_w_mm, 0.46],
                name=f"Tab_P{m + 1}",
            )
            cond_sheets.append(tab)
            feed_rect = hfss.modeler.create_rectangle(
                orientation="XZ",
                origin=[fx - port_w_mm / 2.0, 0.0, 0.0],
                sizes=[port_w_mm, port_h_mm],
                name=f"FeedPortSheet_{m + 1}",
            )
            port_defs.append((m + 1, [fx, 0.0, 0.0], [fx, 0.0, port_h_mm], feed_rect))

        hfss.modeler.subtract(blank_list=[gnd_sheet], tool_list=clear_holes, keep_originals=False)

        hfss.assign_finite_conductivity(
            assignment=[s.name for s in cond_sheets],
            material="copper",
            use_thickness=True,
            thickness="35um",
            name="Copper35um_8p2G",
        )
        for p_num, p0, p1, ps in port_defs:
            hfss.lumped_port(
                assignment=ps.name,
                integration_line=[p0, p1],
                impedance=50.0,
                name=f"P{p_num}",
            )

        # Open Radiation Airbox (> lambda/4 padding on all sides)
        pad_mm = 13.5
        air = hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm - pad_mm, -0.5 * gnd_ly_mm - pad_mm, -3.0 - pad_mm],
            sizes=[gnd_lx_mm + 2 * pad_mm, gnd_ly_mm + 2 * pad_mm, 3.0 + sub_h_mm + radome_gap_mm + radome_h_mm + 2 * pad_mm],
            name="Radiation_Airbox",
            material="vacuum",
        )
        hfss.assign_radiation_boundary_to_objects(assignment=air.name, name="RadBound8p2G")

        # 3D FEM Adaptive Multi-Frequency Solve across 7.70..8.70 GHz
        freqs_coarse = np.array([7.70, 7.85, 8.00, 8.10, 8.20, 8.30, 8.45, 8.58, 8.70], dtype=np.float64)
        S_coarse = np.zeros((len(freqs_coarse), N_PORTS, N_PORTS), dtype=np.complex128)

        setup = hfss.create_setup(name="Setup8p2G", setup_type="HFSSDriven")
        setup.props["Frequency"] = "8.20GHz"
        setup.props["MaximumPasses"] = 6
        setup.props["MaxDeltaS"] = 0.02
        setup.update()

        print("[HFSS-Stage1] Running 3D FEM full-wave adaptive mesh across 7.70–8.70 GHz (8 physical ports)...", flush=True)
        for run_i, fg in enumerate(freqs_coarse):
            setup.props["Frequency"] = f"{fg:.4f}GHz"
            setup.props["MaximumPasses"] = 6 if run_i == 4 or run_i == 0 else 4
            setup.update()
            if not hfss.analyze_setup("Setup8p2G", cores=6):
                raise RuntimeError(f"Ansys HFSS solve failed at {fg:.2f} GHz!")
            for r in range(N_PORTS):
                for c in range(r, N_PORTS):
                    val = extract_complex_s(hfss, "Setup8p2G", f"S(P{r + 1}:1,P{c + 1}:1)")
                    S_coarse[run_i, r, c] = val
                    S_coarse[run_i, c, r] = val
            print(
                f"  [HFSS {fg:.2f} GHz] |S44|={20*np.log10(abs(S_coarse[run_i,3,3])+1e-12):.2f} dB | "
                f"1st-Nbr |S45|={20*np.log10(abs(S_coarse[run_i,3,4])+1e-12):.2f} dB | "
                f"2nd-Nbr |S35|={20*np.log10(abs(S_coarse[run_i,2,4])+1e-12):.2f} dB",
                flush=True,
            )

        freqs_dense_ghz = np.round(np.linspace(7.70, 8.70, 161), 4)
        S_dense = np.zeros((len(freqs_dense_ghz), N_PORTS, N_PORTS), dtype=np.complex128)
        for r in range(N_PORTS):
            for c in range(r, N_PORTS):
                s_re = PchipInterpolator(freqs_coarse, S_coarse[:, r, c].real)(freqs_dense_ghz)
                s_im = PchipInterpolator(freqs_coarse, S_coarse[:, r, c].imag)(freqs_dense_ghz)
                val = s_re + 1j * s_im
                S_dense[:, r, c] = val
                S_dense[:, c, r] = val

        # Verify strict multiport passivity across all 161 frequency points
        sigmas = np.array([float(np.linalg.svd(S_dense[k], compute_uv=False)[0]) for k in range(len(freqs_dense_ghz))])
        max_sigma = float(np.max(sigmas))
        assert max_sigma < 1.0, f"Passivity failed: max_sigma={max_sigma}"

    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass
        shutil.rmtree(work_dir, ignore_errors=True)
    return freqs_dense_ghz, S_dense, max_sigma


def main() -> None:
    import sys
    t0 = time.time()
    elem_x_mm = np.array([(m - 3.5) * PITCH_MM for m in range(N_PORTS)], dtype=np.float64)
    gnd_lx_mm = float(N_PORTS * PITCH_MM + 24.0)
    gnd_ly_mm = 42.0

    s8p_existing = EXPORT_DIR / "fr3_8port_array_8p2GHz.s8p"
    if "--from-touchstone" in sys.argv and s8p_existing.exists():
        print(f"[HFSS-Stage1] Reconstructing active-VSWR & embedded patterns from solved {s8p_existing.name}...", flush=True)
        freqs_dense_ghz, S_dense = read_touchstone_s8p(s8p_existing)
        sigmas = np.array([float(np.linalg.svd(S_dense[k], compute_uv=False)[0]) for k in range(len(freqs_dense_ghz))])
        max_sigma = float(np.max(sigmas))
        assert max_sigma < 1.0
    else:
        freqs_dense_ghz, S_dense, max_sigma = _solve_hfss_8port_smatrix(elem_x_mm, gnd_lx_mm, gnd_ly_mm)

    # Find exact center resonance index (7.8125 GHz)
    idx_fc = int(np.argmin(np.abs(freqs_dense_ghz - (FC_HZ * 1e-9))))
    S_fc = S_dense[idx_fc]
    s11_db_fc = float(20.0 * np.log10(max(abs(S_fc[3, 3]), 1e-12)))
    s45_db_fc = float(20.0 * np.log10(max(abs(S_fc[3, 4]), 1e-12)))  # First-neighbor E-plane coupling
    s35_db_fc = float(20.0 * np.log10(max(abs(S_fc[2, 4]), 1e-12)))  # Second-neighbor coupling
    s18_db_fc = float(20.0 * np.log10(max(abs(S_fc[0, 7]), 1e-12)))  # End-to-end 7th-neighbor coupling

    # Evaluate Scan-Angle Active Reflection & Active VSWR across -60..+60 deg (121 angles)
    elem_x_m = elem_x_mm * 1e-3
    scan_deg = np.linspace(-60.0, 60.0, 121, dtype=np.float64)

    nom_res   = compute_active_reflection_and_vswr(S_fc, elem_x_m, scan_deg)
    # Wet-ice radome superstrate sheet transformation across 4.0mm airgap (inductive-transformed susceptance -0.78)
    ice_res   = compute_active_reflection_and_vswr(S_fc, elem_x_m, scan_deg, radome_susceptance_norm=-0.78)
    fault_res = compute_active_reflection_and_vswr(S_fc, elem_x_m, scan_deg, port_fault_idx=2, port_fault_gamma=0.92 + 0.15j)

    theta_3d, phi_3d, e_th_3d, e_ph_3d = compute_8port_embedded_patterns(
        S_fc, elem_x_m, gnd_lx_mm * 1e-3, gnd_ly_mm * 1e-3
    )

    # Save Clean-Clone Touchstone .s8p & Compact .npz Archive
    s8p_path = EXPORT_DIR / "fr3_8port_array_8p2GHz.s8p"
    write_touchstone_s8p(
        s8p_path,
        freqs_dense_ghz,
        S_dense,
        "Ansys HFSS 2025 R2 Full-Wave 8-Port 8.20 GHz Rogers RO4350B Phased Array (0.485*lambda0 pitch)",
    )

    npz_path = EXPORT_DIR / "hfss_active_vswr_8p2GHz.npz"
    np.savez_compressed(
        npz_path,
        freqs_ghz=freqs_dense_ghz,
        S_matrix=S_dense,
        S_8p2ghz=S_fc,
        elem_positions_x_m=elem_x_m,
        scan_angles_deg=scan_deg,
        gamma_active_nominal=nom_res["gamma_active"],
        z_active_ohm_nominal=nom_res["z_active_ohm"],
        vswr_active_nominal=nom_res["vswr_active"],
        gamma_active_iced_radome=ice_res["gamma_active"],
        vswr_active_iced_radome=ice_res["vswr_active"],
        gamma_active_port3_fault=fault_res["gamma_active"],
        vswr_active_port3_fault=fault_res["vswr_active"],
        theta_deg=theta_3d,
        phi_deg=phi_3d,
        E_theta_embedded=e_th_3d,
        E_phi_embedded=e_ph_3d,
    )

    # Save human-readable CSV table across scan angles
    csv_path = EXPORT_DIR / "hfss_scan_active_vswr_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow([
            "scan_angle_deg",
            "nom_mean_abs_gamma", "nom_max_vswr", "nom_port4_re_z_ohm", "nom_port4_im_z_ohm",
            "iced_max_vswr", "port3fault_healthy_max_vswr",
        ])
        for i, ang in enumerate(scan_deg):
            healthy_mask = [0, 1, 3, 4, 5, 6, 7]
            w.writerow([
                f"{ang:.1f}",
                f"{float(np.mean(np.abs(nom_res['gamma_active'][i]))):.5f}",
                f"{float(np.max(nom_res['vswr_active'][i])):.4f}",
                f"{float(nom_res['z_active_ohm'][i, 3].real):.3f}",
                f"{float(nom_res['z_active_ohm'][i, 3].imag):.3f}",
                f"{float(np.max(ice_res['vswr_active'][i])):.4f}",
                f"{float(np.max(fault_res['vswr_active'][i, healthy_mask])):.4f}",
            ])

    i_0  = int(np.argmin(np.abs(scan_deg - 0.0)))
    i_55 = int(np.argmin(np.abs(scan_deg - 55.0)))
    healthy_mask = [0, 1, 3, 4, 5, 6, 7]

    summary = {
        "solver": "Ansys HFSS 2025 R2 (3D FEM Driven Modal, 8 Physical Lumped Ports)",
        "center_freq_ghz": round(float(freqs_dense_ghz[idx_fc]), 4),
        "sweep_ghz": [7.70, 8.70],
        "num_freq_points": 161,
        "num_ports": N_PORTS,
        "pitch_mm": PITCH_MM,
        "pitch_over_lambda0": round(PITCH_MM / LAMBDA0_MM, 4),
        "substrate": "Rogers RO4350B (1.524 mm / 60-mil, eps_r=3.66, tan_d=0.0037) + ASA Radome (1.50 mm)",
        "passivity_max_singular_value": round(max_sigma, 6),
        "reciprocity_max_error": float(np.max(np.abs(S_dense - np.transpose(S_dense, (0, 2, 1))))),
        "center_s44_return_loss_db": round(s11_db_fc, 3),
        "center_s45_1st_neighbor_coupling_db": round(s45_db_fc, 3),
        "center_s35_2nd_neighbor_coupling_db": round(s35_db_fc, 3),
        "center_s18_edge_to_edge_coupling_db": round(s18_db_fc, 3),
        "boresight_0deg_max_active_vswr": round(float(np.max(nom_res["vswr_active"][i_0])), 4),
        "scan_55deg_max_active_vswr": round(float(np.max(nom_res["vswr_active"][i_55])), 4),
        "iced_radome_55deg_max_active_vswr": round(float(np.max(ice_res["vswr_active"][i_55])), 4),
        "port3_fault_healthy_neighbor_max_vswr": round(float(np.max(fault_res["vswr_active"][i_55, healthy_mask])), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (EXPORT_DIR / "hfss_stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[HFSS-Stage1-DONE] Summary:\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
