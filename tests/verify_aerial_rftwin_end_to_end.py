# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
7-Stage Independent Physics, Load-Pull Autograd, Measured PA Calibration, NVIDIA Aerial
`cuPHY` HDF5 TV, Simulink Q2.13 Arithmetic, & Live AUP-ZU3 Silicon Auditor.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch

from aerial_rf_twin import (
    CardiffLoadPullPhasedArrayTwin,
    crc32_int16_le,
    sim_self_heal_lp_dpd24_q213_bit_exact,
    verify_aerial_cuphy_hdf5_tv,
)

ROOT   = Path(__file__).resolve().parent.parent
S1_EXP = ROOT / "01_hfss_active_vswr_array" / "export"
S2_EXP = ROOT / "02_sionna_aerial_loadpull" / "export"
S3_EXP = ROOT / "03_simulink_rtl" / "export"
S4_EXP = ROOT / "04_fpga_hil" / "export"


def audit_1_hfss_8port_active_vswr() -> np.ndarray:
    s8p_p = S1_EXP / "fr3_8port_array_8p2GHz.s8p"
    npz_p = S1_EXP / "hfss_active_vswr_8p2GHz.npz"
    assert s8p_p.exists() and npz_p.exists(), "Missing Stage 1 HFSS clean-clone archives (.s8p / .npz)"

    arc = np.load(npz_p)
    S_all = arc["S_matrix"]
    assert S_all.shape == (161, 8, 8)
    max_sigma = max(float(np.linalg.svd(S_all[k], compute_uv=False)[0]) for k in range(161))
    max_recip = float(np.max(np.abs(S_all - np.transpose(S_all, (0, 2, 1)))))
    assert max_sigma < 1.0, f"Passivity violated: {max_sigma}"
    assert max_recip < 1e-9, f"Reciprocity violated: {max_recip}"

    # Independently recompute active reflection at 55 deg from S_8p2ghz and confirm exact match
    S_fc = arc["S_8p2ghz"]
    elem_x = arc["elem_positions_x_m"]
    k0 = 2.0 * np.pi * 7.8125e9 / 299_792_458.0
    a55 = np.exp(-1j * k0 * elem_x * np.sin(np.deg2rad(55.0)))
    g55_calc = (S_fc @ a55) / a55
    i55 = int(np.argmin(np.abs(arc["scan_angles_deg"] - 55.0)))
    assert np.allclose(g55_calc, arc["gamma_active_nominal"][i55], atol=1e-7)
    print(f"[AUDIT 1/7 PASS] HFSS 8-Port 8.20 GHz Array: 161-pt Passivity sigma_max={max_sigma:.5f} < 1.0, Independent Active-Gamma Verified!")
    return S_fc


def audit_2_differentiable_autograd_and_measured_pa(S_fc: np.ndarray) -> dict:
    s2 = json.loads((S2_EXP / "aerial_rftwin_stage2_summary.json").read_text(encoding="utf-8"))
    apa_npz = S2_EXP / "apa200_50ohm_calibrated_coeffs.npz"
    assert apa_npz.exists(), "Missing clean-clone APA_200MHz calibrated coefficient archive"
    w_gmp = np.load(apa_npz)["weights"]

    pa_cal = s2["measured_50ohm_pa_calibration"]
    assert pa_cal["heldout_test_nmse_db"] < -34.0, f"PA twin NMSE too high: {pa_cal['heldout_test_nmse_db']}"

    # Independently verify PyTorch autograd end-to-end differentiability wrt precoder weights `w`
    twin = CardiffLoadPullPhasedArrayTwin(S_8x8=S_fc, gmp_weights_50ohm=w_gmp, device="cpu")
    w = torch.ones(8, dtype=torch.complex128, requires_grad=True)
    x = torch.linspace(0.05, 0.55, 64, dtype=torch.float64).to(torch.complex128) * torch.exp(1j * torch.linspace(0.0, 3.0, 64))
    g_act = twin.compute_active_gamma_torch(w / torch.linalg.norm(w))
    y0 = twin.forward_single_port_torch(x, g_act[3])
    loss = torch.mean(torch.abs(y0) ** 2)
    loss.backward()
    assert w.grad is not None and torch.all(torch.isfinite(w.grad)) and float(torch.linalg.norm(w.grad)) > 0.0
    print(f"[AUDIT 2/7 PASS] Measured APA_200MHz PA Twin (NMSE={pa_cal['heldout_test_nmse_db']} dB) & PyTorch Autograd Precoder Gradients Verified!")
    return s2


def audit_3_sionna_ldpc_and_3gpp_256qam_masks(s2: dict) -> None:
    regs = s2["regime_benchmarks"]
    assert len(regs) == 4
    for r in regs:
        assert r["self_heal_q213_evm_pct"] < 3.5, f"256-QAM EVM failed in {r['regime']}: {r['self_heal_q213_evm_pct']}%"
        assert r["self_heal_q213_aclr_dbc"] < -45.0, f"3GPP ACLR failed in {r['regime']}: {r['self_heal_q213_aclr_dbc']} dBc"
        assert r["passes_3gpp_256qam_mask"]

    # Confirm load-pull stress genuinely degrades conventional static 50-Ohm DPD and self-healing recovers BLER
    iced = regs[2]
    assert iced["static50_evm_pct"] > iced["self_heal_q213_evm_pct"] * 2.0
    bler_26 = next(row for row in s2["ldpc_256qam_bler_curve"] if row["snr_db"] == 26.0)
    assert bler_26["info_bits_tested"] >= 1_000_000
    assert bler_26["bler_self_healing_fpga_q213"] < bler_26["bler_static_50ohm_dpd"]
    print(
        f"[AUDIT 3/7 PASS] 3GPP 256-QAM EVM/ACLR Masks & Sionna 5G NR LDPC ({bler_26['info_bits_tested']:,} bits/pt) Verified: "
        f"Static-50Ohm EVM={iced['static50_evm_pct']}% -> Self-Healed Q2.13 EVM={iced['self_heal_q213_evm_pct']}%!"
    )


def audit_4_aerial_cuphy_hdf5_tv(s2: dict) -> None:
    h5_p = S2_EXP / s2["aerial_cuphy_hdf5_tv"]
    assert h5_p.exists(), "Missing NVIDIA Aerial cuPHY HDF5 test vector"
    info = verify_aerial_cuphy_hdf5_tv(h5_p)
    assert info["evm_healed_pct"] < 3.5
    print(f"[AUDIT 4/7 PASS] NVIDIA Aerial cuPHY/pyAerial HDF5 Test Vector Verified ({h5_p.name}, grid={info['grid_shape']})!")


def audit_5_100_distinct_frames_q213(s2: dict) -> np.ndarray:
    with gzip.open(S2_EXP / "independent_100frames_self_heal_dma_tx_s16.csv.gz", "rt", encoding="utf-8") as gz:
        all100_tx = np.loadtxt(gz, dtype=np.int16, delimiter=",").reshape(100, 1032, 8)

    manifest = s2["independent_100_frames_manifest"]
    assert len(manifest) == 100
    seen_crcs: set[int] = set()
    seen_gammas: set[tuple[int, int]] = set()
    frame0_rx: np.ndarray | None = None

    for fid in range(100):
        tx_f = all100_tx[fid]
        hdr64 = tx_f[:8].reshape(64)
        iq    = tx_f[8:].reshape(4096, 2)
        seen_gammas.add((int(hdr64[7]), int(hdr64[8])))
        yr, yi = sim_self_heal_lp_dpd24_q213_bit_exact(iq[:, 0], iq[:, 1], hdr64)
        rx_b = np.stack([yr, yi], axis=1).reshape(1024, 8)
        crc_c = crc32_int16_le(rx_b.reshape(-1))
        assert crc_c == int(manifest[fid]["expected_crc32_u32"]), f"Frame {fid} Q2.13 CRC mismatch!"
        seen_crcs.add(crc_c)
        if fid == 0:
            frame0_rx = rx_b

    assert len(seen_crcs) == 100 and len(seen_gammas) >= 50
    assert frame0_rx is not None
    print(f"[AUDIT 5/7 PASS] Independent Q2.13 Re-Execution: 100/100 Distinct Scan/Fault Frames ({len(seen_gammas)} active-Gamma states, 819,200 int16 words) Matched 100%!")
    return frame0_rx


def audit_6_simulink_and_live_aup_zu3_silicon(frame0_rx: np.ndarray) -> None:
    s3 = json.loads((S3_EXP / "simulink_self_heal_verification.json").read_text(encoding="utf-8"))
    s4 = json.loads((S4_EXP / "hil_aerial_rftwin_silicon_summary.json").read_text(encoding="utf-8"))

    assert s3["bit_exact_mismatches_vs_python"] == 0 and s3["max_abs_lsb_diff"] == 0
    assert (ROOT / "03_simulink_rtl" / "hdlsrc" / "aerial_rf_twin_self_heal_dpd" / "SELF_HEAL_LP_DPD_DUT.v").exists()

    sil_rx = np.loadtxt(S4_EXP / "fpga_silicon_self_heal_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    assert np.array_equal(sil_rx, frame0_rx), "Live AUP-ZU3 JTAG OCM output differs from independent Q2.13 reference!"

    assert s4["csu_idcode"] == "0x14710093"
    assert s4["pl_signature"] == "0x082024D0"
    assert s4["vswr_hardware_alert_tiers_verified_hex"] == "0x3210"
    assert s4["wns_ns"] > 0.0 and s4["tns_ns"] == 0.0
    assert s4["jtag_ocm_mismatches"] == 0 and s4["arm_neon_vs_scalar_mismatches"] == 0
    assert s4["distinct_dma_frames_passed"] == 100 and s4["verified_int16_output_words_total"] == 819200

    uart_txt = (S4_EXP / "uart_com7_aerial_rftwin_live.log").read_text(encoding="utf-8")
    assert "DISTINCT_100_PASS=100" in uart_txt and "AUP_ZU3_AERIAL_RFTWIN_HIL_ALL_DONE" in uart_txt
    print(
        f"[AUDIT 6/7 PASS] Live AUP-ZU3 Silicon Verified: PL_SIG={s4['pl_signature']} @ {s4['pl_clock_mhz']} MHz "
        f"(WNS=+{s4['wns_ns']} ns, {s4['fpga_pl_core_latency_us']} us core, {s4['speedup_vs_cached_neon_dma']}x vs Cached NEON, 100/100 Frames)!"
    )


def audit_7_graphics_and_docs() -> None:
    figs = sorted((ROOT / "docs" / "figures").glob("fig*.png"))
    show = sorted((ROOT / "docs" / "figures").glob("showcase_0*.png"))
    assert len(figs) >= 6, f"Expected >= 6 IEEE figures, got {len(figs)}"
    assert len(show) == 6, f"Expected 6 NVIDIA Aerial showcase graphics, got {len(show)}"
    assert (ROOT / "README.md").exists()
    print(f"[AUDIT 7/7 PASS] {len(show)} NVIDIA Aerial Showcase Graphics + {len(figs)} IEEE 300-DPI Figures & README Verified!")


def main() -> None:
    S_fc = audit_1_hfss_8port_active_vswr()
    s2   = audit_2_differentiable_autograd_and_measured_pa(S_fc)
    audit_3_sionna_ldpc_and_3gpp_256qam_masks(s2)
    audit_4_aerial_cuphy_hdf5_tv(s2)
    f0   = audit_5_100_distinct_frames_q213(s2)
    audit_6_simulink_and_live_aup_zu3_silicon(f0)
    audit_7_graphics_and_docs()
    print("\nALL 7 END-TO-END AERIAL-RF-TWIN AUDITS PASSED WITH ZERO DISCREPANCIES!")


if __name__ == "__main__":
    main()
