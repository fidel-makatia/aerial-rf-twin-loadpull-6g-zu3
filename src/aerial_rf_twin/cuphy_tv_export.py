# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
NVIDIA Aerial (`aerial-cuda-accelerated-ran` / `pyAerial` `cuPHY`) Compatible HDF5 Test-Vector
Exporter & Validator (`export_aerial_cuphy_hdf5_tv`).

Generates standard IEEE-754 / `cuPHY`-schema `.h5` test vectors storing:
  - `X_tf_fp32` (`[N_ports, N_sym, N_sc, 2]` transmitted 5G/6G resource grid)
  - `Y_tf_impaired_fp32` & `Y_tf_self_healed_fp32` (received resource grids through Sionna RT + Load-Pull Twin)
  - `H_est_fp32` (ray-traced MIMO-OFDM channel transfer tensor)
  - `Gamma_active_ports_c64` (`[8]` solved HFSS active reflection coefficients at target scan angle)
  - `PDSCH_cfg` attributes (`fc_hz`, `scs_hz`, `modulation_order=8` for `256-QAM`, `code_rate`, `tb_crc_pass`)
"""

from __future__ import annotations

from pathlib import Path
import h5py
import numpy as np


def export_aerial_cuphy_hdf5_tv(
    out_h5_path: Path,
    *,
    x_tf: np.ndarray,
    y_tf_static_dpd: np.ndarray,
    y_tf_self_healed: np.ndarray,
    h_channel: np.ndarray,
    gamma_active_ports: np.ndarray,
    scan_angle_deg: float,
    evm_static_pct: float,
    evm_healed_pct: float,
    bler_static: float,
    bler_healed: float,
) -> Path:
    out_h5_path = Path(out_h5_path)
    out_h5_path.parent.mkdir(parents=True, exist_ok=True)

    def _to_ri_f32(c_arr: np.ndarray) -> np.ndarray:
        c = np.asarray(c_arr, dtype=np.complex64)
        return np.stack([c.real, c.imag], axis=-1).astype(np.float32)

    with h5py.File(out_h5_path, "w") as hf:
        hf.attrs["schema"] = "NVIDIA_Aerial_cuPHY_pyAerial_Compatible_TV_v1"
        hf.attrs["carrier_freq_hz"] = 7.8125e9
        hf.attrs["subcarrier_spacing_hz"] = 60_000
        hf.attrs["fft_size"] = 4096
        hf.attrs["modulation"] = "256-QAM (MCS-27, Qm=8)"
        hf.attrs["scan_angle_deg"] = float(scan_angle_deg)
        hf.attrs["evm_static_50ohm_dpd_pct"] = float(evm_static_pct)
        hf.attrs["evm_self_healed_fpga_q213_pct"] = float(evm_healed_pct)
        hf.attrs["ldpc_bler_static_50ohm_dpd"] = float(bler_static)
        hf.attrs["ldpc_bler_self_healed_fpga_q213"] = float(bler_healed)

        hf.create_dataset("X_tf_ri_fp32", data=_to_ri_f32(x_tf), compression="gzip")
        hf.create_dataset("Y_tf_static50_dpd_ri_fp32", data=_to_ri_f32(y_tf_static_dpd), compression="gzip")
        hf.create_dataset("Y_tf_self_healed_q213_ri_fp32", data=_to_ri_f32(y_tf_self_healed), compression="gzip")
        hf.create_dataset("H_est_ri_fp32", data=_to_ri_f32(h_channel), compression="gzip")
        hf.create_dataset("Gamma_active_ports_ri_fp32", data=_to_ri_f32(gamma_active_ports), compression="gzip")

    return out_h5_path


def verify_aerial_cuphy_hdf5_tv(h5_path: Path) -> dict:
    with h5py.File(h5_path, "r") as hf:
        assert hf.attrs["schema"] == "NVIDIA_Aerial_cuPHY_pyAerial_Compatible_TV_v1"
        x = hf["X_tf_ri_fp32"][:]
        y_stat = hf["Y_tf_static50_dpd_ri_fp32"][:]
        y_heal = hf["Y_tf_self_healed_q213_ri_fp32"][:]
        g = hf["Gamma_active_ports_ri_fp32"][:]
        assert x.shape == y_stat.shape == y_heal.shape
        assert g.shape == (8, 2) and np.all(np.isfinite(y_heal))
        return {
            "scan_angle_deg": float(hf.attrs["scan_angle_deg"]),
            "grid_shape": list(x.shape),
            "evm_static_pct": float(hf.attrs["evm_static_50ohm_dpd_pct"]),
            "evm_healed_pct": float(hf.attrs["evm_self_healed_fpga_q213_pct"]),
        }
