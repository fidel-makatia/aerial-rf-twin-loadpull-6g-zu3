# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
`aerial_rf_twin`: Scan-Impedance Load-Pull Differentiable Phased-Array RF Digital Twin
& Self-Healing Zynq UltraScale+ FPGA (`Q2.13`) Linearizer for NVIDIA Sionna and Aerial (`cuPHY`/`pyAerial`).
"""

from .cuphy_tv_export import export_aerial_cuphy_hdf5_tv, verify_aerial_cuphy_hdf5_tv
from .loadpull_pa import (
    CardiffLoadPullPhasedArrayTwin,
    Measured50OhmGaNBaseline,
    compute_aclr_dbc,
    compute_nmse_db,
    fit_universal_dualwave_dpd24_weights,
    generate_fr3_phase_noise,
)
from .self_healing_fpga_q213 import (
    Q13_ONE,
    SelfHealingHeaderQ213,
    build_dualwave_lp_dvr24_basis_float,
    crc32_int16_le,
    pack_self_heal_dma_frame,
    quantize_q213,
    sim_self_heal_lp_dpd24_q213_bit_exact,
)

__all__ = [
    "CardiffLoadPullPhasedArrayTwin",
    "Measured50OhmGaNBaseline",
    "Q13_ONE",
    "SelfHealingHeaderQ213",
    "build_dualwave_lp_dvr24_basis_float",
    "compute_aclr_dbc",
    "compute_nmse_db",
    "crc32_int16_le",
    "export_aerial_cuphy_hdf5_tv",
    "fit_universal_dualwave_dpd24_weights",
    "generate_fr3_phase_noise",
    "pack_self_heal_dma_frame",
    "quantize_q213",
    "sim_self_heal_lp_dpd24_q213_bit_exact",
    "verify_aerial_cuphy_hdf5_tv",
]
__version__ = "1.0.0"
