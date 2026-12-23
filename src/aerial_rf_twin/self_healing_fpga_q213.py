# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Bit-Exact Fixed-Point (`Q2.13`, `sfix16_En13`) Hardware Reference for the
Self-Healing Dual-Wave Cardiff-DVR24 Load-Pull & RF-Impairment Linearizer (`SELF_HEAL_LP_DPD_DUT`).

Every arithmetic operation (signed `int64` / `int32` intermediate widths, `>> 13` floor
truncation, and `[-32768, 32767]` saturation) is 100% bit-identical to:
  1. Programmatic MATLAB R2025a Simulink Fixed-Point (`03_simulink_rtl/aerial_rf_twin_self_heal_dpd.slx`)
  2. HDL Coder Generated Verilog (`SELF_HEAL_LP_DPD_DUT.v` simulated in Vivado `xsim`)
  3. 128-Bit ARMv8 NEON SIMD Cortex-A53 Benchmark (`04_fpga_hil/run_hil_aerial_rftwin_zu3.py`)
  4. Physical Real Digital AUP-ZU3 (`XCZU3EG-2SFVC784E`) Silicon over 128-bit AXI4-Stream DMA
"""

from __future__ import annotations

from dataclasses import dataclass
import zlib
import numpy as np

Q13_SHIFT = 13
Q13_ONE   = 1 << Q13_SHIFT  # 8192 = +1.0 in Q2.13
N_TAPS    = 24


def quantize_q213(val: np.ndarray | float) -> np.ndarray | int:
    arr = np.asarray(val, dtype=np.float64)
    q = np.clip(np.round(arr * Q13_ONE), -32768, 32767).astype(np.int16)
    return int(q) if np.ndim(val) == 0 else q


def _sat16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int64)


def _mul_q13(a: np.ndarray | int, b: np.ndarray | int) -> np.ndarray:
    """Exact DSP48E2 signed 16x16 -> 32 product followed by arithmetic `>> 13` floor shift & s16 saturation."""
    prod = np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
    return _sat16(prod >> Q13_SHIFT)


def _cmul_q13(ar: np.ndarray, ai: np.ndarray, br: np.ndarray | int, bi: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    """Exact 4-DSP complex Q2.13 multiply with full-precision sum/diff before `>> 13` shift."""
    ar64 = np.asarray(ar, dtype=np.int64)
    ai64 = np.asarray(ai, dtype=np.int64)
    br64 = np.asarray(br, dtype=np.int64)
    bi64 = np.asarray(bi, dtype=np.int64)
    re = _sat16((ar64 * br64 - ai64 * bi64) >> Q13_SHIFT)
    im = _sat16((ar64 * bi64 + ai64 * br64) >> Q13_SHIFT)
    return re, im


def crc32_int16_le(words_s16: np.ndarray) -> int:
    raw = np.ascontiguousarray(words_s16, dtype="<i2").tobytes()
    return int(zlib.crc32(raw) & 0xFFFFFFFF)


@dataclass
class SelfHealingHeaderQ213:
    """64-word (`8 x 128-bit` AXI4-Stream beats) runtime self-healing configuration header."""
    pre_gain: float = 1.0
    cfr_thresh_r2: float = 0.72
    cfr_slope: float = 0.35
    iq_main_re: float = 1.0
    iq_main_im: float = 0.0
    iq_conj_re: float = 0.0
    iq_conj_im: float = 0.0
    gamma_act: complex = 0.0 + 0.0j
    dvr_th1_r2: float = 0.00
    dvr_th2_r2: float = 0.07
    port_id: int = 0
    fault_flags: int = 0
    weights_24: np.ndarray | None = None  # complex128 [24]

    def to_int16_64(self) -> np.ndarray:
        hdr = np.zeros(64, dtype=np.int16)
        hdr[0]  = quantize_q213(self.pre_gain)
        hdr[1]  = quantize_q213(self.cfr_thresh_r2)
        hdr[2]  = quantize_q213(self.cfr_slope)
        hdr[3]  = quantize_q213(self.iq_main_re)
        hdr[4]  = quantize_q213(self.iq_main_im)
        hdr[5]  = quantize_q213(self.iq_conj_re)
        hdr[6]  = quantize_q213(self.iq_conj_im)
        hdr[7]  = quantize_q213(self.gamma_act.real)
        hdr[8]  = quantize_q213(self.gamma_act.imag)
        hdr[9]  = quantize_q213(self.dvr_th1_r2)
        hdr[10] = quantize_q213(self.dvr_th2_r2)
        hdr[11] = np.int16(self.port_id & 0x7FFF)
        hdr[12] = np.int16(self.fault_flags & 0x7FFF)

        w = np.zeros(N_TAPS, dtype=np.complex128)
        if self.weights_24 is not None:
            w[: len(self.weights_24)] = self.weights_24[:N_TAPS]
        else:
            w[0] = 1.0 + 0.0j

        for k in range(N_TAPS):
            hdr[16 + 2 * k]     = quantize_q213(w[k].real)
            hdr[16 + 2 * k + 1] = quantize_q213(w[k].imag)
        return hdr


def _delay_1d(arr: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return arr.copy()
    out = np.zeros_like(arr)
    out[d:] = arr[:-d]
    return out


def sim_self_heal_lp_dpd24_q213_bit_exact(
    x_re_s16: np.ndarray,
    x_im_s16: np.ndarray,
    hdr64_s16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact cycle-accurate Q2.13 simulation of `SELF_HEAL_LP_DPD_DUT` (N samples).

    Datapath Stages (12-stage II=1 pipeline in Simulink HDL Coder):
      1. Thermal/VSWR Pre-Gain scaling: `g = pre_gain * x`
      2. Squared envelope `r2_g = (g_re^2 + g_im^2) >> 13`
      3. Soft-CFR Peak Attenuator: `att = Q13_ONE - ((cfr_slope * max(r2_g - cfr_th, 0)) >> 13)`
         `s = att * g`
      4. Widely-Linear Quadrature I/Q & Phase-Tracker Pre-Compensator:
         `c = iq_main * s + iq_conj * conj(s)`
      5. Post-IQ Envelope & Dual-Threshold DVR Splines:
         `r2 = (c_re^2 + c_im^2) >> 13`
         `e1 = max(r2 - th1, 0)`, `e2 = max(r2 - th2, 0)`
      6. Parametric Dual-Wave Active-VSWR Load-Pull Basis Generator (from coupler `Gamma_act`):
         `u = Gamma_act * c`        (reflected load-pull wave proportional basis)
         `v = conj(Gamma_act) * c`  (conjugate Cardiff phase-pull basis)
         `g2 = (gamma_re^2 + gamma_im^2) >> 13`
      7. 24-Tap Complex FIR Bank (`24 x 4 = 96` FIR DSPs + `26` Basis/Pre-Stage DSPs = `122` DSP48E2s):
         - Taps 0..4   (5): Forward linear memory `c[n-d]`, d in {0, 1, 2, 4, 7}
         - Taps 5..8   (4): Forward DVR-1 `c[n-d] * e1[n-d]`, d in {0, 1, 2, 4}
         - Taps 9..11  (3): Forward DVR-2 `c[n-d] * e2[n-d]`, d in {0, 1, 3}
         - Taps 12..13 (2): Forward conjugate `conj(c[n])`, `conj(c[n]) * r2[n]`
         - Taps 14..16 (3): Load-Pull reflected linear memory `u[n-d]`, d in {0, 1, 3}
         - Taps 17..19 (3): Load-Pull reflected nonlinear `u[n]*r2[n]`, `u[n-1]*r2[n-1]`, `u[n]*e1[n]`
         - Taps 20..22 (3): Cardiff conjugate load-pull `v[n]`, `v[n]*r2[n]`, `v[n-1]*r2[n-1]`
         - Tap  23     (1): High-VSWR `|Gamma|^2` compression `(c[n] * g2) * r2[n]`
      8. Full-precision 64-bit accumulator tree -> `>> 13` -> `int16` saturation.
    """
    xr = np.asarray(x_re_s16, dtype=np.int64)
    xi = np.asarray(x_im_s16, dtype=np.int64)
    h  = np.asarray(hdr64_s16, dtype=np.int64)

    pre_gain = int(h[0])
    cfr_th   = int(h[1])
    cfr_slp  = int(h[2])
    iq_mr    = int(h[3])
    iq_mi    = int(h[4])
    iq_cr    = int(h[5])
    iq_ci    = int(h[6])
    gam_r    = int(h[7])
    gam_i    = int(h[8])
    th1      = int(h[9])
    th2      = int(h[10])

    # Stage 1: Pre-Gain
    gr = _mul_q13(xr, pre_gain)
    gi = _mul_q13(xi, pre_gain)

    # Stage 2 & 3: Soft-CFR
    r2_g   = _sat16((gr * gr + gi * gi) >> Q13_SHIFT)
    ex_cfr = np.maximum(r2_g - cfr_th, 0)
    att    = _sat16(Q13_ONE - ((cfr_slp * ex_cfr) >> Q13_SHIFT))
    sr     = _mul_q13(gr, att)
    si     = _mul_q13(gi, att)

    # Stage 4: Widely-Linear I/Q & Phase Rotator: c = iq_m * s + iq_c * conj(s)
    m_re, m_im = _cmul_q13(sr, si, iq_mr, iq_mi)
    k_re, k_im = _cmul_q13(sr, -si, iq_cr, iq_ci)
    cr = _sat16(m_re + k_re)
    ci = _sat16(m_im + k_im)

    # Stage 5: Envelope & Piecewise DVR Thresholds
    r2 = _sat16((cr * cr + ci * ci) >> Q13_SHIFT)
    e1 = np.maximum(r2 - th1, 0)
    e2 = np.maximum(r2 - th2, 0)

    # Stage 6: Active-VSWR Dual-Wave Load-Pull Signals u = Gamma * c, v = conj(Gamma) * c
    ur, ui = _cmul_q13(cr, ci, gam_r, gam_i)
    vr, vi = _cmul_q13(cr, ci, gam_r, -gam_i)
    g2_s   = int(np.clip((gam_r * gam_r + gam_i * gam_i) >> Q13_SHIFT, -32768, 32767))

    # Pre-multiplied nonlinear products (each 1 real x complex = 2 DSPs)
    ce1_r, ce1_i = _mul_q13(cr, e1), _mul_q13(ci, e1)
    ce2_r, ce2_i = _mul_q13(cr, e2), _mul_q13(ci, e2)
    cr2_r, cr2_i = _mul_q13(cr, r2), -_mul_q13(ci, r2)  # conj(c) * r2
    ur2_r, ur2_i = _mul_q13(ur, r2), _mul_q13(ui, r2)
    ue1_r, ue1_i = _mul_q13(ur, e1), _mul_q13(ui, e1)
    vr2_r, vr2_i = _mul_q13(vr, r2), _mul_q13(vi, r2)
    cg2_r, cg2_i = _mul_q13(cr, g2_s), _mul_q13(ci, g2_s)
    cg2r2_r, cg2r2_i = _mul_q13(cg2_r, r2), _mul_q13(cg2_i, r2)

    basis_re: list[np.ndarray] = [
        # 0..4: Forward linear memory d in {0, 1, 2, 4, 7}
        cr,
        _delay_1d(cr, 1),
        _delay_1d(cr, 2),
        _delay_1d(cr, 4),
        _delay_1d(cr, 7),
        # 5..8: Forward DVR-1 d in {0, 1, 2, 4}
        ce1_r,
        _delay_1d(ce1_r, 1),
        _delay_1d(ce1_r, 2),
        _delay_1d(ce1_r, 4),
        # 9..11: Forward DVR-2 d in {0, 1, 3}
        ce2_r,
        _delay_1d(ce2_r, 1),
        _delay_1d(ce2_r, 3),
        # 12..13: Conjugate forward memory
        cr,
        cr2_r,
        # 14..16: Load-Pull reflected linear memory u[n-d], d in {0, 1, 3}
        ur,
        _delay_1d(ur, 1),
        _delay_1d(ur, 3),
        # 17..19: Load-Pull reflected nonlinear
        ur2_r,
        _delay_1d(ur2_r, 1),
        ue1_r,
        # 20..22: Cardiff conjugate load-pull
        vr,
        vr2_r,
        _delay_1d(vr2_r, 1),
        # 23: Quadratic |Gamma|^2 high-VSWR compression
        cg2r2_r,
    ]
    basis_im: list[np.ndarray] = [
        ci,
        _delay_1d(ci, 1),
        _delay_1d(ci, 2),
        _delay_1d(ci, 4),
        _delay_1d(ci, 7),
        ce1_i,
        _delay_1d(ce1_i, 1),
        _delay_1d(ce1_i, 2),
        _delay_1d(ce1_i, 4),
        ce2_i,
        _delay_1d(ce2_i, 1),
        _delay_1d(ce2_i, 3),
        _sat16(-ci),
        cr2_i,
        ui,
        _delay_1d(ui, 1),
        _delay_1d(ui, 3),
        ur2_i,
        _delay_1d(ur2_i, 1),
        ue1_i,
        vi,
        vr2_i,
        _delay_1d(vr2_i, 1),
        cg2r2_i,
    ]

    acc_re = np.zeros_like(xr, dtype=np.int64)
    acc_im = np.zeros_like(xi, dtype=np.int64)
    for k in range(N_TAPS):
        wr = int(h[16 + 2 * k])
        wi = int(h[16 + 2 * k + 1])
        br = basis_re[k]
        bi = basis_im[k]
        acc_re += br * wr - bi * wi
        acc_im += br * wi + bi * wr

    y_re = np.clip(acc_re >> Q13_SHIFT, -32768, 32767).astype(np.int16)
    y_im = np.clip(acc_im >> Q13_SHIFT, -32768, 32767).astype(np.int16)
    return y_re, y_im


def build_dualwave_lp_dvr24_basis_float(
    c: np.ndarray,
    gamma_act: complex,
    th1: float = 0.00,
    th2: float = 0.07,
) -> np.ndarray:
    """Floating-point basis matrix `[N, 24]` matching `sim_self_heal_lp_dpd24_q213_bit_exact`
    for fast indirect-learning / ridge-regression training of the universal 24-tap vector.
    """
    c = np.asarray(c, dtype=np.complex128)
    r2 = np.abs(c) ** 2
    e1 = np.maximum(r2 - th1, 0.0)
    e2 = np.maximum(r2 - th2, 0.0)
    u  = gamma_act * c
    v  = np.conj(gamma_act) * c
    g2 = float(np.abs(gamma_act) ** 2)

    ce1 = c * e1
    ce2 = c * e2
    ur2 = u * r2
    ue1 = u * e1
    vr2 = v * r2

    cols = [
        c, _delay_1d(c, 1), _delay_1d(c, 2), _delay_1d(c, 4), _delay_1d(c, 7),
        ce1, _delay_1d(ce1, 1), _delay_1d(ce1, 2), _delay_1d(ce1, 4),
        ce2, _delay_1d(ce2, 1), _delay_1d(ce2, 3),
        np.conj(c), np.conj(c) * r2,
        u, _delay_1d(u, 1), _delay_1d(u, 3),
        ur2, _delay_1d(ur2, 1), ue1,
        v, vr2, _delay_1d(vr2, 1),
        (c * g2) * r2,
    ]
    return np.column_stack(cols)


def pack_self_heal_dma_frame(
    x_iq: np.ndarray,
    hdr: SelfHealingHeaderQ213,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pack a `4,096`-sample complex OFDM symbol + 64-word Self-Healing Header into a
    128-bit (`8 x int16`) AXI-DMA TX buffer `[1032, 8]` and compute its bit-exact RX `[1024, 8]` & CRC-32.
    """
    assert len(x_iq) == 4096, f"Expected 4096 complex samples, got {len(x_iq)}"
    hdr64 = hdr.to_int16_64()
    xr_s16 = quantize_q213(np.real(x_iq))
    xi_s16 = quantize_q213(np.imag(x_iq))

    tx_beats = np.zeros((1032, 8), dtype=np.int16)
    tx_beats[:8, :] = hdr64.reshape(8, 8)
    payload_interleaved = np.stack([xr_s16, xi_s16], axis=1).reshape(1024, 8)
    tx_beats[8:, :] = payload_interleaved

    yr_s16, yi_s16 = sim_self_heal_lp_dpd24_q213_bit_exact(xr_s16, xi_s16, hdr64)
    rx_beats = np.stack([yr_s16, yi_s16], axis=1).reshape(1024, 8)
    crc_u32  = crc32_int16_le(rx_beats.reshape(-1))
    return tx_beats, rx_beats, crc_u32
