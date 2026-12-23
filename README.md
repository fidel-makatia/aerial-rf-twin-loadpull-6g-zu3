# Aerial-RF-Twin (`aerial_rf_twin`): Differentiable Phased-Array Active-VSWR Load-Pull Digital Twin & Sub-Microsecond Self-Healing Zynq UltraScale+ FPGA Linearizer

![Aerial-RF-Twin 3D Blender Cycles CAD Flagship Cover](docs/figures/showcase_01_flagship_cover_1080p.png)

[![NVIDIA Sionna 2.2.1](https://img.shields.io/badge/NVIDIA_Sionna-2.2.1_PyTorch_CUDA-76B900?logo=nvidia)](https://github.com/NVlabs/sionna)
[![NVIDIA Aerial cuPHY TV](https://img.shields.io/badge/NVIDIA_Aerial-cuPHY_HDF5_TV_Verified-76B900?logo=nvidia)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
[![Ansys HFSS 2025 R2](https://img.shields.io/badge/Ansys_HFSS_2025_R2-8--Port_7.81_GHz_3D_FEM-FFB703)](01_hfss_active_vswr_array/)
[![Simulink HDL Coder](https://img.shields.io/badge/Simulink_HDL_Coder-II%3D1_0%2F8192_Bit--Exact-0076A8)](03_simulink_rtl/)
[![Live AUP-ZU3 Silicon](https://img.shields.io/badge/Live_AUP--ZU3_XCZU3EG-118.5_MHz_%7C_100%2F100_Frames-00D084)](04_fpga_hil/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Executive Summary:** Standard AI-RAN simulations model phased-array transmitters as isolated `50 Ω` linear channels. In physical FR3 (`7.125–24.25 GHz`) base stations, wide-angle electronic beam steering (`±60°`), radome icing, or neighbor-element faults inject mutual-coupling cross-port power waves (`b = S a`) back into each GaN power amplifier's drain (`VSWR` up to **`2.96`**), collapsing conventional `50 Ω`-calibrated digital predistortion (`DPD`). **`Aerial-RF-Twin`** provides an open-source, end-to-end differentiable (`torch.autograd`) phased-array active-load-pull RF digital twin compatible with **NVIDIA `Sionna` (`2.2.1`)** and **NVIDIA `Aerial` (`cuPHY` / `pyAerial` HDF5 test vectors)**, paired with a **`96-byte` universal 24-tap Dual-Wave Cardiff-DVR24 self-healing linearizer** generated via **MATLAB Simulink HDL Coder** and verified bit-exact on **live AMD Zynq UltraScale+ (`Real Digital AUP-ZU3`, `XCZU3EG`) silicon** at **`118.517 MHz`**.

---

## 1. Key Results (Strict Separation of Physical Silicon vs. Measurement-Calibrated RF Simulation)

| Domain | Metric | Baseline / Conventional | `Aerial-RF-Twin` Result | Verification Source |
| :--- | :--- | :--- | :--- | :--- |
| **3D FEM Electromagnetics** | `7.8125 GHz` 8-Port Array Passivity & Match | Uncoupled `50 Ω` assumption | **`|S44| = -21.93 dB`**, `|S45| = -19.34 dB`, `σ_max = 0.7934 < 1` | Licensed Ansys HFSS 2025 R2 (`161` pts, 8 physical coax ports) |
| **Measured GaN PA Twin** | `OpenDPDv2 APA_200MHz` (`983.04 MS/s`) Test NMSE | Memoryless polynomial | **`-37.96 dB`** held-out NMSE (`0.17 dB` ACLR error) | Physical `3.5 GHz` Ampleon GaN PA (`200 MHz` BW, `41.5 dBm`) |
| **Autograd Precoding** | `55°` Edge-Scan Active VSWR (`loss.backward()`) | `1.5031` (Uniform steering) | **`1.3968`** (`-0.021 dB` directivity delta) | Differentiable PyTorch CUDA `CardiffLoadPullPhasedArrayTwin` |
| **Self-Healing 256-QAM** | `55°` Iced-Radome (`VSWR 2.96`) EVM & ACLR | `12.42%` EVM / `-43.84 dBc` (Static `50 Ω` DPD) | **`2.04%` EVM** (`< 3.5%`) / **`-47.86 dBc` ACLR** (`< -45 dBc`) | Bit-exact `Q2.13` Dual-Wave DVR24 + `96-byte` universal weights |
| **Sionna 5G NR LDPC** | `256-QAM` (`MCS-27`, `R=0.75`) BLER @ `26 dB` | `1.0000` (Static `50 Ω` DPD) | **`0.00000`** (`1,228,800` info bits/SNR tested) | NVIDIA `sionna.phy.fec.ldpc` + exported `cuPHY` `.h5` TV |
| **Green Array PA Power** | Modeled 8-Port PA DC Power (`80 W` RF out) | `617.3 W` (Backed-off linear PA) | **`236.2 W`** (**`-61.7%`** = **`-381.1 W`** saved) | Modeled PA drain efficiency under active VSWR mismatch |
| **Live AUP-ZU3 Silicon** | `4,096`-Sample Core / AXI-DMA Latency (`118.5 MHz`) | `720.33 µs` (L1/L2-Cached 128b ARM NEON) | **`34.74 µs` Core** / **`38.29 µs` DMA** (**`18.81×`** vs. NEON) | Physical `XCZU3EG` JTAG (`CSU_ID=0x14710093`) + `COM7` UART |
| **Silicon Bit-Exactness** | Sub-µs Coupler `Γ_act` Update & 100 Distinct Frames | Single static vector | **`0.270 µs`** `Γ_act` poke · **`100 / 100` frames (`819,200` `int16` words, `0` errors)** | Simulink HDL Coder (`0/8,192`) + Hardware CRC-32 & OCM readback |

---

## 2. Complete System Architecture

![Aerial-RF-Twin System Architecture](docs/figures/showcase_02_system_architecture.png)

```mermaid
flowchart LR
    HFSS["Ansys HFSS 2025 R2
8-Port 7.81 GHz RO4350B
Full-Wave S_8x8(f)"] --> TWIN["aerial_rf_twin (PyTorch CUDA)
Cardiff Dual-Wave Load-Pull
+ OpenDPDv2 APA_200MHz GaN"]
    SIONNA["NVIDIA Sionna 2.2.1
Sionna RT Sector + 5G NR LDPC
256-QAM & cuPHY .h5 Export"] --> TWIN
    TWIN -->|"Autograd ∂L/∂w"| SIONNA
    TWIN -->|"96-Byte Universal Weights"| SIM["MATLAB R2025a Simulink
11-Stage II=1 HDL Coder
SELF_HEAL_LP_DPD_DUT.v"]
    SIM --> ZU3["Live Real Digital AUP-ZU3
XCZU3EG @ 118.5 MHz
128-Bit AXI-DMA + 4-Tier VSWR"]
    CPL["Directional Coupler
4-Byte Γ_act = b_m / a_m"] -->|"< 0.3 µs AXI-Lite Poke"| ZU3
```

---

## 3. 60-Second 1080p 3D Blender Cycles Hardware & Telemetry Showcase Film

> **[Download Full 60-Second `1920×1080` Blender 5.2 Cycles RTX OptiX Film (`aerial_rftwin_loadpull_60s_1080p.mp4`) from GitHub Releases (`v1.0.0`)](https://github.com/fidel-makatia/aerial-rf-twin-loadpull-6g-zu3/releases/tag/v1.0.0)**

The 60-second (`1,440`-frame @ `24 fps`) native `1080p` film visualizes all six engineering stages:
1. **Act I (`0–10s`)**: Ansys HFSS `7.8125 GHz` 8-port Rogers `RO4350B` microstrip array geometry & multiport passivity.
2. **Act II (`10–20s`)**: Wide-angle electronic beam steering (`0° → +55°`) & `torch.autograd` load-pull-aware precoding.
3. **Act III (`20–30s`)**: Dielectric radome icing (`VSWR = 2.96`) & reflected cross-port waves collapsing static `50 Ω` DPD.
4. **Act IV (`30–40s`)**: `20-dB` bidirectional coupled-line `Γ_act` sensing & `96-byte` universal Dual-Wave Cardiff-DVR24 linearization.
5. **Act V (`40–50s`)**: Live `Real Digital AUP-ZU3` (`XCZU3EG @ 118.5 MHz`) `0.270 µs` coupler self-healing (`34.74 µs` core) & 4-tier hardware VSWR classifier.
6. **Act VI (`50–60s`)**: Closed-loop integration with NVIDIA `Sionna` and `Aerial` (`cuPHY` HDF5 resource grids).

---

## 4. Physical AUP-ZU3 FPGA Silicon Verification & Fair Cache-Enabled ARM NEON Benchmarks

![Live AUP-ZU3 FPGA Hardware Verification](docs/figures/showcase_05_physical_fpga_verification.png)

- **Authenticated Live Silicon:** Verified over JTAG (`CSU_IDCODE = 0x14710093`, `PL_SIGNATURE = 0x082024D0`) and live `COM7` `115200-8N1` UART ([`uart_com7_aerial_rftwin_live.log`](04_fpga_hil/export/uart_com7_aerial_rftwin_live.log)).
- **Post-Route Timing & Resources (Vivado 2026.1):** **`118.517 MHz`** (`WNS = +0.365 ns`, `TNS = 0.000 ns`, estimated `Fmax = 123.9 MHz`), utilizing **`160 / 360` `DSP48E2` slices (`44.4%`)**, `8,619` CLB LUTs (`12.2%`), `9,717` FFs, and `5` BRAM tiles (`0` hardware dividers).
- **Fair EL3 MMU + L1/L2 Data-Cached Cortex-A53 Baselines (`4,096` complex samples):**
  - Uncached Cortex-A53 Scalar: `52587.71 µs`
  - L1/L2-Cached Cortex-A53 Scalar (`-O3`): `2672.45 µs`
  - L1/L2-Cached Cortex-A53 `float32` FPU: `1035.71 µs`
  - L1/L2-Cached **128-Bit ARMv8 NEON SIMD** (`vmull_s16`, `0 / 8,192` mismatches vs. scalar): `720.33 µs`
  - **Live `AUP-ZU3` PL AXI-DMA Round-Trip:** **`38.29 µs`** (**`18.81×` speedup** over cached 128-bit ARM NEON; **`34.74 µs`** core = **`117.91 MS/s`** @ `II = 1`).
- **100 Genuinely Distinct Wireless, Scan-Angle, Thermal & Fault Realizations:** Every one of the `100` hardware DMA frames exercises a distinct random `256-QAM` OFDM symbol, steering angle (`-60°..+60°`), port index (`0..7`), I/Q skew, and fault condition (`819,200` verified `int16` silicon output words, `100 / 100` unique streaming hardware & OCM CRC-32 checksums).

![Simulink RTL vs AUP-ZU3 Silicon & 100 Frames](docs/figures/fig5_simulink_rtl_and_zu3_100frames.png)

---

## 5. 3GPP 256-QAM Compliance & NVIDIA Aerial `cuPHY` / `pyAerial` Interoperability

![3GPP 256-QAM & NVIDIA Aerial cuPHY Dashboard](docs/figures/showcase_06_aerial_cuphy_vswr_dashboard.png)

Stage 2 exports [`aerial_cuphy_pdsch_256qam_55deg_loadpull_tv.h5`](02_sionna_aerial_loadpull/export/aerial_cuphy_pdsch_256qam_55deg_loadpull_tv.h5), directly consumable in **NVIDIA `pyAerial` / `cuPHY`** pipelines (`X_tf_ri_fp32`, `Y_tf_static50_dpd_ri_fp32`, `Y_tf_self_healed_q213_ri_fp32`, `H_tf_ri_fp32`, and per-port `gamma_active_ports_ri_fp32`).

---

## 6. Phased-Array Active-VSWR Load-Pull Self-Healing & Sionna 5G NR LDPC Results

![Load-Pull Self-Healing Impact](docs/figures/showcase_03_loadpull_healing_impact.png)

| Phased-Array Regime | Temp (`°C`) | Active `|Γ_act|` | Active `VSWR` | No-DPD EVM / ACLR | Static `50 Ω` DPD EVM / ACLR | Self-Healing `Q2.13` EVM / ACLR | 3GPP `256-QAM` Mask |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0°` Nominal Boresight** | `58` | `0.2032` | `1.51` | `11.74%` / `-34.4 dBc` | `3.00%` / `-51.9 dBc` | **`0.51%` / `-54.02 dBc`** | **PASS** |
| **`55°` Extreme Edge Scan** | `68` | `0.2010` | `1.50` | `14.24%` / `-34.4 dBc` | `4.40%` / `-48.9 dBc` | **`0.54%` / `-55.83 dBc`** | **PASS** |
| **`55°` Scan + Iced Radome** | `74` | `0.4947` | `2.96` | `21.32%` / `-32.9 dBc` | `12.42%` / `-43.8 dBc` | **`2.04%` / `-47.86 dBc`** | **PASS** |
| **`55°` Scan + Port-3 Fault** | `78` | `0.2284` | `1.59` | `15.49%` / `-34.3 dBc` | `5.78%` / `-48.0 dBc` | **`0.64%` / `-55.03 dBc`** | **PASS** |

![256-QAM Constellations](docs/figures/fig3_256qam_constellations_loadpull_healing.png)
![Sionna 5G NR LDPC 256-QAM BLER](docs/figures/fig4_sionna_5gnr_ldpc_256qam_bler.png)

---

## 7. Green Phased-Array PA Energy Efficiency

![Green 8-Port PA Energy Savings](docs/figures/showcase_04_green_pa_energy_savings.png)

---

## 8. Full-Wave Ansys HFSS `7.8125 GHz` 8-Port Array & Autograd Precoder Analysis

![HFSS 8-Port S-Parameters & Smith Active Reflection](docs/figures/fig1_hfss_8port_active_vswr_smith.png)
![Autograd Precoder & Scan Sweep](docs/figures/fig2_autograd_precoder_and_scan_sweep.png)

---

## 9. Clean-Clone Reproducibility & Quickstart

Every stage is reproducible from a clean clone without external dataset downloads (Touchstone [`fr3_8port_array_8p2GHz.s8p`](01_hfss_active_vswr_array/export/fr3_8port_array_8p2GHz.s8p) and calibrated [`apa200_50ohm_calibrated_coeffs.npz`](02_sionna_aerial_loadpull/export/apa200_50ohm_calibrated_coeffs.npz) are committed directly):

```bash
pip install -e .

# 1. Reconstruct or re-solve Stage 1 8-port FR3 array (deterministic --from-touchstone or full Ansys HFSS 2025 R2)
python 01_hfss_active_vswr_array/run_hfss_8port_active_vswr_8p2ghz.py --from-touchstone

# 2. Run PyTorch CUDA Differentiable Load-Pull Twin, Sionna RT/LDPC 256-QAM & Aerial cuPHY .h5 Export
python 02_sionna_aerial_loadpull/run_sionna_aerial_loadpull_bench.py

# 3. Build Programmatic MATLAB R2025a Simulink Model & Generate II=1 Verilog RTL via HDL Coder
matlab -batch "run('03_simulink_rtl/build_simulink_self_heal_lp_dpd.m')"

# 4. Synthesize/Route Vivado 2026.1 Bitstream & Stream 100 Distinct Frames on Live AUP-ZU3
vivado -mode batch -source 04_fpga_hil/build_zu3_self_heal_dma.tcl
python 04_fpga_hil/run_hil_aerial_rftwin_zu3.py

# 5. Run Independent 7-Stage Physics, Autograd, cuPHY HDF5, Q2.13 & Silicon Verification Audit
python tests/verify_aerial_rftwin_end_to_end.py
```

---

## 10. Scientific Scope & Engineering Limitations

1. **Physical Digital Silicon vs. Calibrated Behavioral RF Model:** The `11-stage` `II = 1` `Q2.13` Dual-Wave Cardiff-DVR24 linearizer, 4-tier hardware VSWR classifier, `< 0.3 µs` coupler `Γ_act` update, and `100` distinct DMA test frames are executed on **physical `Real Digital AUP-ZU3` (`XCZU3EG`) FPGA hardware**. Over-the-air `7.8125 GHz` 8-port phased-array radiation and load-pull PA distortion are evaluated in simulation by coupling full-wave **Ansys HFSS 2025 R2** 8-port `S`-parameters with a **Cardiff dual-wave load-pull behavioral extension** calibrated at `50 Ω` on physical **`OpenDPDv2 APA_200MHz`** (`3.5 GHz` Ampleon GaN PA, `983.04 MS/s`) measurements.
2. **Per-Lane Time-Multiplexing vs. 8-Parallel-Lane Scaling:** One `SELF_HEAL_LP_DPD_DUT` core occupies `160 / 360` DSP48E2 slices on the compact `XCZU3EG` (`117.9 MS/s` continuous streaming or `34.74 µs` per `4,096`-sample symbol). Full `8-antenna` simultaneous `983.04 MS/s` direct-RF linearization scales either by `8×` time-shared burst adaptation or across larger UltraScale+ RFSoC (`ZCU216` / `ZU49DR`, `4,272` DSP slices).

---

## Author & License

**Fidel Makatia** (`fidel-makatia`) — Released under the [Apache-2.0 License](LICENSE).

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`8.20 GHz`, `30 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 227.9\text{ Hz}$, $\mu = 2$) @ `22 dB` SNR | `52.6187` (`Static 50-Ohm DPD @ 55° Scan VSWR`) | **`24.3997`** (`Self-Healing Q2.13 DW-MP FPGA DPD`) | `CDL-C Equalized EVM_pct (lower better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `2×4` UPA) Scheduling + `dump_lls()` Bridge | `0.459 Gbps/cell` (`52.1 Mbps` med UE) | **`0.657 Gbps/cell` (`+43.3%`, `62.3 Mbps` med UE)** | `SLS→LLS Bridge (38 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
