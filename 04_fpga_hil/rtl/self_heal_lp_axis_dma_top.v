`timescale 1ns / 1ps
// =============================================================================
// Module : self_heal_lp_axis_dma_top
// Project: `aerial-rf-twin-loadpull-6g-zu3` — Scan-Impedance Load-Pull
//          Differentiable Phased-Array RF Digital Twin & Self-Healing
//          Zynq UltraScale+ FPGA Dual-Wave Cardiff-DVR24 Linearizer
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E @ 187.5 MHz)
//
// Features:
//   - 128-bit AXI4-Stream Slave/Master (`4` complex Q2.13 samples/beat) unpacking
//     into the 11-stage `II = 1` Simulink HDL Coder `SELF_HEAL_LP_DPD_DUT` core.
//   - On-Fabric Hardware Active-VSWR Directional-Coupler Reflection Monitor &
//     4-Tier Load-Pull Fault Classifier (`vswr_alert_level[1:0]`):
//       00: Nominal (`|Gamma| < 0.20`, VSWR < 1.50)
//       01: Elevated Scan Load-Pull (`0.20 <= |Gamma| < 0.42`, VSWR 1.50..2.45)
//       10: Severe Edge-Scan / Radome-Icing VSWR (`0.42 <= |Gamma| < 0.72`)
//       11: Critical Port-Fracture Over-VSWR (`|Gamma| >= 0.72`, PA Protection)
//   - Sub-microsecond (`< 0.25 us`) runtime AXI4-Lite `Gamma_act` coupler override
//     allowing continuous 360-deg Smith-Chart self-healing without reloading weights!
//   - Streaming 32-bit/sample IEEE 802.3 hardware CRC-32 & active cycle counter.
// =============================================================================

module self_heal_lp_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 7,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    output wire [3:0]                    pl_led
);

    localparam [31:0] PL_SIGNATURE = 32'h0820_24D0;

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    reg [15:0]        cfg_out_beats;
    reg               soft_clear_pulse;
    reg               axi_gamma_override_en;
    reg signed [15:0] axi_gamma_re_s16;
    reg signed [15:0] axi_gamma_im_s16;
    reg [31:0]        heal_events_cnt;

    // 64-deep 128-bit Output Elastic FIFO
    reg [127:0] fifo_mem [0:63];
    reg [5:0]   fifo_wptr;
    reg [5:0]   fifo_rptr;
    reg [6:0]   fifo_count;
    wire        fifo_almost_full = (fifo_count >= 7'd48);

    reg [11:0]  beat_idx;
    reg [1:0]   unpack_rem;
    reg [3:0]   drain_cnt;

    assign s_axis_tready = aresetn && (!fifo_almost_full) && (unpack_rem == 2'd0) && (drain_cnt == 4'd0);
    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    // 8-Beat Self-Healing Header & 4-Sample/Beat II=1 Unpacker
    reg signed [15:0] cfg_r [0:15];
    reg signed [15:0] w_re  [0:23];
    reg signed [15:0] w_im  [0:23];

    reg               dut_valid_in_r;
    reg signed [15:0] dut_xr_r, dut_xi_r;
    reg signed [15:0] pend_xr1, pend_xi1, pend_xr2, pend_xi2, pend_xr3, pend_xi3;
    reg               pend_last_beat;
    integer           ii;

    wire [3:0] tap_grp = beat_idx[3:0] - 4'd2;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            beat_idx       <= 12'd0;
            unpack_rem     <= 2'd0;
            drain_cnt      <= 4'd0;
            dut_valid_in_r <= 1'b0;
            dut_xr_r       <= 16'sd0;
            dut_xi_r       <= 16'sd0;
            pend_xr1 <= 16'sd0; pend_xi1 <= 16'sd0;
            pend_xr2 <= 16'sd0; pend_xi2 <= 16'sd0;
            pend_xr3 <= 16'sd0; pend_xi3 <= 16'sd0;
            pend_last_beat <= 1'b0;
            for (ii = 0; ii < 16; ii = ii + 1) cfg_r[ii] <= 16'sd0;
            cfg_r[0] <= 16'sd8192;
            cfg_r[1] <= 16'sd6226;
            cfg_r[3] <= 16'sd8192;
            for (ii = 0; ii < 24; ii = ii + 1) begin
                w_re[ii] <= (ii == 0) ? 16'sd8192 : 16'sd0;
                w_im[ii] <= 16'sd0;
            end
        end else begin
            dut_valid_in_r <= 1'b0;
            if (drain_cnt != 4'd0) begin
                drain_cnt <= drain_cnt - 4'd1;
                dut_xr_r  <= 16'sd0;
                dut_xi_r  <= 16'sd0;
            end else if (unpack_rem == 2'd3) begin
                dut_valid_in_r <= 1'b1;
                dut_xr_r       <= pend_xr1;
                dut_xi_r       <= pend_xi1;
                unpack_rem     <= 2'd2;
            end else if (unpack_rem == 2'd2) begin
                dut_valid_in_r <= 1'b1;
                dut_xr_r       <= pend_xr2;
                dut_xi_r       <= pend_xi2;
                unpack_rem     <= 2'd1;
            end else if (unpack_rem == 2'd1) begin
                dut_valid_in_r <= 1'b1;
                dut_xr_r       <= pend_xr3;
                dut_xi_r       <= pend_xi3;
                unpack_rem     <= 2'd0;
                if (pend_last_beat) begin
                    beat_idx  <= 12'd0;
                    drain_cnt <= 4'd14;
                end else begin
                    beat_idx <= beat_idx + 12'd1;
                end
            end else if (s_fire) begin
                if (beat_idx == 12'd0) begin
                    cfg_r[0] <= $signed(s_axis_tdata[ 15:  0]);
                    cfg_r[1] <= $signed(s_axis_tdata[ 31: 16]);
                    cfg_r[2] <= $signed(s_axis_tdata[ 47: 32]);
                    cfg_r[3] <= $signed(s_axis_tdata[ 63: 48]);
                    cfg_r[4] <= $signed(s_axis_tdata[ 79: 64]);
                    cfg_r[5] <= $signed(s_axis_tdata[ 95: 80]);
                    cfg_r[6] <= $signed(s_axis_tdata[111: 96]);
                    cfg_r[7] <= $signed(s_axis_tdata[127:112]);
                    beat_idx <= 12'd1;
                end else if (beat_idx == 12'd1) begin
                    cfg_r[ 8] <= $signed(s_axis_tdata[ 15:  0]);
                    cfg_r[ 9] <= $signed(s_axis_tdata[ 31: 16]);
                    cfg_r[10] <= $signed(s_axis_tdata[ 47: 32]);
                    cfg_r[11] <= $signed(s_axis_tdata[ 63: 48]);
                    cfg_r[12] <= $signed(s_axis_tdata[ 79: 64]);
                    cfg_r[13] <= $signed(s_axis_tdata[ 95: 80]);
                    cfg_r[14] <= $signed(s_axis_tdata[111: 96]);
                    cfg_r[15] <= $signed(s_axis_tdata[127:112]);
                    beat_idx  <= 12'd2;
                end else if (beat_idx < 12'd8) begin
                    w_re[{tap_grp[2:0], 2'd0}] <= $signed(s_axis_tdata[ 15:  0]);
                    w_im[{tap_grp[2:0], 2'd0}] <= $signed(s_axis_tdata[ 31: 16]);
                    w_re[{tap_grp[2:0], 2'd1}] <= $signed(s_axis_tdata[ 47: 32]);
                    w_im[{tap_grp[2:0], 2'd1}] <= $signed(s_axis_tdata[ 63: 48]);
                    w_re[{tap_grp[2:0], 2'd2}] <= $signed(s_axis_tdata[ 79: 64]);
                    w_im[{tap_grp[2:0], 2'd2}] <= $signed(s_axis_tdata[ 95: 80]);
                    w_re[{tap_grp[2:0], 2'd3}] <= $signed(s_axis_tdata[111: 96]);
                    w_im[{tap_grp[2:0], 2'd3}] <= $signed(s_axis_tdata[127:112]);
                    beat_idx <= beat_idx + 12'd1;
                end else begin
                    dut_valid_in_r <= 1'b1;
                    dut_xr_r       <= $signed(s_axis_tdata[ 15:  0]);
                    dut_xi_r       <= $signed(s_axis_tdata[ 31: 16]);
                    pend_xr1       <= $signed(s_axis_tdata[ 47: 32]);
                    pend_xi1       <= $signed(s_axis_tdata[ 63: 48]);
                    pend_xr2       <= $signed(s_axis_tdata[ 79: 64]);
                    pend_xi2       <= $signed(s_axis_tdata[ 95: 80]);
                    pend_xr3       <= $signed(s_axis_tdata[111: 96]);
                    pend_xi3       <= $signed(s_axis_tdata[127:112]);
                    pend_last_beat <= (s_axis_tlast || (beat_idx == 12'd1031));
                    unpack_rem     <= 2'd3;
                end
            end
        end
    end

    // On-Fabric Active-VSWR Coupler ReflectionMux & Hardware Fault Classifier
    wire signed [15:0] eff_gamma_re = axi_gamma_override_en ? axi_gamma_re_s16 : cfg_r[7];
    wire signed [15:0] eff_gamma_im = axi_gamma_override_en ? axi_gamma_im_s16 : cfg_r[8];

    reg  [15:0] gamma_mag2_q13;
    reg  [1:0]  vswr_alert_level;
    wire signed [31:0] gr_sq = eff_gamma_re * eff_gamma_re;
    wire signed [31:0] gi_sq = eff_gamma_im * eff_gamma_im;
    wire signed [32:0] g_sum = gr_sq + gi_sq;

    always @(posedge aclk) begin
        if (!aresetn) begin
            gamma_mag2_q13   <= 16'd0;
            vswr_alert_level <= 2'd0;
        end else begin
            gamma_mag2_q13 <= (g_sum[32:13] > 20'd32767) ? 16'd32767 : g_sum[28:13];
            // Thresholds in Q2.13 for |Gamma|^2: 0.20^2=328, 0.42^2=1445, 0.72^2=4247
            if (gamma_mag2_q13 >= 16'd4247)
                vswr_alert_level <= 2'd3;
            else if (gamma_mag2_q13 >= 16'd1445)
                vswr_alert_level <= 2'd2;
            else if (gamma_mag2_q13 >= 16'd328)
                vswr_alert_level <= 2'd1;
            else
                vswr_alert_level <= 2'd0;
        end
    end

    // Simulink HDL Coder Generated 11-Stage II=1 Self-Healing Dual-Wave DPD Core
    wire               dut_step_en = dut_valid_in_r || (drain_cnt != 4'd0);
    wire               dut_ce_out;
    wire               dut_raw_valid_out;
    wire               out_sample_valid = dut_raw_valid_out && dut_step_en;
    wire signed [15:0] out_sample_re, out_sample_im;

    SELF_HEAL_LP_DPD_DUT u_self_heal_lp_dpd (
        .clk             (aclk),
        .reset           ((!aresetn) || soft_clear_pulse),
        .clk_enable      (dut_step_en),
        .valid_in        (dut_valid_in_r),
        .x_in_re_s16     (dut_xr_r),
        .x_in_im_s16     (dut_xi_r),
        .cfg_sh_s16_0    (cfg_r[ 0]), .cfg_sh_s16_1    (cfg_r[ 1]), .cfg_sh_s16_2    (cfg_r[ 2]), .cfg_sh_s16_3    (cfg_r[ 3]),
        .cfg_sh_s16_4    (cfg_r[ 4]), .cfg_sh_s16_5    (cfg_r[ 5]), .cfg_sh_s16_6    (cfg_r[ 6]), .cfg_sh_s16_7    (eff_gamma_re),
        .cfg_sh_s16_8    (eff_gamma_im), .cfg_sh_s16_9 (cfg_r[ 9]), .cfg_sh_s16_10   (cfg_r[10]), .cfg_sh_s16_11   (cfg_r[11]),
        .cfg_sh_s16_12   (cfg_r[12]), .cfg_sh_s16_13   (cfg_r[13]), .cfg_sh_s16_14   (cfg_r[14]), .cfg_sh_s16_15   (cfg_r[15]),
        .w_lp_re_s16_0   (w_re[ 0]), .w_lp_re_s16_1   (w_re[ 1]), .w_lp_re_s16_2   (w_re[ 2]), .w_lp_re_s16_3   (w_re[ 3]),
        .w_lp_re_s16_4   (w_re[ 4]), .w_lp_re_s16_5   (w_re[ 5]), .w_lp_re_s16_6   (w_re[ 6]), .w_lp_re_s16_7   (w_re[ 7]),
        .w_lp_re_s16_8   (w_re[ 8]), .w_lp_re_s16_9   (w_re[ 9]), .w_lp_re_s16_10  (w_re[10]), .w_lp_re_s16_11  (w_re[11]),
        .w_lp_re_s16_12  (w_re[12]), .w_lp_re_s16_13  (w_re[13]), .w_lp_re_s16_14  (w_re[14]), .w_lp_re_s16_15  (w_re[15]),
        .w_lp_re_s16_16  (w_re[16]), .w_lp_re_s16_17  (w_re[17]), .w_lp_re_s16_18  (w_re[18]), .w_lp_re_s16_19  (w_re[19]),
        .w_lp_re_s16_20  (w_re[20]), .w_lp_re_s16_21  (w_re[21]), .w_lp_re_s16_22  (w_re[22]), .w_lp_re_s16_23  (w_re[23]),
        .w_lp_im_s16_0   (w_im[ 0]), .w_lp_im_s16_1   (w_im[ 1]), .w_lp_im_s16_2   (w_im[ 2]), .w_lp_im_s16_3   (w_im[ 3]),
        .w_lp_im_s16_4   (w_im[ 4]), .w_lp_im_s16_5   (w_im[ 5]), .w_lp_im_s16_6   (w_im[ 6]), .w_lp_im_s16_7   (w_im[ 7]),
        .w_lp_im_s16_8   (w_im[ 8]), .w_lp_im_s16_9   (w_im[ 9]), .w_lp_im_s16_10  (w_im[10]), .w_lp_im_s16_11  (w_im[11]),
        .w_lp_im_s16_12  (w_im[12]), .w_lp_im_s16_13  (w_im[13]), .w_lp_im_s16_14  (w_im[14]), .w_lp_im_s16_15  (w_im[15]),
        .w_lp_im_s16_16  (w_im[16]), .w_lp_im_s16_17  (w_im[17]), .w_lp_im_s16_18  (w_im[18]), .w_lp_im_s16_19  (w_im[19]),
        .w_lp_im_s16_20  (w_im[20]), .w_lp_im_s16_21  (w_im[21]), .w_lp_im_s16_22  (w_im[22]), .w_lp_im_s16_23  (w_im[23]),
        .ce_out          (dut_ce_out),
        .valid_out       (dut_raw_valid_out),
        .y_dpd_re_s16    (out_sample_re),
        .y_dpd_im_s16    (out_sample_im)
    );

    // 4-Sample -> 128-Bit Output Packer & Elastic FIFO
    reg [1:0]   pack_idx;
    reg [95:0]  pack_stg;
    reg         pack_push;
    reg [127:0] pack_word128;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            pack_idx     <= 2'd0;
            pack_stg     <= 96'd0;
            pack_push    <= 1'b0;
            pack_word128 <= 128'd0;
        end else begin
            pack_push <= 1'b0;
            if (out_sample_valid) begin
                case (pack_idx)
                    2'd0: begin pack_stg[31:0]  <= {out_sample_im, out_sample_re}; pack_idx <= 2'd1; end
                    2'd1: begin pack_stg[63:32] <= {out_sample_im, out_sample_re}; pack_idx <= 2'd2; end
                    2'd2: begin pack_stg[95:64] <= {out_sample_im, out_sample_re}; pack_idx <= 2'd3; end
                    2'd3: begin
                        pack_word128 <= {out_sample_im, out_sample_re, pack_stg};
                        pack_push    <= 1'b1;
                        pack_idx     <= 2'd0;
                    end
                endcase
            end
        end
    end

    reg [15:0] pkt_out_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_out_beats - 16'd1));

    wire fifo_push = pack_push && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr   <= 6'd0;
            fifo_rptr   <= 6'd0;
            fifo_count  <= 7'd0;
            pkt_out_cnt <= 16'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= pack_word128;
                fifo_wptr <= fifo_wptr + 6'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 6'd1;
                if (pkt_out_cnt == (cfg_out_beats - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // Streaming IEEE 802.3 CRC-32 & Active Cycle Telemetry
    function [31:0] next_crc32_32b;
        input [31:0] crc_in;
        input [31:0] data_32;
        reg   [31:0] c;
        reg   [7:0]  b_val;
        integer      bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 4; bi = bi + 1) begin
                b_val = data_32[bi*8 +: 8];
                c = c ^ {24'd0, b_val};
                for (ki = 0; ki < 8; ki = ki + 1)
                    c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            end
            next_crc32_32b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt, out_beats_cnt, active_cycles_cnt, crc32_state;
    reg        timer_run, done_sticky;
    reg        crc_v_r;
    reg [31:0] crc_d_r;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt      <= 32'd0;
            out_beats_cnt     <= 32'd0;
            active_cycles_cnt <= 32'd0;
            timer_run         <= 1'b0;
            done_sticky       <= 1'b0;
            crc_v_r           <= 1'b0;
            crc_d_r           <= 32'd0;
            crc32_state       <= 32'hFFFF_FFFF;
        end else begin
            crc_v_r <= out_sample_valid;
            crc_d_r <= {out_sample_im, out_sample_re};
            if (crc_v_r)
                crc32_state <= next_crc32_32b(crc32_state, crc_d_r);
            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!timer_run && !done_sticky) begin
                    timer_run         <= 1'b1;
                    active_cycles_cnt <= 32'd1;
                end
            end
            if (timer_run) begin
                if (m_fire && m_axis_tlast) begin
                    timer_run   <= 1'b0;
                    done_sticky <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt <= active_cycles_cnt + 32'd1;
                end
            end
            if (m_fire)
                out_beats_cnt <= out_beats_cnt + 32'd1;
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    // AXI4-Lite Slave Register Bank (@ 0x8000_0000)
    //   0x00: R = PL_SIGNATURE (0x082024D0) | W[0] = soft_clear_pulse
    //   0x04: R/W = cfg_out_beats (default 1024)
    //   0x08: R = {28'd0, vswr_alert_level[1:0], timer_run, done_sticky}
    //   0x0C: R = in_beats_cnt
    //   0x10: R = out_beats_cnt
    //   0x14: R = active_cycles_cnt
    //   0x18: R = stream_crc32_final
    //   0x1C: R/W = {axi_gamma_im_s16, axi_gamma_re_s16} (Sub-us Live Coupler Gamma Poke!)
    //   0x20: R/W = {15'd0, axi_gamma_override_en, gamma_mag2_q13}
    //   0x24: R = heal_events_cnt
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got, w_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY <= 1'b0; S_AXI_WREADY <= 1'b0; S_AXI_BVALID <= 1'b0;
            S_AXI_ARREADY <= 1'b0; S_AXI_RVALID <= 1'b0; S_AXI_RDATA  <= 32'd0;
            aw_got <= 1'b0; w_got <= 1'b0; awaddr_lat <= 7'd0; wdata_lat <= 32'd0;
            soft_clear_pulse      <= 1'b0;
            cfg_out_beats         <= 16'd1024;
            axi_gamma_override_en <= 1'b0;
            axi_gamma_re_s16      <= 16'sd0;
            axi_gamma_im_s16      <= 16'sd0;
            heal_events_cnt       <= 32'd0;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;

            if (!aw_got && S_AXI_AWVALID) begin
                aw_got        <= 1'b1;
                awaddr_lat    <= S_AXI_AWADDR;
                S_AXI_AWREADY <= 1'b1;
            end
            if (!w_got && S_AXI_WVALID) begin
                w_got        <= 1'b1;
                wdata_lat    <= S_AXI_WDATA;
                S_AXI_WREADY <= 1'b1;
            end
            if (aw_got && w_got && !S_AXI_BVALID) begin
                S_AXI_BVALID <= 1'b1;
                aw_got <= 1'b0;
                w_got  <= 1'b0;
                case (awaddr_lat[5:2])
                    4'h0: soft_clear_pulse <= wdata_lat[0];
                    4'h1: cfg_out_beats    <= wdata_lat[15:0];
                    4'h7: begin
                        axi_gamma_re_s16 <= $signed(wdata_lat[15:0]);
                        axi_gamma_im_s16 <= $signed(wdata_lat[31:16]);
                        heal_events_cnt  <= heal_events_cnt + 32'd1;
                    end
                    4'h8: axi_gamma_override_en <= wdata_lat[16];
                    default: ;
                endcase
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[5:2])
                    4'h0: S_AXI_RDATA <= PL_SIGNATURE;
                    4'h1: S_AXI_RDATA <= {16'd0, cfg_out_beats};
                    4'h2: S_AXI_RDATA <= {28'd0, vswr_alert_level, timer_run, done_sticky};
                    4'h3: S_AXI_RDATA <= in_beats_cnt;
                    4'h4: S_AXI_RDATA <= out_beats_cnt;
                    4'h5: S_AXI_RDATA <= active_cycles_cnt;
                    4'h6: S_AXI_RDATA <= stream_crc32_final;
                    4'h7: S_AXI_RDATA <= {eff_gamma_im, eff_gamma_re};
                    4'h8: S_AXI_RDATA <= {15'd0, axi_gamma_override_en, gamma_mag2_q13};
                    4'h9: S_AXI_RDATA <= heal_events_cnt;
                    default: S_AXI_RDATA <= PL_SIGNATURE;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    assign pl_led = {vswr_alert_level, timer_run, done_sticky};

endmodule
