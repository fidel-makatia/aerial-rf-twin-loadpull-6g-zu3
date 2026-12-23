%% ========================================================================
%  Project #2 (`aerial-rf-twin-loadpull-6g-zu3`):
%  Self-Healing Dual-Wave Cardiff-DVR24 Phased-Array Active-VSWR Load-Pull
%  & RF-Impairment Linearizer (`SELF_HEAL_LP_DPD_DUT`)
%  Programmatic MATLAB R2025a Simulink Model + HDL Coder Verilog Generation
%  ========================================================================
%  12-Stage Deeply-Pipelined `II = 1` Hardware Architecture (0 Dividers):
%    - Stage 1 (t+1): Thermal/VSWR Pre-Gain Scaling (`g = pre_gain * x`)
%    - Stage 2 (t+2): Pre-CFR Squared Envelope (`r2_g = (gr^2 + gi^2) >> 13`)
%    - Stage 3 (t+3): Soft-CFR Peak Attenuation Factor (`att`)
%    - Stage 4 (t+4): Soft-CFR Apply (`s = att * g`)
%    - Stage 5 (t+5): Widely-Linear Quadrature I/Q & Phase Rotator (`c`)
%    - Stage 6 (t+6): Post-IQ Envelope (`r2`), Splines (`e1, e2`), & Dual-Wave
%                     Coupler Reflection Products (`u = Gamma*c`, `v = Gamma'*c`)
%    - Stage 7 (t+7): Pre-Multiplied Nonlinear Load-Pull Terms (`ce1, ce2, ur2, vr2...`)
%    - Stage 8 (t+8): 8-Sample Tapped Delay Line & 24-Tap Dual-Wave Basis Assembly
%    - Stage 9 (t+9): 24 Parallel Complex FIR Products (`24 x 4 = 96` DSPs)
%    - Stage 10(t+10): 4-Way Group-of-6 Partial Accumulator Tree
%    - Stage 11(t+11): Final 64-Bit Sum, `>> 13` Shift, & `sfix16` Saturation
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
stage2Dir = fullfile(projRoot, '02_sionna_aerial_loadpull', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if exist(hdlDir, 'dir'),     rmdir(hdlDir, 's'); end
mkdir(hdlDir);
cd(workDir);

fprintf('[Simulink-RFTwin] Loading Stage 2 Q2.13 Self-Healing Load-Pull stimulus & golden outputs...\n');
axisTx = int16(readmatrix(fullfile(stage2Dir, 'axis_dma_self_heal_tx_1032x8_s16.csv')));
goldRx = int16(readmatrix(fullfile(stage2Dir, 'golden_self_heal_rx_1024x8_s16.csv')));

N_SAMPLES = 4096;
assert(size(axisTx, 1) == 1032 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == 1024 && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

hdr64 = reshape(axisTx(1:8, :).', 1, 64);
cfg16 = hdr64(1:16);
wr24  = hdr64(17:2:63);
wi24  = hdr64(18:2:64);

xr_in   = int16(zeros(N_SAMPLES, 1));
xi_in   = int16(zeros(N_SAMPLES, 1));
gold_re = int16(zeros(N_SAMPLES, 1));
gold_im = int16(zeros(N_SAMPLES, 1));
for b = 0:1023
    tRow = axisTx(8 + b + 1, :);
    gRow = goldRx(b + 1, :);
    for c = 0:3
        s = b*4 + c + 1;
        xr_in(s)   = tRow(2*c + 1);
        xi_in(s)   = tRow(2*c + 2);
        gold_re(s) = gRow(2*c + 1);
        gold_im(s) = gRow(2*c + 2);
    end
end

L_PIPE = 11;
nFlush = 24;
nTotal = N_SAMPLES + nFlush;
tVec   = (0:nTotal-1)';

valIn = false(nTotal, 1);
xri   = int16(zeros(nTotal, 1));
xii   = int16(zeros(nTotal, 1));
valIn(1:N_SAMPLES) = true;
xri(1:N_SAMPLES)   = xr_in;
xii(1:N_SAMPLES)   = xi_in;

cfgMat = repmat(cfg16, nTotal, 1);
wrMat  = repmat(wr24,  nTotal, 1);
wiMat  = repmat(wi24,  nTotal, 1);

ts_valid = timeseries(valIn, tVec);
ts_xr    = timeseries(fi(xri,    1, 16, 0), tVec);
ts_xi    = timeseries(fi(xii,    1, 16, 0), tVec);
ts_cfg   = timeseries(fi(cfgMat, 1, 16, 0), tVec);
ts_wr    = timeseries(fi(wrMat,  1, 16, 0), tVec);
ts_wi    = timeseries(fi(wiMat,  1, 16, 0), tVec);

mdl = 'aerial_rf_twin_self_heal_dpd';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_val', 'ts_valid', 'valid_in';
    'stim_xr',  'ts_xr',    'x_in_re_s16';
    'stim_xi',  'ts_xi',    'x_in_im_s16';
    'stim_cfg', 'ts_cfg',    'cfg_sh_s16';
    'stim_wr',  'ts_wr',    'w_lp_re_s16';
    'stim_wi',  'ts_wi',    'w_lp_im_s16';
};

dut = [mdl '/SELF_HEAL_LP_DPD_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [240, 40, 760, 500]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 35 + 65*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', 'Position', [35, yTop, 165, yTop+25]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], 'Position', [20, yTop, 55, yTop+18]);
end

% Stage 1: Pre-Gain (`cfg(1)`)
add_em_stage(dut, 'S1_PreGain', [100, 80, 210, 160], {
'function [gre, gim] = S1_PreGain(xr, xi, cfg)'
'%#codegen'
'pg  = int32(cfg(1));'
'gre = fi(sat16_i64(int64(bitsra(int32(xr) * pg, 13))), 1, 16, 0);'
'gim = fi(sat16_i64(int64(bitsra(int32(xi) * pg, 13))), 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s1_re', [225,  85, 250, 105]);
add_reg(dut, 'r_s1_im', [225, 125, 250, 145]);
add_line(dut, 'x_in_re_s16/1', 'S1_PreGain/1', 'autorouting', 'on');
add_line(dut, 'x_in_im_s16/1', 'S1_PreGain/2', 'autorouting', 'on');
add_line(dut, 'cfg_sh_s16/1',  'S1_PreGain/3', 'autorouting', 'on');
add_line(dut, 'S1_PreGain/1',  'r_s1_re/1',    'autorouting', 'on');
add_line(dut, 'S1_PreGain/2',  'r_s1_im/1',    'autorouting', 'on');

% Stage 2: Pre-CFR Squared Envelope
add_em_stage(dut, 'S2_CFREnv', [270, 80, 380, 175], {
'function [gre_o, gim_o, r2g] = S2_CFREnv(gre, gim)'
'%#codegen'
'xr = int64(gre); xi = int64(gim);'
'r2 = sat16_i64(bitsra(xr*xr + xi*xi, 13));'
'gre_o = fi(int32(gre), 1, 16, 0);'
'gim_o = fi(int32(gim), 1, 16, 0);'
'r2g   = fi(r2,         1, 16, 0);'
'end'
});
add_reg(dut, 'r_s2_re', [395,  80, 420, 100]);
add_reg(dut, 'r_s2_im', [395, 115, 420, 135]);
add_reg(dut, 'r_s2_r2', [395, 150, 420, 170]);
add_line(dut, 'r_s1_re/1',   'S2_CFREnv/1', 'autorouting', 'on');
add_line(dut, 'r_s1_im/1',   'S2_CFREnv/2', 'autorouting', 'on');
add_line(dut, 'S2_CFREnv/1', 'r_s2_re/1',   'autorouting', 'on');
add_line(dut, 'S2_CFREnv/2', 'r_s2_im/1',   'autorouting', 'on');
add_line(dut, 'S2_CFREnv/3', 'r_s2_r2/1',   'autorouting', 'on');

% Stage 3: Soft-CFR Attenuation Gain (`cfg(2)=th`, `cfg(3)=slope`)
add_em_stage(dut, 'S3_CFRGain', [440, 80, 550, 175], {
'function [gre_o, gim_o, att_o] = S3_CFRGain(gre, gim, r2g, cfg)'
'%#codegen'
'th  = int64(cfg(2)); slp = int64(cfg(3));'
'ex  = int64(r2g) - th; if ex < int64(0), ex = int64(0); end'
'att = sat16_i64(int64(8192) - bitsra(slp * ex, 13));'
'gre_o = fi(int32(gre), 1, 16, 0);'
'gim_o = fi(int32(gim), 1, 16, 0);'
'att_o = fi(att,        1, 16, 0);'
'end'
});
add_reg(dut, 'r_s3_re', [565,  80, 590, 100]);
add_reg(dut, 'r_s3_im', [565, 115, 590, 135]);
add_reg(dut, 'r_s3_at', [565, 150, 590, 170]);
add_line(dut, 'r_s2_re/1',    'S3_CFRGain/1', 'autorouting', 'on');
add_line(dut, 'r_s2_im/1',    'S3_CFRGain/2', 'autorouting', 'on');
add_line(dut, 'r_s2_r2/1',    'S3_CFRGain/3', 'autorouting', 'on');
add_line(dut, 'cfg_sh_s16/1', 'S3_CFRGain/4', 'autorouting', 'on');
add_line(dut, 'S3_CFRGain/1', 'r_s3_re/1',    'autorouting', 'on');
add_line(dut, 'S3_CFRGain/2', 'r_s3_im/1',    'autorouting', 'on');
add_line(dut, 'S3_CFRGain/3', 'r_s3_at/1',    'autorouting', 'on');

% Stage 4: Soft-CFR Apply
add_em_stage(dut, 'S4_CFRApply', [610, 80, 720, 160], {
'function [sre, sim_o] = S4_CFRApply(gre, gim, att)'
'%#codegen'
'a     = int64(att);'
'sre   = fi(sat16_i64(bitsra(int64(gre) * a, 13)), 1, 16, 0);'
'sim_o = fi(sat16_i64(bitsra(int64(gim) * a, 13)), 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s4_re', [735,  85, 760, 105]);
add_reg(dut, 'r_s4_im', [735, 125, 760, 145]);
add_line(dut, 'r_s3_re/1',     'S4_CFRApply/1', 'autorouting', 'on');
add_line(dut, 'r_s3_im/1',     'S4_CFRApply/2', 'autorouting', 'on');
add_line(dut, 'r_s3_at/1',     'S4_CFRApply/3', 'autorouting', 'on');
add_line(dut, 'S4_CFRApply/1', 'r_s4_re/1',     'autorouting', 'on');
add_line(dut, 'S4_CFRApply/2', 'r_s4_im/1',     'autorouting', 'on');

% Stage 5: Widely-Linear I/Q & Phase Pre-Compensator (`cfg(4..7)`) + Pre-Registered `g2 = |Gamma|^2`
add_em_stage(dut, 'S5_IQComp', [100, 215, 225, 310], {
'function [cre, cim, g2_o] = S5_IQComp(sre, sim_i, cfg)'
'%#codegen'
'sr = int32(sre); si = int32(sim_i);'
'mr = int32(cfg(4)); mi = int32(cfg(5));'
'kr = int32(cfg(6)); ki = int32(cfg(7));'
'gr = int64(cfg(8)); gi = int64(cfg(9));'
'm_re = sat16_i64(bitsra(int64(sr)*int64(mr) - int64(si)*int64(mi), 13));'
'm_im = sat16_i64(bitsra(int64(sr)*int64(mi) + int64(si)*int64(mr), 13));'
'nsi  = -int64(si);'
'k_re = sat16_i64(bitsra(int64(sr)*int64(kr) - nsi*int64(ki), 13));'
'k_im = sat16_i64(bitsra(int64(sr)*int64(ki) + nsi*int64(kr), 13));'
'g2   = sat16_i64(bitsra(gr*gr + gi*gi, 13));'
'cre  = fi(sat16_i64(int64(m_re) + int64(k_re)), 1, 16, 0);'
'cim  = fi(sat16_i64(int64(m_im) + int64(k_im)), 1, 16, 0);'
'g2_o = fi(g2, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s5_cr', [245, 220, 270, 240]);
add_reg(dut, 'r_s5_ci', [245, 255, 270, 275]);
add_reg(dut, 'r_s5_g2', [245, 290, 270, 310]);
add_line(dut, 'r_s4_re/1',    'S5_IQComp/1', 'autorouting', 'on');
add_line(dut, 'r_s4_im/1',    'S5_IQComp/2', 'autorouting', 'on');
add_line(dut, 'cfg_sh_s16/1', 'S5_IQComp/3', 'autorouting', 'on');
add_line(dut, 'S5_IQComp/1',  'r_s5_cr/1',   'autorouting', 'on');
add_line(dut, 'S5_IQComp/2',  'r_s5_ci/1',   'autorouting', 'on');
add_line(dut, 'S5_IQComp/3',  'r_s5_g2/1',   'autorouting', 'on');

% Stage 6: Envelope `r2` + Dual-Wave Coupler Signals `u = Gamma*c`, `v = conj(Gamma)*c`, `cg2 = c*|Gamma|^2` (Single-DSP depth!)
add_em_stage(dut, 'S6_EnvAndDualWave', [295, 205, 435, 330], {
'function [co_r, co_i, r2_o, ur_o, ui_o, vr_o, vi_o, cg2r_o, cg2i_o] = S6_EnvAndDualWave(cr_i, ci_i, g2_i, cfg)'
'%#codegen'
'cr = int64(cr_i); ci = int64(ci_i);'
'gr = int64(cfg(8)); gi = int64(cfg(9));'
'r2 = sat16_i64(bitsra(cr*cr + ci*ci, 13));'
'ur = sat16_i64(bitsra(cr*gr - ci*gi, 13));'
'ui = sat16_i64(bitsra(cr*gi + ci*gr, 13));'
'ngi = -gi;'
'vr = sat16_i64(bitsra(cr*gr - ci*ngi, 13));'
'vi = sat16_i64(bitsra(cr*ngi + ci*gr, 13));'
'cg2r = sat16_i64(int64(bitsra(int32(cr_i) * int32(g2_i), 13)));'
'cg2i = sat16_i64(int64(bitsra(int32(ci_i) * int32(g2_i), 13)));'
'co_r = fi(int32(cr_i), 1, 16, 0); co_i = fi(int32(ci_i), 1, 16, 0);'
'r2_o = fi(r2, 1, 16, 0);'
'ur_o = fi(ur, 1, 16, 0); ui_o = fi(ui, 1, 16, 0);'
'vr_o = fi(vr, 1, 16, 0); vi_o = fi(vi, 1, 16, 0);'
'cg2r_o = fi(cg2r, 1, 16, 0); cg2i_o = fi(cg2i, 1, 16, 0);'
'end'
});
s6_regs = {'r_s6_cr','r_s6_ci','r_s6_r2','r_s6_ur','r_s6_ui','r_s6_vr','r_s6_vi','r_s6_g2r','r_s6_g2i'};
for idx = 1:numel(s6_regs)
    add_reg(dut, s6_regs{idx}, [455, 180 + 18*idx, 480, 195 + 18*idx]);
    add_line(dut, sprintf('S6_EnvAndDualWave/%d', idx), [s6_regs{idx} '/1'], 'autorouting', 'on');
end
add_line(dut, 'r_s5_cr/1',    'S6_EnvAndDualWave/1', 'autorouting', 'on');
add_line(dut, 'r_s5_ci/1',    'S6_EnvAndDualWave/2', 'autorouting', 'on');
add_line(dut, 'r_s5_g2/1',    'S6_EnvAndDualWave/3', 'autorouting', 'on');
add_line(dut, 'cfg_sh_s16/1', 'S6_EnvAndDualWave/4', 'autorouting', 'on');

% Stage 7: Pre-Multiplied Nonlinear Envelope Products (`10`-element complex vector of instantaneous nonlinear terms)
add_em_stage(dut, 'S7_NLProducts', [505, 200, 645, 340], {
'function [nl_re, nl_im] = S7_NLProducts(cr_i, ci_i, r2_i, ur_i, ui_i, vr_i, vi_i, cg2r_i, cg2i_i, cfg)'
'%#codegen'
'cr = int64(cr_i); ci = int64(ci_i); r2 = int64(r2_i);'
'ur = int64(ur_i); ui = int64(ui_i); vr = int64(vr_i); vi = int64(vi_i);'
'g2r = int64(cg2r_i); g2i = int64(cg2i_i);'
'th1 = int64(cfg(10)); th2 = int64(cfg(11));'
'e1 = r2 - th1; if e1 < int64(0), e1 = int64(0); end'
'e2 = r2 - th2; if e2 < int64(0), e2 = int64(0); end'
'nre = int32(zeros(10, 1)); nim = int32(zeros(10, 1));'
'% 1: c, 2: u, 3: v, 4: ce1, 5: ce2, 6: conj(c)*r2, 7: u*r2, 8: u*e1, 9: v*r2, 10: cg2*r2'
'nre(1) = int32(cr_i); nim(1) = int32(ci_i);'
'nre(2) = int32(ur_i); nim(2) = int32(ui_i);'
'nre(3) = int32(vr_i); nim(3) = int32(vi_i);'
'nre(4) = sat16_i64(int64(bitsra(int32(cr_i) * int32(e1), 13)));  nim(4) = sat16_i64(int64(bitsra(int32(ci_i) * int32(e1), 13)));'
'nre(5) = sat16_i64(int64(bitsra(int32(cr_i) * int32(e2), 13)));  nim(5) = sat16_i64(int64(bitsra(int32(ci_i) * int32(e2), 13)));'
'nre(6) = sat16_i64(int64(bitsra(int32(cr_i) * int32(r2_i), 13))); nim(6) = int32(-int64(sat16_i64(int64(bitsra(int32(ci_i) * int32(r2_i), 13)))));'
'nre(7) = sat16_i64(int64(bitsra(int32(ur_i) * int32(r2_i), 13))); nim(7) = sat16_i64(int64(bitsra(int32(ui_i) * int32(r2_i), 13)));'
'nre(8) = sat16_i64(int64(bitsra(int32(ur_i) * int32(e1), 13)));   nim(8) = sat16_i64(int64(bitsra(int32(ui_i) * int32(e1), 13)));'
'nre(9) = sat16_i64(int64(bitsra(int32(vr_i) * int32(r2_i), 13))); nim(9) = sat16_i64(int64(bitsra(int32(vi_i) * int32(r2_i), 13)));'
'nre(10)= sat16_i64(int64(bitsra(int32(cg2r_i)* int32(r2_i), 13))); nim(10)= sat16_i64(int64(bitsra(int32(cg2i_i)* int32(r2_i), 13)));'
'nl_re = fi(nre, 1, 16, 0);'
'nl_im = fi(nim, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s7_nr', [665, 235, 690, 255]);
add_reg(dut, 'r_s7_ni', [665, 285, 690, 305]);
for idx = 1:numel(s6_regs)
    add_line(dut, [s6_regs{idx} '/1'], sprintf('S7_NLProducts/%d', idx), 'autorouting', 'on');
end
add_line(dut, 'cfg_sh_s16/1',    'S7_NLProducts/10', 'autorouting', 'on');
add_line(dut, 'S7_NLProducts/1', 'r_s7_nr/1',        'autorouting', 'on');
add_line(dut, 'S7_NLProducts/2', 'r_s7_ni/1',        'autorouting', 'on');

% Stage 8: 8-Deep Shift-Register History & 24-Tap Dual-Wave Basis Assembly
add_em_stage(dut, 'S8_Basis24', [100, 370, 240, 470], {
'function [phi_re, phi_im] = S8_Basis24(nl_re, nl_im)'
'%#codegen'
'persistent hr hi'
'if isempty(hr), hr = fi(zeros(10, 7), 1, 16, 0); end'
'if isempty(hi), hi = fi(zeros(10, 7), 1, 16, 0); end'
'cur_r = [nl_re, hr];'
'cur_i = [nl_im, hi];'
'hr = cur_r(:, 1:7);'
'hi = cur_i(:, 1:7);'
'pre = int32(zeros(24, 1)); pim = int32(zeros(24, 1));'
'% 1..5: c[n - {0,1,2,4,7}]'
'dl_c = int32([1, 2, 3, 5, 8]);'
'for k = 1:5, pre(k) = int32(cur_r(1, dl_c(k))); pim(k) = int32(cur_i(1, dl_c(k))); end'
'% 6..9: ce1[n - {0,1,2,4}]'
'dl_e1 = int32([1, 2, 3, 5]);'
'for k = 1:4, pre(5+k) = int32(cur_r(4, dl_e1(k))); pim(5+k) = int32(cur_i(4, dl_e1(k))); end'
'% 10..12: ce2[n - {0,1,3}]'
'dl_e2 = int32([1, 2, 4]);'
'for k = 1:3, pre(9+k) = int32(cur_r(5, dl_e2(k))); pim(9+k) = int32(cur_i(5, dl_e2(k))); end'
'% 13..14: conj(c[n]), conj(c[n])*r2[n]'
'pre(13) = int32(cur_r(1, 1)); pim(13) = sat16_i64(-int64(cur_i(1, 1)));'
'pre(14) = int32(cur_r(6, 1)); pim(14) = int32(cur_i(6, 1));'
'% 15..17: u[n - {0,1,3}]'
'dl_u = int32([1, 2, 4]);'
'for k = 1:3, pre(14+k) = int32(cur_r(2, dl_u(k))); pim(14+k) = int32(cur_i(2, dl_u(k))); end'
'% 18..20: ur2[n], ur2[n-1], ue1[n]'
'pre(18) = int32(cur_r(7, 1)); pim(18) = int32(cur_i(7, 1));'
'pre(19) = int32(cur_r(7, 2)); pim(19) = int32(cur_i(7, 2));'
'pre(20) = int32(cur_r(8, 1)); pim(20) = int32(cur_i(8, 1));'
'% 21..23: v[n], vr2[n], vr2[n-1]'
'pre(21) = int32(cur_r(3, 1)); pim(21) = int32(cur_i(3, 1));'
'pre(22) = int32(cur_r(9, 1)); pim(22) = int32(cur_i(9, 1));'
'pre(23) = int32(cur_r(9, 2)); pim(23) = int32(cur_i(9, 2));'
'% 24: (c*|Gamma|^2)*r2'
'pre(24) = int32(cur_r(10,1)); pim(24) = int32(cur_i(10,1));'
'phi_re = fi(pre, 1, 16, 0);'
'phi_im = fi(pim, 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s8_pr', [260, 385, 285, 405]);
add_reg(dut, 'r_s8_pi', [260, 430, 285, 450]);
add_line(dut, 'r_s7_nr/1',    'S8_Basis24/1', 'autorouting', 'on');
add_line(dut, 'r_s7_ni/1',    'S8_Basis24/2', 'autorouting', 'on');
add_line(dut, 'S8_Basis24/1', 'r_s8_pr/1',    'autorouting', 'on');
add_line(dut, 'S8_Basis24/2', 'r_s8_pi/1',    'autorouting', 'on');

% Stage 9: 24 Parallel Complex FIR Products (`24 x 4 = 96` DSP48E2s)
add_em_stage(dut, 'S9_FIR24Prods', [310, 365, 430, 475], {
'function [prod_re, prod_im] = S9_FIR24Prods(phi_re, phi_im, wr, wi)'
'%#codegen'
'prod_re = fi(zeros(24, 1), 1, 34, 0);'
'prod_im = fi(zeros(24, 1), 1, 34, 0);'
'for k = 1:24'
'    pr  = int32(phi_re(k)); pi_v = int32(phi_im(k));'
'    wrk = int32(wr(k));     wik  = int32(wi(k));'
'    prod_re(k) = fi(int64(pr*wrk) - int64(pi_v*wik), 1, 34, 0);'
'    prod_im(k) = fi(int64(pr*wik) + int64(pi_v*wrk), 1, 34, 0);'
'end'
'end'
});
add_reg(dut, 'r_s9_pr', [450, 385, 475, 405]);
add_reg(dut, 'r_s9_pi', [450, 435, 475, 455]);
add_line(dut, 'r_s8_pr/1',       'S9_FIR24Prods/1', 'autorouting', 'on');
add_line(dut, 'r_s8_pi/1',       'S9_FIR24Prods/2', 'autorouting', 'on');
add_line(dut, 'w_lp_re_s16/1',   'S9_FIR24Prods/3', 'autorouting', 'on');
add_line(dut, 'w_lp_im_s16/1',   'S9_FIR24Prods/4', 'autorouting', 'on');
add_line(dut, 'S9_FIR24Prods/1', 'r_s9_pr/1',       'autorouting', 'on');
add_line(dut, 'S9_FIR24Prods/2', 'r_s9_pi/1',       'autorouting', 'on');

% Stage 10: 4-Way Group-of-6 Partial Accumulator Tree
add_em_stage(dut, 'S10_Tree4', [500, 365, 610, 475], {
'function [pr_part, pi_part] = S10_Tree4(prod_re, prod_im)'
'%#codegen'
'pr_part = fi(zeros(4, 1), 1, 38, 0);'
'pi_part = fi(zeros(4, 1), 1, 38, 0);'
'for g = 1:4'
'    b = (g - 1) * 6;'
'    sr = int64(prod_re(b+1)) + int64(prod_re(b+2)) + int64(prod_re(b+3)) + int64(prod_re(b+4)) + int64(prod_re(b+5)) + int64(prod_re(b+6));'
'    si = int64(prod_im(b+1)) + int64(prod_im(b+2)) + int64(prod_im(b+3)) + int64(prod_im(b+4)) + int64(prod_im(b+5)) + int64(prod_im(b+6));'
'    pr_part(g) = fi(sr, 1, 38, 0);'
'    pi_part(g) = fi(si, 1, 38, 0);'
'end'
'end'
});
add_reg(dut, 'r_s10_pr', [630, 385, 655, 405]);
add_reg(dut, 'r_s10_pi', [630, 435, 655, 455]);
add_line(dut, 'r_s9_pr/1',   'S10_Tree4/1', 'autorouting', 'on');
add_line(dut, 'r_s9_pi/1',   'S10_Tree4/2', 'autorouting', 'on');
add_line(dut, 'S10_Tree4/1', 'r_s10_pr/1',  'autorouting', 'on');
add_line(dut, 'S10_Tree4/2', 'r_s10_pi/1',  'autorouting', 'on');

% Stage 11: Final Sum, `>> 13` Truncation, & `int16` Saturation
add_em_stage(dut, 'S11_FinalOut', [680, 370, 790, 465], {
'function [yre, yim] = S11_FinalOut(pr_part, pi_part)'
'%#codegen'
'acc_r = int64(pr_part(1)) + int64(pr_part(2)) + int64(pr_part(3)) + int64(pr_part(4));'
'acc_i = int64(pi_part(1)) + int64(pi_part(2)) + int64(pi_part(3)) + int64(pi_part(4));'
'yre   = fi(sat16_i64(bitsra(acc_r, 13)), 1, 16, 0);'
'yim   = fi(sat16_i64(bitsra(acc_i, 13)), 1, 16, 0);'
'end'
});
add_reg(dut, 'r_s11_yr', [810, 385, 835, 405]);
add_reg(dut, 'r_s11_yi', [810, 435, 835, 455]);
add_line(dut, 'r_s10_pr/1',     'S11_FinalOut/1', 'autorouting', 'on');
add_line(dut, 'r_s10_pi/1',     'S11_FinalOut/2', 'autorouting', 'on');
add_line(dut, 'S11_FinalOut/1', 'r_s11_yr/1',     'autorouting', 'on');
add_line(dut, 'S11_FinalOut/2', 'r_s11_yi/1',     'autorouting', 'on');

add_block('simulink/Discrete/Delay', [dut '/Dly_Valid_11'], ...
    'DelayLength', num2str(L_PIPE), 'InitialCondition', 'false', 'Position', [540, 28, 605, 53]);
add_line(dut, 'valid_in/1', 'Dly_Valid_11/1', 'autorouting', 'on');

add_block('simulink/Sinks/Out1', [dut '/valid_out'],     'Position', [865,  32, 900,  50]);
add_block('simulink/Sinks/Out1', [dut '/y_dpd_re_s16'],  'Position', [865, 385, 900, 403]);
add_block('simulink/Sinks/Out1', [dut '/y_dpd_im_s16'],  'Position', [865, 435, 900, 453]);
add_line(dut, 'Dly_Valid_11/1', 'valid_out/1',    'autorouting', 'on');
add_line(dut, 'r_s11_yr/1',     'y_dpd_re_s16/1', 'autorouting', 'on');
add_line(dut, 'r_s11_yi/1',     'y_dpd_im_s16/1', 'autorouting', 'on');

for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('SELF_HEAL_LP_DPD_DUT/%d', k), 'autorouting', 'on');
end

outSinks = {'out_valid', 'out_dpd_re', 'out_dpd_im'};
for k = 1:3
    add_block('simulink/Sinks/To Workspace', [mdl '/' outSinks{k}], ...
        'VariableName', outSinks{k}, 'SaveFormat', 'Array', ...
        'Position', [820, 110 + 110*(k-1), 930, 136 + 110*(k-1)]);
    add_line(mdl, sprintf('SELF_HEAL_LP_DPD_DUT/%d', k), [outSinks{k} '/1'], 'autorouting', 'on');
end

save_system(mdl, slxPath);
fprintf('[Simulink-RFTwin] Saved model: %s\n', slxPath);

simOut = sim(mdl);
vOut = logical(simOut.get('out_valid'));
validIdx = find(vOut);
assert(numel(validIdx) == N_SAMPLES, sprintf('Valid count mismatch: got %d', numel(validIdx)));

sim_re = int16(simOut.get('out_dpd_re'));
sim_im = int16(simOut.get('out_dpd_im'));
sim_re = sim_re(validIdx);
sim_im = sim_im(validIdx);

diff_re = abs(int32(sim_re) - int32(gold_re));
diff_im = abs(int32(sim_im) - int32(gold_im));
maxDiff = int32(max([max(diff_re), max(diff_im)]));
nMismatches = int32(sum(diff_re > 0) + sum(diff_im > 0));

interleaved = reshape([sim_re.'; sim_im.'], 1, []);
crcHex = compute_crc32_hex(typecast(int16(interleaved), 'uint8'));

fprintf('[Simulink-RFTwin] Bit-Exact Check vs Python Q2.13: Mismatches = %d / %d (MaxDiff = %d, CRC-32 = %s)\n', ...
    nMismatches, N_SAMPLES * 2, maxDiff, crcHex);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink Self-Healing Load-Pull DPD bit-exact check FAILED!');

fprintf('[Simulink-RFTwin] Generating synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)...\n');
makehdl(dut, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', ...
    'GenerateHDLTestBench', 'off');

rtlMain = fullfile(hdlDir, mdl, 'SELF_HEAL_LP_DPD_DUT.v');
assert(exist(rtlMain, 'file') == 2, 'Generated Verilog top module missing!');
vFiles = dir(fullfile(hdlDir, mdl, '*.v'));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'SELF_HEAL_LP_DPD_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(L_PIPE), ...
    'initiation_interval_clocks', int32(1), ...
    'algorithmic_16x16_multipliers', int32(138), ...
    'hardware_dividers', int32(0), ...
    'total_samples_verified', int32(N_SAMPLES), ...
    'total_int16_words_verified', int32(N_SAMPLES * 2), ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff), ...
    'simulink_output_crc32_hex', crcHex);

fid = fopen(fullfile(exportDir, 'simulink_self_heal_verification.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-RFTwin] Stage 3 COMPLETE (0 mismatches, CRC %s, %d Verilog files)!\n', crcHex, numel(vFiles));

function add_reg(sys, nm, pos)
    add_block('simulink/Discrete/Delay', [sys '/' nm], ...
        'DelayLength', '1', 'InitialCondition', '0', 'Position', pos);
end

function add_em_stage(sys, nm, pos, linesCell)
    blk = [sys '/' nm];
    add_block('simulink/User-Defined Functions/MATLAB Function', blk, 'Position', pos);
    rt = sfroot;
    ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', blk);
    helpers = {
        ''
        'function y = sat16_i64(u)'
        'if u > int64(32767), y = int32(32767); elseif u < int64(-32768), y = int32(-32768); else, y = int32(u); end'
        'end'
    };
    ch.Script = strjoin([linesCell(:); helpers(:)], newline);
end

function hexStr = compute_crc32_hex(u8vec)
    crc = uint32(hex2dec('FFFFFFFF'));
    poly = uint32(hex2dec('EDB88320'));
    for idx = 1:numel(u8vec)
        crc = bitxor(crc, uint32(u8vec(idx)));
        for b = 1:8
            if bitand(crc, uint32(1)) ~= 0
                crc = bitxor(bitshift(crc, -1), poly);
            else
                crc = bitshift(crc, -1);
            end
        end
    end
    crc = bitxor(crc, uint32(hex2dec('FFFFFFFF')));
    hexStr = sprintf('0x%08X', crc);
end
