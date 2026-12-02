# R2 and R3: confirmatory regression experiments (written by scripts/regression/analyze_r2.py)

- seeds 1000-1179 (180 per condition); one-sided level 0.005 (two-sided 99% intervals); configuration sha256 258a0597b75d738a
- commits of the runs: c2f7029; environments (Python, PyTorch, NumPy): 3.10.12 / 2.14.1+cpu / 2.2.6
- folders read: 01_static, 02_rot_S1_w0.03, 02_rot_S2_w0.01, 02_rot_S2_w0.1, 03_rot2_S1_w0.01, 03_rot2_S2_w0.03
- folders in the results folder that are not part of the design (not read): none
- cut-off lines moved aside when a session resumed (the job was run again): none
- null pairs: 1080, all identical
- flagged runs (decision D9, any multiplier): static S2|600 C x4: 1; static S2|600 C x5.657: 2

## S1 (primary; Holm over the branch points)

### H3: rotation effect E > margin at the primary speed (positive control)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.03) | 0.090 | +0.440 [+0.380, +0.500] (sd 0.310) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.03) | 0.232 | +0.599 [+0.531, +0.668] (sd 0.354) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 (omega 0.03) | 0.102 | +0.346 [+0.327, +0.365] (sd 0.098) | yes | <1e-6 | 1 | support | supported | supported |

### H4: Delta_BA < margin (refresh does not help)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.090 | +0.007 [-0.020, +0.033] (sd 0.135) | no | <1e-6 | 1 | support | supported | supported |
| 600 | 0.232 | -0.021 [-0.034, -0.008] (sd 0.068) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 | 0.102 | -0.081 [-0.085, -0.076] (sd 0.023) | yes | <1e-6 | 1 | support | supported | supported |

### H2: Delta_CB > 0 (scale adaptation is needed)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.090 | -0.454 [-0.482, -0.426] (sd 0.146) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 600 | 0.232 | -0.076 [-0.094, -0.058] (sd 0.094) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 1500 | 0.102 | -0.025 [-0.027, -0.022] (sd 0.014) | yes | 1 | <1e-6 | refute | refuted | refuted |

### H3 at the secondary speed: E2 > margin (secondary) (no correction)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.01) | 0.090 | +0.126 [+0.103, +0.150] (sd 0.120) | yes | 4e-05 | 1 | support | supported | supported |
| 600 (omega 0.01) | 0.232 | +0.215 [+0.181, +0.249] (sd 0.173) | yes | 0.91 | 0.091 | — | undetermined | supported — SENSITIVE to the multipliers |
| 1500 (omega 0.01) | 0.102 | +0.287 [+0.268, +0.306] (sd 0.099) | yes | <1e-6 | 1 | support | supported | supported |

H2, regression part as a whole (S1): **refuted (tau=200: refuted; tau=600: refuted; tau=1500: refuted)** (best of three: refuted (tau=200: refuted; tau=600: refuted; tau=1500: refuted))

## S2 (secondary; no correction)

### H3: rotation effect E > margin at the primary speed (positive control)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.1) | 0.026 | +0.223 [+0.203, +0.243] (sd 0.104) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.1) | 0.123 | +0.281 [+0.258, +0.304] (sd 0.119) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 (omega 0.01) | 0.071 | +0.112 [+0.072, +0.152] (sd 0.206) | yes | 0.0041 | 1 | support | supported | undetermined — SENSITIVE to the multipliers |

### H4: Delta_BA < margin (refresh does not help)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.026 | +0.021 [+0.009, +0.032] (sd 0.059) | yes | 0.1 | 0.9 | — | undetermined | undetermined |
| 600 | 0.123 | -0.002 [-0.016, +0.012] (sd 0.074) | no | <1e-6 | 1 | support | supported | supported |
| 1500 | 0.071 | -0.050 [-0.055, -0.044] (sd 0.028) | yes | <1e-6 | 1 | support | supported | supported; not interpreted |

### H2: Delta_CB > 0 (scale adaptation is needed)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.026 | -0.414 [-0.426, -0.401] (sd 0.062) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 600 | 0.123 | -0.308 [-0.433, -0.184] (sd 0.642) | yes | — | — | — | undetermined (diverged or non-finite runs) | refuted — SENSITIVE to the multipliers |
| 1500 | 0.071 | -0.022 [-0.028, -0.017] (sd 0.029) | yes | 1 | <1e-6 | refute | refuted | refuted |

### H3 at the secondary speed: E2 > margin (secondary) (no correction)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.03) | 0.026 | +0.082 [+0.067, +0.096] (sd 0.073) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.03) | 0.123 | +0.038 [+0.011, +0.065] (sd 0.137) | yes | 1 | <1e-6 | refute | refuted | undetermined — SENSITIVE to the multipliers |

## Manipulation check (log10 kappa of B minus A at the last call; passes when the lower limit is above 0)

| condition | no rotation (R2) | primary speed (R3) | secondary speed (R3) |
|---|---|---|---|
| S1|200 | -0.192 [-0.209, -0.175] (sd 0.086) | -0.066 [-0.078, -0.055] (sd 0.058) — fails (omega 0.03) | +0.595 [+0.581, +0.608] (sd 0.070) — passes (omega 0.01) |
| S1|600 | +0.407 [+0.363, +0.451] (sd 0.227) | -0.073 [-0.087, -0.060] (sd 0.069) — fails (omega 0.03) | +0.585 [+0.571, +0.600] (sd 0.074) — passes (omega 0.01) |
| S1|1500 | -0.073 [-0.088, -0.057] (sd 0.081) | -0.043 [-0.054, -0.033] (sd 0.055) — fails (omega 0.03) | +0.579 [+0.561, +0.596] (sd 0.090) — passes (omega 0.01) |
| S2|200 | -0.087 [-0.101, -0.073] (sd 0.073) | +0.015 [+0.006, +0.023] (sd 0.044) — passes (omega 0.1) | +0.244 [+0.231, +0.258] (sd 0.070) — passes (omega 0.03) |
| S2|600 | +0.422 [+0.400, +0.444] (sd 0.112) | +0.013 [+0.006, +0.021] (sd 0.040) — passes (omega 0.1) | +0.248 [+0.235, +0.261] (sd 0.068) — passes (omega 0.03) |
| S2|1500 | -0.044 [-0.060, -0.028] (sd 0.083) | +0.796 [+0.775, +0.816] (sd 0.105) — passes (omega 0.01) | — |

## 'Refresh helps because it tracks the curvature' (decision D14: the check passed in R1 and in R3, and H3 is supported)

| condition | primary speed | secondary speed |
|---|---|---|
| S1|200 | not said (R1 check failed, R3 check failed) | may be said (R1 check passed, R3 check passed) |
| S1|600 | not said (R1 check failed, R3 check failed) | not said (R1 check passed, R3 check passed) |
| S1|1500 | not said (R1 check failed, R3 check failed) | may be said (R1 check passed, R3 check passed) |
| S2|200 | not said (R1 check failed, R3 check passed) | may be said (R1 check passed, R3 check passed) |
| S2|600 | not said (R1 check failed, R3 check passed) | not said (R1 check passed, R3 check passed) |
| S2|1500 | may be said (R1 check passed, R3 check passed) | — |

## Multipliers: mean M of each arm at main / sqrt 2, main and main * sqrt 2 (decision D11)

| condition | arm | main | best of three | mean M at the three multipliers |
|---|---|---|---|---|
| S1|200 | static A | x4 | x4 | x2.828: -0.062; x4: -0.082; x5.657: +0.099 |
| S1|200 | static B | x2 | x2.828 | x1.414: +0.046; x2: -0.076; x2.828: -0.093 |
| S1|200 | static C | x5.657 | x5.657 | x4: -0.469; x5.657: -0.530; x8: -0.457 |
| S1|200 | rot A | x4 | x4 | x2.828: +0.377; x4: +0.234; x5.657: +0.314 |
| S1|200 | rot B | x4 | x4 | x2.828: +0.695; x4: +0.681; x5.657: +0.742 |
| S1|200 | rot2 A | x2.828 | x4 | x2: +0.133; x2.828: -0.027; x4: -0.028 |
| S1|200 | rot2 B | x2 | x2.828 | x1.414: +0.217; x2: +0.106; x2.828: +0.105 |
| S1|600 | static A | x0.7071 | x1 | x0.5: -0.883; x0.7071: -0.962; x1: -0.982 |
| S1|600 | static B | x0.5 | x0.7071 | x0.3536: -0.913; x0.5: -0.983; x0.7071: -1.004 |
| S1|600 | static C | x1 | x1.414 | x0.7071: -0.969; x1: -1.059; x1.414: -1.072 |
| S1|600 | rot A | x2 | x2 | x1.414: -0.270; x2: -0.425; x2.828: -0.412 |
| S1|600 | rot B | x2 | x2.828 | x1.414: +0.217; x2: +0.153; x2.828: +0.130 |
| S1|600 | rot2 A | x1 | x1.414 | x0.7071: -0.558; x1: -0.817; x1.414: -0.858 |
| S1|600 | rot2 B | x1 | x1 | x0.7071: -0.499; x1: -0.624; x1.414: -0.618 |
| S1|1500 | static A | x0.0625 | x0.0625 | x0.04419: -2.698; x0.0625: -2.749; x0.08839: -2.731 |
| S1|1500 | static B | x0.04419 | x0.04419 | x0.03125: -2.789; x0.04419: -2.830; x0.0625: -2.807 |
| S1|1500 | static C | x0.0625 | x0.0625 | x0.04419: -2.835; x0.0625: -2.854; x0.08839: -2.815 |
| S1|1500 | rot A | x0.125 | x0.125 | x0.08839: -2.274; x0.125: -2.357; x0.1768: -2.347 |
| S1|1500 | rot B | x0.08839 | x0.08839 | x0.0625: -2.050; x0.08839: -2.091; x0.125: -2.085 |
| S1|1500 | rot2 A | x0.1768 | x0.1768 | x0.125: -2.397; x0.1768: -2.405; x0.25: -2.345 |
| S1|1500 | rot2 B | x0.125 | x0.125 | x0.08839: -2.147; x0.125: -2.199; x0.1768: -2.196 |
| S2|200 | static A | x5.657 | x5.657 | x4: +0.245; x5.657: +0.154; x8: +0.243 |
| S2|200 | static B | x4 | x4 | x2.828: +0.298; x4: +0.175; x5.657: +0.207 |
| S2|200 | static C | x8 | x8 | x5.657: -0.009; x8: -0.239; x11.31: -0.234 |
| S2|200 | rot A | x2.828 | x2.828 | x2: +1.532; x2.828: +1.387; x4: +1.396 |
| S2|200 | rot B | x1.414 | x1.414 | x1: +1.666; x1.414: +1.630; x2: +1.711 |
| S2|200 | rot2 A | x5.657 | x5.657 | x4: +0.544; x5.657: +0.344; x8: +0.371 |
| S2|200 | rot2 B | x4 | x5.657 | x2.828: +0.586; x4: +0.447; x5.657: +0.433 |
| S2|600 | static A | x2 | x2.828 | x1.414: -0.410; x2: -0.528; x2.828: -0.575 |
| S2|600 | static B | x2 | x2 | x1.414: -0.468; x2: -0.530; x2.828: -0.512 |
| S2|600 | static C | x4 | x2.828 | x2.828: -0.728; x4: -0.839; x5.657: -0.759 |
| S2|600 | rot A | x2 | x2 | x1.414: +0.948; x2: +0.840; x2.828: +0.880 |
| S2|600 | rot B | x0.7071 | x1 | x0.5: +1.214; x0.7071: +1.119; x1: +1.112 |
| S2|600 | rot2 A | x2.828 | x4 | x2: +0.156; x2.828: -0.167; x4: -0.288 |
| S2|600 | rot2 B | x2.828 | x2.828 | x2: -0.024; x2.828: -0.131; x4: -0.126 |
| S2|1500 | static A | x0.08839 | x0.08839 | x0.0625: -2.616; x0.08839: -2.629; x0.125: -2.593 |
| S2|1500 | static B | x0.0625 | x0.0625 | x0.04419: -2.671; x0.0625: -2.679; x0.08839: -2.637 |
| S2|1500 | static C | x0.0625 | x0.0625 | x0.04419: -2.666; x0.0625: -2.701; x0.08839: -2.684 |
| S2|1500 | rot A | x0.125 | x0.125 | x0.08839: -2.226; x0.125: -2.274; x0.1768: -2.267 |
| S2|1500 | rot B | x0.08839 | x0.125 | x0.0625: -2.141; x0.08839: -2.211; x0.125: -2.234 |

## Secondary numbers (not used in any judgement)

| condition | Delta_BA at x1 | Delta_CB at x1 | basis value B_id - A | margin if recomputed | reset effect B_cal - B |
|---|---|---|---|---|---|
| S1|200 | -0.233 [-0.247, -0.220] (sd 0.068) | +0.377 [+0.369, +0.385] (sd 0.039) | +0.221 [+0.205, +0.236] (sd 0.079) | 0.104 (fixed: 0.090) | -0.063 [-0.068, -0.058] (sd 0.027) |
| S1|600 | +0.014 [-0.005, +0.032] (sd 0.094) | -0.090 [-0.121, -0.059] (sd 0.161) | +0.466 [+0.450, +0.482] (sd 0.085) | 0.227 (fixed: 0.232) | +0.001 [-0.001, +0.004] (sd 0.014) |
| S1|1500 | +0.097 [+0.092, +0.101] (sd 0.025) | -0.028 [-0.036, -0.019] (sd 0.045) | +0.207 [+0.199, +0.214] (sd 0.040) | 0.100 (fixed: 0.102) | -0.026 [-0.028, -0.024] (sd 0.011) |
| S2|200 | -0.203 [-0.211, -0.195] (sd 0.041) | +0.400 [+0.394, +0.407] (sd 0.032) | +0.106 [+0.092, +0.120] (sd 0.073) | 0.048 (fixed: 0.026) | -0.011 [-0.016, -0.005] (sd 0.029) |
| S2|600 | -0.099 [-0.111, -0.086] (sd 0.064) | +0.210 [+0.191, +0.230] (sd 0.101) | +0.235 [+0.215, +0.254] (sd 0.101) | 0.110 (fixed: 0.123) | +0.039 [+0.034, +0.045] (sd 0.029) |
| S2|1500 | +0.108 [+0.102, +0.113] (sd 0.029) | -0.019 [-0.029, -0.009] (sd 0.053) | +0.144 [+0.137, +0.151] (sd 0.036) | 0.070 (fixed: 0.071) | -0.021 [-0.027, -0.014] (sd 0.035) |

Final excess loss (log10) instead of M, at the main multipliers:

| condition | Delta_BA | Delta_CB | effect (primary speed) | effect (secondary speed) |
|---|---|---|---|---|
| S1|200 | -0.129 [-0.142, -0.116] (sd 0.066) | -0.451 [-0.474, -0.427] (sd 0.120) | +2.146 [+2.002, +2.290] (sd 0.743) | +0.490 [+0.427, +0.553] (sd 0.325) |
| S1|600 | -0.053 [-0.102, -0.005] (sd 0.251) | +0.230 [+0.136, +0.325] (sd 0.486) | +1.917 [+1.775, +2.058] (sd 0.729) | +1.423 [+1.282, +1.563] (sd 0.724) |
| S1|1500 | -0.097 [-0.107, -0.087] (sd 0.051) | -0.037 [-0.041, -0.032] (sd 0.023) | +0.728 [+0.680, +0.776] (sd 0.248) | +0.593 [+0.557, +0.630] (sd 0.188) |
| S2|200 | -0.057 [-0.066, -0.047] (sd 0.047) | -0.580 [-0.603, -0.558] (sd 0.118) | +0.366 [+0.309, +0.422] (sd 0.291) | +0.154 [+0.110, +0.199] (sd 0.231) |
| S2|600 | +0.009 [+0.000, +0.019] (sd 0.047) | -0.295 [-0.322, -0.269] (sd 0.135) | -0.004 [-0.058, +0.051] (sd 0.283) | +0.226 [+0.169, +0.283] (sd 0.294) |
| S2|1500 | -0.053 [-0.064, -0.043] (sd 0.053) | +0.042 [+0.036, +0.048] (sd 0.032) | +0.336 [+0.285, +0.387] (sd 0.261) | — |
