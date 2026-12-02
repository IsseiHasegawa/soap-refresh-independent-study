> 探索 X1b（seed 200〜379）の出力。登録した解析の関数（`analyze_r2.py`）を新しい seed に当てはめたもので、確認実験（事前登録の後の確認）ではない。下の英語の見出しは、関数がそのまま書いたもの。

# R2 and R3: confirmatory regression experiments (written by scripts/regression/analyze_r2.py)

- seeds 200-379 (180 per condition); one-sided level 0.005 (two-sided 99% intervals); configuration sha256 1571a88e36f5878e
- commits of the runs: aa09a63; environments (Python, PyTorch, NumPy): 3.10.12 / 2.14.1+cpu / 2.2.6
- folders read: 01_static, 02_rot_S1_w0.03, 02_rot_S2_w0.01, 02_rot_S2_w0.1, 03_rot2_S1_w0.01, 03_rot2_S2_w0.03
- folders in the results folder that are not part of the design (not read): none
- cut-off lines moved aside when a session resumed (the job was run again): none
- null pairs: 1080, all identical
- flagged runs (decision D9, any multiplier): static S2|600 C x5.657: 1

## S1 (primary; Holm over the branch points)

### H3: rotation effect E > margin at the primary speed (positive control)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.03) | 0.090 | +0.446 [+0.381, +0.511] (sd 0.333) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.03) | 0.232 | +0.585 [+0.519, +0.651] (sd 0.340) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 (omega 0.03) | 0.102 | +0.357 [+0.338, +0.377] (sd 0.101) | yes | <1e-6 | 1 | support | supported | supported |

### H4: Delta_BA < margin (refresh does not help)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.090 | +0.017 [-0.010, +0.043] (sd 0.135) | no | <1e-6 | 1 | support | supported | supported |
| 600 | 0.232 | -0.031 [-0.042, -0.019] (sd 0.061) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 | 0.102 | -0.082 [-0.086, -0.077] (sd 0.024) | yes | <1e-6 | 1 | support | supported | supported |

### H2: Delta_CB > 0 (scale adaptation is needed)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.090 | -0.474 [-0.500, -0.447] (sd 0.138) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 600 | 0.232 | -0.062 [-0.083, -0.041] (sd 0.107) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 1500 | 0.102 | -0.023 [-0.026, -0.021] (sd 0.014) | yes | 1 | <1e-6 | refute | refuted | refuted |

### H3 at the secondary speed: E2 > margin (secondary) (no correction)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.01) | 0.090 | +0.115 [+0.091, +0.138] (sd 0.121) | yes | 0.0037 | 1 | support | supported | supported |
| 600 (omega 0.01) | 0.232 | +0.208 [+0.175, +0.241] (sd 0.170) | yes | 0.97 | 0.031 | — | undetermined | undetermined |
| 1500 (omega 0.01) | 0.102 | +0.295 [+0.276, +0.313] (sd 0.096) | yes | <1e-6 | 1 | support | supported | supported |

H2, regression part as a whole (S1): **refuted (tau=200: refuted; tau=600: refuted; tau=1500: refuted)** (best of three: refuted (tau=200: refuted; tau=600: refuted; tau=1500: refuted))

## S2 (secondary; no correction)

### H3: rotation effect E > margin at the primary speed (positive control)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.1) | 0.026 | +0.232 [+0.212, +0.252] (sd 0.104) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.1) | 0.123 | +0.255 [+0.228, +0.283] (sd 0.143) | yes | <1e-6 | 1 | support | supported | supported |
| 1500 (omega 0.01) | 0.071 | +0.132 [+0.098, +0.167] (sd 0.179) | yes | 3.8e-06 | 1 | support | supported | undetermined — SENSITIVE to the multipliers |

### H4: Delta_BA < margin (refresh does not help)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.026 | +0.016 [+0.005, +0.027] (sd 0.056) | yes | 0.0068 | 0.99 | — | undetermined | undetermined |
| 600 | 0.123 | +0.005 [-0.012, +0.021] (sd 0.086) | no | <1e-6 | 1 | support | supported | supported |
| 1500 | 0.071 | -0.052 [-0.057, -0.046] (sd 0.028) | yes | <1e-6 | 1 | support | supported | supported; not interpreted |

### H2: Delta_CB > 0 (scale adaptation is needed)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 | 0.026 | -0.417 [-0.431, -0.404] (sd 0.068) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 600 | 0.123 | -0.310 [-0.387, -0.233] (sd 0.397) | yes | 1 | <1e-6 | refute | refuted | refuted |
| 1500 | 0.071 | -0.024 [-0.029, -0.018] (sd 0.028) | yes | 1 | <1e-6 | refute | refuted | refuted |

### H3 at the secondary speed: E2 > margin (secondary) (no correction)

| tau | margin | mean [99% CI] (sd) | differs from 0 | p support | p refute | passes | judgement | best of three |
|---|---|---|---|---|---|---|---|---|
| 200 (omega 0.03) | 0.026 | +0.080 [+0.067, +0.092] (sd 0.064) | yes | <1e-6 | 1 | support | supported | supported |
| 600 (omega 0.03) | 0.123 | +0.043 [+0.020, +0.066] (sd 0.119) | yes | 1 | <1e-6 | refute | refuted | refuted |

## Manipulation check (log10 kappa of B minus A at the last call; passes when the lower limit is above 0)

| condition | no rotation (R2) | primary speed (R3) | secondary speed (R3) |
|---|---|---|---|
| S1|200 | -0.197 [-0.215, -0.179] (sd 0.091) | -0.076 [-0.089, -0.064] (sd 0.064) — fails (omega 0.03) | +0.589 [+0.578, +0.601] (sd 0.061) — passes (omega 0.01) |
| S1|600 | +0.381 [+0.343, +0.420] (sd 0.197) | -0.072 [-0.086, -0.057] (sd 0.075) — fails (omega 0.03) | +0.586 [+0.572, +0.600] (sd 0.073) — passes (omega 0.01) |
| S1|1500 | -0.078 [-0.094, -0.063] (sd 0.079) | -0.042 [-0.053, -0.031] (sd 0.056) — fails (omega 0.03) | +0.568 [+0.552, +0.584] (sd 0.083) — passes (omega 0.01) |
| S2|200 | -0.100 [-0.111, -0.089] (sd 0.059) | +0.008 [+0.000, +0.016] (sd 0.040) — passes (omega 0.1) | +0.243 [+0.232, +0.255] (sd 0.060) — passes (omega 0.03) |
| S2|600 | +0.412 [+0.391, +0.433] (sd 0.111) | +0.015 [+0.008, +0.023] (sd 0.038) — passes (omega 0.1) | +0.242 [+0.230, +0.254] (sd 0.062) — passes (omega 0.03) |
| S2|1500 | -0.049 [-0.066, -0.031] (sd 0.090) | +0.805 [+0.788, +0.823] (sd 0.090) — passes (omega 0.01) | — |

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
| S1|200 | static A | x4 | x4 | x2.828: -0.056; x4: -0.076; x5.657: +0.096 |
| S1|200 | static B | x2 | x2.828 | x1.414: +0.070; x2: -0.060; x2.828: -0.084 |
| S1|200 | static C | x5.657 | x5.657 | x4: -0.460; x5.657: -0.533; x8: -0.468 |
| S1|200 | rot A | x4 | x4 | x2.828: +0.382; x4: +0.237; x5.657: +0.310 |
| S1|200 | rot B | x4 | x4 | x2.828: +0.742; x4: +0.700; x5.657: +0.752 |
| S1|200 | rot2 A | x2.828 | x4 | x2: +0.152; x2.828: -0.015; x4: -0.022 |
| S1|200 | rot2 B | x2 | x2.828 | x1.414: +0.230; x2: +0.116; x2.828: +0.110 |
| S1|600 | static A | x0.7071 | x1 | x0.5: -0.870; x0.7071: -0.943; x1: -0.962 |
| S1|600 | static B | x0.5 | x0.7071 | x0.3536: -0.911; x0.5: -0.973; x0.7071: -0.988 |
| S1|600 | static C | x1 | x1.414 | x0.7071: -0.956; x1: -1.035; x1.414: -1.043 |
| S1|600 | rot A | x2 | x2 | x1.414: -0.248; x2: -0.405; x2.828: -0.401 |
| S1|600 | rot B | x2 | x2.828 | x1.414: +0.195; x2: +0.149; x2.828: +0.129 |
| S1|600 | rot2 A | x1 | x1.414 | x0.7071: -0.518; x1: -0.784; x1.414: -0.832 |
| S1|600 | rot2 B | x1 | x1 | x0.7071: -0.481; x1: -0.606; x1.414: -0.605 |
| S1|1500 | static A | x0.0625 | x0.0625 | x0.04419: -2.699; x0.0625: -2.749; x0.08839: -2.731 |
| S1|1500 | static B | x0.04419 | x0.04419 | x0.03125: -2.790; x0.04419: -2.831; x0.0625: -2.808 |
| S1|1500 | static C | x0.0625 | x0.0625 | x0.04419: -2.835; x0.0625: -2.854; x0.08839: -2.816 |
| S1|1500 | rot A | x0.125 | x0.125 | x0.08839: -2.274; x0.125: -2.354; x0.1768: -2.344 |
| S1|1500 | rot B | x0.08839 | x0.08839 | x0.0625: -2.043; x0.08839: -2.078; x0.125: -2.072 |
| S1|1500 | rot2 A | x0.1768 | x0.1768 | x0.125: -2.406; x0.1768: -2.408; x0.25: -2.342 |
| S1|1500 | rot2 B | x0.125 | x0.125 | x0.08839: -2.149; x0.125: -2.195; x0.1768: -2.189 |
| S2|200 | static A | x5.657 | x5.657 | x4: +0.231; x5.657: +0.146; x8: +0.243 |
| S2|200 | static B | x4 | x4 | x2.828: +0.283; x4: +0.162; x5.657: +0.208 |
| S2|200 | static C | x8 | x8 | x5.657: -0.032; x8: -0.255; x11.31: -0.235 |
| S2|200 | rot A | x2.828 | x2.828 | x2: +1.513; x2.828: +1.379; x4: +1.397 |
| S2|200 | rot B | x1.414 | x1.414 | x1: +1.652; x1.414: +1.627; x2: +1.717 |
| S2|200 | rot2 A | x5.657 | x5.657 | x4: +0.525; x5.657: +0.334; x8: +0.364 |
| S2|200 | rot2 B | x4 | x5.657 | x2.828: +0.567; x4: +0.430; x5.657: +0.423 |
| S2|600 | static A | x2 | x2.828 | x1.414: -0.450; x2: -0.551; x2.828: -0.582 |
| S2|600 | static B | x2 | x2 | x1.414: -0.498; x2: -0.546; x2.828: -0.518 |
| S2|600 | static C | x4 | x4 | x2.828: -0.769; x4: -0.856; x5.657: -0.749 |
| S2|600 | rot A | x2 | x2 | x1.414: +0.898; x2: +0.822; x2.828: +0.873 |
| S2|600 | rot B | x0.7071 | x0.7071 | x0.5: +1.155; x0.7071: +1.082; x1: +1.090 |
| S2|600 | rot2 A | x2.828 | x4 | x2: +0.088; x2.828: -0.208; x4: -0.304 |
| S2|600 | rot2 B | x2.828 | x2.828 | x2: -0.067; x2.828: -0.161; x4: -0.144 |
| S2|1500 | static A | x0.08839 | x0.08839 | x0.0625: -2.651; x0.08839: -2.664; x0.125: -2.625 |
| S2|1500 | static B | x0.0625 | x0.0625 | x0.04419: -2.709; x0.0625: -2.715; x0.08839: -2.672 |
| S2|1500 | static C | x0.0625 | x0.0625 | x0.04419: -2.705; x0.0625: -2.739; x0.08839: -2.720 |
| S2|1500 | rot A | x0.125 | x0.125 | x0.08839: -2.304; x0.125: -2.353; x0.1768: -2.343 |
| S2|1500 | rot B | x0.08839 | x0.125 | x0.0625: -2.207; x0.08839: -2.273; x0.125: -2.288 |

## Secondary numbers (not used in any judgement)

| condition | Delta_BA at x1 | Delta_CB at x1 | basis value B_id - A | margin if recomputed | reset effect B_cal - B |
|---|---|---|---|---|---|
| S1|200 | -0.223 [-0.236, -0.210] (sd 0.067) | +0.374 [+0.367, +0.381] (sd 0.038) | +0.220 [+0.204, +0.235] (sd 0.080) | 0.104 (fixed: 0.090) | -0.064 [-0.070, -0.059] (sd 0.030) |
| S1|600 | +0.005 [-0.015, +0.024] (sd 0.102) | -0.079 [-0.112, -0.045] (sd 0.171) | +0.445 [+0.427, +0.463] (sd 0.093) | 0.216 (fixed: 0.232) | +0.001 [-0.001, +0.003] (sd 0.012) |
| S1|1500 | +0.096 [+0.091, +0.101] (sd 0.025) | -0.029 [-0.038, -0.020] (sd 0.046) | +0.208 [+0.200, +0.215] (sd 0.039) | 0.101 (fixed: 0.102) | -0.025 [-0.027, -0.023] (sd 0.011) |
| S2|200 | -0.208 [-0.216, -0.200] (sd 0.043) | +0.406 [+0.400, +0.413] (sd 0.033) | +0.102 [+0.088, +0.115] (sd 0.070) | 0.046 (fixed: 0.026) | -0.015 [-0.020, -0.009] (sd 0.027) |
| S2|600 | -0.088 [-0.102, -0.074] (sd 0.073) | +0.188 [+0.163, +0.213] (sd 0.127) | +0.234 [+0.213, +0.255] (sd 0.108) | 0.109 (fixed: 0.123) | +0.040 [+0.035, +0.045] (sd 0.026) |
| S2|1500 | +0.109 [+0.103, +0.114] (sd 0.027) | -0.016 [-0.026, -0.007] (sd 0.050) | +0.149 [+0.141, +0.156] (sd 0.037) | 0.072 (fixed: 0.071) | -0.021 [-0.028, -0.014] (sd 0.035) |

Final excess loss (log10) instead of M, at the main multipliers:

| condition | Delta_BA | Delta_CB | effect (primary speed) | effect (secondary speed) |
|---|---|---|---|---|
| S1|200 | -0.115 [-0.128, -0.102] (sd 0.067) | -0.475 [-0.500, -0.451] (sd 0.125) | +2.199 [+2.059, +2.340] (sd 0.723) | +0.437 [+0.366, +0.508] (sd 0.367) |
| S1|600 | -0.089 [-0.140, -0.038] (sd 0.264) | +0.279 [+0.169, +0.389] (sd 0.567) | +1.950 [+1.804, +2.096] (sd 0.751) | +1.436 [+1.264, +1.607] (sd 0.884) |
| S1|1500 | -0.102 [-0.113, -0.092] (sd 0.052) | -0.039 [-0.043, -0.034] (sd 0.024) | +0.782 [+0.735, +0.828] (sd 0.238) | +0.610 [+0.570, +0.651] (sd 0.208) |
| S2|200 | -0.051 [-0.060, -0.043] (sd 0.043) | -0.598 [-0.621, -0.574] (sd 0.123) | +0.374 [+0.320, +0.428] (sd 0.277) | +0.167 [+0.127, +0.207] (sd 0.206) |
| S2|600 | +0.002 [-0.007, +0.011] (sd 0.045) | -0.300 [-0.327, -0.273] (sd 0.139) | -0.009 [-0.063, +0.045] (sd 0.280) | +0.211 [+0.170, +0.253] (sd 0.213) |
| S2|1500 | -0.056 [-0.067, -0.045] (sd 0.057) | +0.040 [+0.034, +0.046] (sd 0.033) | +0.373 [+0.324, +0.423] (sd 0.256) | — |
