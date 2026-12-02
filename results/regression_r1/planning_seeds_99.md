# Seeds needed for the confirmatory regression tests (planning arithmetic on the pilot R1; not a result)

Simulated power (100000 draws per point), target 0.9. alpha is one-sided; "/3" is the strictest step of Holm over three tests. "cautious" multiplies the pilot sd by 1.279 (chi2_0.05(29) = 17.71, simulated) and moves the mean to the unfavourable end of the pilot's 95% interval. "—": the assumed mean is on the wrong side of the bound, or more than 1024 seeds.

| test | condition | bound | R1 mean [95% CI] | R1 sd | scenario | assumed mean | 0.005 | 0.005/3 |
|---|---|---|---|---|---|---|---|---|
| H4: Delta_BA < margin | S1|200 | 0.090 | -0.004 [-0.047, +0.038] | 0.114 | as R1 | +0.000 | 27 | 33 |
| H4: Delta_BA < margin | S1|200 | 0.090 | -0.004 [-0.047, +0.038] | 0.114 | cautious | +0.038 | 119 | 142 |
| H2: Delta_CB < margin | S1|200 | 0.090 | -0.455 [-0.502, -0.408] | 0.125 | as R1 | +0.000 | 32 | 39 |
| H2: Delta_CB < margin | S1|200 | 0.090 | -0.455 [-0.502, -0.408] | 0.125 | cautious | +0.000 | 51 | 61 |
| H2: Delta_CB < 0 | S1|200 | 0.000 | -0.455 [-0.502, -0.408] | 0.125 | as R1 | -0.455 | 5 | 6 |
| H2: Delta_CB < 0 | S1|200 | 0.000 | -0.455 [-0.502, -0.408] | 0.125 | cautious | -0.408 | 6 | 7 |
| H3: rotation effect > margin | S1|200 | 0.090 | +0.435 [+0.307, +0.563] | 0.343 | as R1 | +0.435 | 19 | 23 |
| H3: rotation effect > margin | S1|200 | 0.090 | +0.435 [+0.307, +0.563] | 0.343 | cautious | +0.307 | 65 | 78 |
| H4: Delta_BA < margin | S1|600 | 0.232 | -0.012 [-0.033, +0.010] | 0.057 | as R1 | +0.000 | 5 | 5 |
| H4: Delta_BA < margin | S1|600 | 0.232 | -0.012 [-0.033, +0.010] | 0.057 | cautious | +0.010 | 5 | 7 |
| H2: Delta_CB < margin | S1|600 | 0.232 | -0.075 [-0.106, -0.044] | 0.083 | as R1 | +0.000 | 6 | 7 |
| H2: Delta_CB < margin | S1|600 | 0.232 | -0.075 [-0.106, -0.044] | 0.083 | cautious | +0.000 | 7 | 8 |
| H2: Delta_CB < 0 | S1|600 | 0.000 | -0.075 [-0.106, -0.044] | 0.083 | as R1 | -0.075 | 22 | 27 |
| H2: Delta_CB < 0 | S1|600 | 0.000 | -0.075 [-0.106, -0.044] | 0.083 | cautious | -0.044 | 91 | 109 |
| H3: rotation effect > margin | S1|600 | 0.232 | +0.570 [+0.460, +0.680] | 0.294 | as R1 | +0.570 | 15 | 18 |
| H3: rotation effect > margin | S1|600 | 0.232 | +0.570 [+0.460, +0.680] | 0.294 | cautious | +0.460 | 44 | 53 |
| H4: Delta_BA < margin | S1|1500 | 0.102 | -0.082 [-0.090, -0.074] | 0.021 | as R1 | +0.000 | 4 | 5 |
| H4: Delta_BA < margin | S1|1500 | 0.102 | -0.082 [-0.090, -0.074] | 0.021 | cautious | +0.000 | 5 | 6 |
| H2: Delta_CB < margin | S1|1500 | 0.102 | -0.021 [-0.027, -0.016] | 0.014 | as R1 | +0.000 | 4 | 4 |
| H2: Delta_CB < margin | S1|1500 | 0.102 | -0.021 [-0.027, -0.016] | 0.014 | cautious | +0.000 | 4 | 5 |
| H2: Delta_CB < 0 | S1|1500 | 0.000 | -0.021 [-0.027, -0.016] | 0.014 | as R1 | -0.021 | 10 | 12 |
| H2: Delta_CB < 0 | S1|1500 | 0.000 | -0.021 [-0.027, -0.016] | 0.014 | cautious | -0.016 | 22 | 26 |
| H3: rotation effect > margin | S1|1500 | 0.102 | +0.358 [+0.329, +0.386] | 0.076 | as R1 | +0.358 | 5 | 6 |
| H3: rotation effect > margin | S1|1500 | 0.102 | +0.358 [+0.329, +0.386] | 0.076 | cautious | +0.329 | 7 | 8 |
| H4: Delta_BA < margin | S2|200 | 0.026 | +0.019 [-0.004, +0.043] | 0.062 | as R1 | +0.019 | — | — |
| H4: Delta_BA < margin | S2|200 | 0.026 | +0.019 [-0.004, +0.043] | 0.062 | cautious | +0.043 | — | — |
| H2: Delta_CB < margin | S2|200 | 0.026 | -0.443 [-0.469, -0.417] | 0.069 | as R1 | +0.000 | 108 | 129 |
| H2: Delta_CB < margin | S2|200 | 0.026 | -0.443 [-0.469, -0.417] | 0.069 | cautious | +0.000 | 175 | 210 |
| H2: Delta_CB < 0 | S2|200 | 0.000 | -0.443 [-0.469, -0.417] | 0.069 | as R1 | -0.443 | 4 | 4 |
| H2: Delta_CB < 0 | S2|200 | 0.000 | -0.443 [-0.469, -0.417] | 0.069 | cautious | -0.417 | 4 | 5 |
| H3: rotation effect > margin | S2|200 | 0.026 | +0.249 [+0.216, +0.283] | 0.089 | as R1 | +0.249 | 6 | 8 |
| H3: rotation effect > margin | S2|200 | 0.026 | +0.249 [+0.216, +0.283] | 0.089 | cautious | +0.216 | 9 | 11 |
| H4: Delta_BA < margin | S2|600 | 0.123 | +0.028 [+0.001, +0.055] | 0.073 | as R1 | +0.028 | 13 | 15 |
| H4: Delta_BA < margin | S2|600 | 0.123 | +0.028 [+0.001, +0.055] | 0.073 | cautious | +0.055 | 32 | 38 |
| H2: Delta_CB < margin | S2|600 | 0.123 | -0.381 [-0.426, -0.336] | 0.120 | as R1 | +0.000 | 18 | 22 |
| H2: Delta_CB < margin | S2|600 | 0.123 | -0.381 [-0.426, -0.336] | 0.120 | cautious | +0.000 | 27 | 32 |
| H2: Delta_CB < 0 | S2|600 | 0.000 | -0.381 [-0.426, -0.336] | 0.120 | as R1 | -0.381 | 5 | 6 |
| H2: Delta_CB < 0 | S2|600 | 0.000 | -0.381 [-0.426, -0.336] | 0.120 | cautious | -0.336 | 7 | 8 |
| H3: rotation effect > margin | S2|600 | 0.123 | +0.231 [+0.179, +0.284] | 0.141 | as R1 | +0.231 | 29 | 35 |
| H3: rotation effect > margin | S2|600 | 0.123 | +0.231 [+0.179, +0.284] | 0.141 | cautious | +0.179 | 163 | 194 |
| H4: Delta_BA < margin | S2|1500 | 0.071 | -0.059 [-0.066, -0.052] | 0.019 | as R1 | +0.000 | 5 | 6 |
| H4: Delta_BA < margin | S2|1500 | 0.071 | -0.059 [-0.066, -0.052] | 0.019 | cautious | +0.000 | 6 | 7 |
| H2: Delta_CB < margin | S2|1500 | 0.071 | -0.031 [-0.036, -0.025] | 0.015 | as R1 | +0.000 | 4 | 5 |
| H2: Delta_CB < margin | S2|1500 | 0.071 | -0.031 [-0.036, -0.025] | 0.015 | cautious | +0.000 | 5 | 6 |
| H2: Delta_CB < 0 | S2|1500 | 0.000 | -0.031 [-0.036, -0.025] | 0.015 | as R1 | -0.031 | 7 | 9 |
| H2: Delta_CB < 0 | S2|1500 | 0.000 | -0.031 [-0.036, -0.025] | 0.015 | cautious | -0.025 | 12 | 15 |
| H3: rotation effect > margin | S2|1500 | 0.071 | +0.191 [+0.174, +0.208] | 0.047 | as R1 | +0.191 | 6 | 7 |
| H3: rotation effect > margin | S2|1500 | 0.071 | +0.191 [+0.174, +0.208] | 0.047 | cautious | +0.174 | 9 | 11 |
| H3 at the secondary speed: effect > margin | S1|200 | 0.090 | +0.136 [+0.101, +0.171] | 0.094 | as R1 | +0.136 | 66 | 79 |
| H3 at the secondary speed: effect > margin | S1|200 | 0.090 | +0.136 [+0.101, +0.171] | 0.094 | cautious | +0.101 | — | — |
| H3 at the secondary speed: effect > margin | S1|600 | 0.232 | +0.259 [+0.233, +0.284] | 0.069 | as R1 | +0.259 | 104 | 124 |
| H3 at the secondary speed: effect > margin | S1|600 | 0.232 | +0.259 [+0.233, +0.284] | 0.069 | cautious | +0.233 | — | — |
| H3 at the secondary speed: effect > margin | S1|1500 | 0.102 | +0.303 [+0.274, +0.333] | 0.079 | as R1 | +0.303 | 6 | 7 |
| H3 at the secondary speed: effect > margin | S1|1500 | 0.102 | +0.303 [+0.274, +0.333] | 0.079 | cautious | +0.274 | 9 | 11 |
| H3 at the secondary speed: effect > margin | S2|200 | 0.026 | +0.078 [+0.055, +0.100] | 0.061 | as R1 | +0.078 | 24 | 29 |
| H3 at the secondary speed: effect > margin | S2|200 | 0.026 | +0.078 [+0.055, +0.100] | 0.061 | cautious | +0.055 | 111 | 132 |
| H3 at the secondary speed: effect > margin | S2|600 | 0.123 | +0.082 [+0.055, +0.109] | 0.072 | as R1 | +0.082 | — | — |
| H3 at the secondary speed: effect > margin | S2|600 | 0.123 | +0.082 [+0.055, +0.109] | 0.072 | cautious | +0.055 | — | — |

Rotation: speed and multipliers at the primary and the secondary speeds (R1):

| condition | omega | multiplier A | multiplier B | status A / B |
|---|---|---|---|---|
| S1|200 | 0.03 | x4 | x4 | final / final |
| S1|600 | 0.03 | x2 | x2 | final / final |
| S1|1500 | 0.03 | x0.125 | x0.08839 | final / final |
| S2|200 | 0.1 | x2.828 | x1.414 | final / final |
| S2|600 | 0.1 | x2 | x0.7071 | final / final |
| S2|1500 | 0.01 | x0.125 | x0.08839 | final / final |
| S1|200 | 0.01 | x2.828 | x2 | final / final |
| S1|600 | 0.01 | x1 | x1 | final / final |
| S1|1500 | 0.01 | x0.1768 | x0.125 | final / final |
| S2|200 | 0.03 | x5.657 | x4 | final / final |
| S2|600 | 0.03 | x2.828 | x2.828 | final / final |
