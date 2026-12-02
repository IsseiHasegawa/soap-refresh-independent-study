# Seeds needed for the confirmatory regression tests (planning arithmetic on the pilot R1; not a result)

Simulated power (100000 draws per point), target 0.9. alpha is one-sided; "/3" is the strictest step of Holm over three tests. "cautious" multiplies the pilot sd by 1.279 (chi2_0.05(29) = 17.71, simulated) and moves the mean to the unfavourable end of the pilot's 95% interval. "—": the assumed mean is on the wrong side of the bound, or more than 1024 seeds.

| test | condition | bound | R1 mean [95% CI] | R1 sd | scenario | assumed mean | 0.025 | 0.025/3 | 0.05 | 0.05/3 |
|---|---|---|---|---|---|---|---|---|---|---|
| H4: Delta_BA < margin | S1|200 | 0.090 | -0.004 [-0.047, +0.038] | 0.114 | as R1 | +0.000 | 19 | 25 | 16 | 21 |
| H4: Delta_BA < margin | S1|200 | 0.090 | -0.004 [-0.047, +0.038] | 0.114 | cautious | +0.038 | 84 | 108 | 68 | 93 |
| H2: Delta_CB < margin | S1|200 | 0.090 | -0.455 [-0.502, -0.408] | 0.125 | as R1 | +0.000 | 23 | 29 | 18 | 25 |
| H2: Delta_CB < margin | S1|200 | 0.090 | -0.455 [-0.502, -0.408] | 0.125 | cautious | +0.000 | 36 | 46 | 29 | 40 |
| H2: Delta_CB < 0 | S1|200 | 0.000 | -0.455 [-0.502, -0.408] | 0.125 | as R1 | -0.455 | 4 | 5 | 4 | 4 |
| H2: Delta_CB < 0 | S1|200 | 0.000 | -0.455 [-0.502, -0.408] | 0.125 | cautious | -0.408 | 4 | 6 | 4 | 5 |
| H3: rotation effect > margin | S1|200 | 0.090 | +0.435 [+0.307, +0.563] | 0.343 | as R1 | +0.435 | 13 | 17 | 11 | 14 |
| H3: rotation effect > margin | S1|200 | 0.090 | +0.435 [+0.307, +0.563] | 0.343 | cautious | +0.307 | 46 | 59 | 37 | 50 |
| H4: Delta_BA < margin | S1|600 | 0.232 | -0.012 [-0.033, +0.010] | 0.057 | as R1 | +0.000 | 4 | 4 | 4 | 4 |
| H4: Delta_BA < margin | S1|600 | 0.232 | -0.012 [-0.033, +0.010] | 0.057 | cautious | +0.010 | 4 | 5 | 4 | 4 |
| H2: Delta_CB < margin | S1|600 | 0.232 | -0.075 [-0.106, -0.044] | 0.083 | as R1 | +0.000 | 4 | 5 | 4 | 5 |
| H2: Delta_CB < margin | S1|600 | 0.232 | -0.075 [-0.106, -0.044] | 0.083 | cautious | +0.000 | 5 | 6 | 4 | 6 |
| H2: Delta_CB < 0 | S1|600 | 0.000 | -0.075 [-0.106, -0.044] | 0.083 | as R1 | -0.075 | 15 | 20 | 12 | 17 |
| H2: Delta_CB < 0 | S1|600 | 0.000 | -0.075 [-0.106, -0.044] | 0.083 | cautious | -0.044 | 64 | 82 | 52 | 71 |
| H3: rotation effect > margin | S1|600 | 0.232 | +0.570 [+0.460, +0.680] | 0.294 | as R1 | +0.570 | 11 | 14 | 9 | 12 |
| H3: rotation effect > margin | S1|600 | 0.232 | +0.570 [+0.460, +0.680] | 0.294 | cautious | +0.460 | 31 | 40 | 25 | 34 |
| H4: Delta_BA < margin | S1|1500 | 0.102 | -0.082 [-0.090, -0.074] | 0.021 | as R1 | +0.000 | 4 | 4 | 4 | 4 |
| H4: Delta_BA < margin | S1|1500 | 0.102 | -0.082 [-0.090, -0.074] | 0.021 | cautious | +0.000 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < margin | S1|1500 | 0.102 | -0.021 [-0.027, -0.016] | 0.014 | as R1 | +0.000 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < margin | S1|1500 | 0.102 | -0.021 [-0.027, -0.016] | 0.014 | cautious | +0.000 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < 0 | S1|1500 | 0.000 | -0.021 [-0.027, -0.016] | 0.014 | as R1 | -0.021 | 7 | 9 | 6 | 8 |
| H2: Delta_CB < 0 | S1|1500 | 0.000 | -0.021 [-0.027, -0.016] | 0.014 | cautious | -0.016 | 15 | 20 | 12 | 17 |
| H3: rotation effect > margin | S1|1500 | 0.102 | +0.358 [+0.329, +0.386] | 0.076 | as R1 | +0.358 | 4 | 5 | 4 | 4 |
| H3: rotation effect > margin | S1|1500 | 0.102 | +0.358 [+0.329, +0.386] | 0.076 | cautious | +0.329 | 5 | 6 | 4 | 5 |
| H4: Delta_BA < margin | S2|200 | 0.026 | +0.019 [-0.004, +0.043] | 0.062 | as R1 | +0.019 | 917 | — | 745 | 1010 |
| H4: Delta_BA < margin | S2|200 | 0.026 | +0.019 [-0.004, +0.043] | 0.062 | cautious | +0.043 | — | — | — | — |
| H2: Delta_CB < margin | S2|200 | 0.026 | -0.443 [-0.469, -0.417] | 0.069 | as R1 | +0.000 | 77 | 99 | 62 | 85 |
| H2: Delta_CB < margin | S2|200 | 0.026 | -0.443 [-0.469, -0.417] | 0.069 | cautious | +0.000 | 124 | 159 | 100 | 137 |
| H2: Delta_CB < 0 | S2|200 | 0.000 | -0.443 [-0.469, -0.417] | 0.069 | as R1 | -0.443 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < 0 | S2|200 | 0.000 | -0.443 [-0.469, -0.417] | 0.069 | cautious | -0.417 | 4 | 4 | 4 | 4 |
| H3: rotation effect > margin | S2|200 | 0.026 | +0.249 [+0.216, +0.283] | 0.089 | as R1 | +0.249 | 4 | 6 | 4 | 5 |
| H3: rotation effect > margin | S2|200 | 0.026 | +0.249 [+0.216, +0.283] | 0.089 | cautious | +0.216 | 7 | 8 | 5 | 7 |
| H4: Delta_BA < margin | S2|600 | 0.123 | +0.028 [+0.001, +0.055] | 0.073 | as R1 | +0.028 | 9 | 12 | 7 | 10 |
| H4: Delta_BA < margin | S2|600 | 0.123 | +0.028 [+0.001, +0.055] | 0.073 | cautious | +0.055 | 22 | 29 | 18 | 25 |
| H2: Delta_CB < margin | S2|600 | 0.123 | -0.381 [-0.426, -0.336] | 0.120 | as R1 | +0.000 | 12 | 16 | 10 | 14 |
| H2: Delta_CB < margin | S2|600 | 0.123 | -0.381 [-0.426, -0.336] | 0.120 | cautious | +0.000 | 19 | 24 | 15 | 21 |
| H2: Delta_CB < 0 | S2|600 | 0.000 | -0.381 [-0.426, -0.336] | 0.120 | as R1 | -0.381 | 4 | 5 | 4 | 4 |
| H2: Delta_CB < 0 | S2|600 | 0.000 | -0.381 [-0.426, -0.336] | 0.120 | cautious | -0.336 | 5 | 6 | 4 | 6 |
| H3: rotation effect > margin | S2|600 | 0.123 | +0.231 [+0.179, +0.284] | 0.141 | as R1 | +0.231 | 20 | 27 | 17 | 23 |
| H3: rotation effect > margin | S2|600 | 0.123 | +0.231 [+0.179, +0.284] | 0.141 | cautious | +0.179 | 114 | 147 | 93 | 127 |
| H4: Delta_BA < margin | S2|1500 | 0.071 | -0.059 [-0.066, -0.052] | 0.019 | as R1 | +0.000 | 4 | 4 | 4 | 4 |
| H4: Delta_BA < margin | S2|1500 | 0.071 | -0.059 [-0.066, -0.052] | 0.019 | cautious | +0.000 | 4 | 5 | 4 | 4 |
| H2: Delta_CB < margin | S2|1500 | 0.071 | -0.031 [-0.036, -0.025] | 0.015 | as R1 | +0.000 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < margin | S2|1500 | 0.071 | -0.031 [-0.036, -0.025] | 0.015 | cautious | +0.000 | 4 | 4 | 4 | 4 |
| H2: Delta_CB < 0 | S2|1500 | 0.000 | -0.031 [-0.036, -0.025] | 0.015 | as R1 | -0.031 | 5 | 7 | 4 | 6 |
| H2: Delta_CB < 0 | S2|1500 | 0.000 | -0.031 [-0.036, -0.025] | 0.015 | cautious | -0.025 | 9 | 11 | 7 | 10 |
| H3: rotation effect > margin | S2|1500 | 0.071 | +0.191 [+0.174, +0.208] | 0.047 | as R1 | +0.191 | 4 | 6 | 4 | 5 |
| H3: rotation effect > margin | S2|1500 | 0.071 | +0.191 [+0.174, +0.208] | 0.047 | cautious | +0.174 | 6 | 8 | 5 | 7 |

Rotation: speed and multipliers at the most effective speed (R1):

| condition | omega | multiplier A | multiplier B | status A / B |
|---|---|---|---|---|
| S1|200 | 0.03 | x4 | x4 | final / final |
| S1|600 | 0.03 | x2 | x2 | final / final |
| S1|1500 | 0.03 | x0.125 | x0.08839 | final / final |
| S2|200 | 0.1 | x2.828 | x1.414 | final / final |
| S2|600 | 0.1 | x2 | x0.7071 | final / final |
| S2|1500 | 0.01 | x0.125 | x0.08839 | final / final |
