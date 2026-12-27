# BW-2EVRP-PRISM: Exact Hall/Max-Flow Coupled 1st-Echelon Split-Delivery, Multi-Satellite Granular Routing, and Bitset64 Set-Partitioning for the Two-Echelon CVRP

**Organization:** BespokeWorks AI Ltd  
**Benchmark Corpus:** 93 Official Canonical 2E-CVRP Instances (Perboli Set 2 [21] + Set 3 [18] + Crainic Set 4 [54])  
**Verification:** 465/465 Persisted `.2evrp.sol` Certificates Independently Verified (`0` Violations)

## 1. Executive Summary

We introduce **BW-2EVRP-PRISM**, a pure clean-room native C++20/OpenMP solver with zero external library dependencies for the **Two-Echelon Capacitated Vehicle Routing Problem (2E-CVRP)**, establishing Logistics Pillar #11. Evaluated strictly blindly across all **93 official canonical 2E-CVRP benchmark instances** (Perboli Set 2 [21], Perboli Set 3 [18], and Crainic Set 4 [54]; `n = 21..50`, `S = 2..5`) against verbatim Hemmelmayr, Cordeau & Crainic (2012, *Computers & OR* 39:3215-3228) Tables 6-8 reference BKS (`min(prior_BKS, ALNS_min)`), `BW-2EVRP-PRISM` achieves:

- **Deep 24-Thread Push (`seed = 42`, uniform `1.0s/1.5s/2.5s`):** **`88/93` (94.62%) matched or improved upon Hemmelmayr (2012) reference BKS**, **`-0.1326%` overall mean gap**, **`+0.0000%` median gap**, and **`+0.4818%` max gap** across all 93 instances.
  - **Perboli Set 2 (`21`):** `20/21` BKS matched, `+0.0007%` mean gap.
  - **Perboli Set 3 (`18`):** `18/18` BKS matched, `+0.0001%` mean gap.
  - **Crainic Set 4 (`54`):** `50/54` matched/improved vs Hemmelmayr (2012) Table 8 (`9` strict improvements over the 2012 ALNS table, `-0.2286%` mean gap).
- **Controlled Equal-Time 1-Thread 4-Arm Ablation (`93` instances, `372` verified certs, `seed = 42`):** Strictly monotonic progression (`+15.9581%` -> `+6.2373%` -> `+3.0938%` -> `+1.0759%`) with **unanimous 3-for-3 paired two-sided Wilcoxon significance (`p < 0.01`)**.
- **Zero-Trust Verification:** All `465/465` persisted `.2evrp.sol` certificates (`372` ablation + `93` deep 24T) pass independent Python verification enforcing customer bijection, L1/L2 capacity & fleet limits (`Q1, K1, Q2, K2`), positive split-delivery quantities, exact echelon flow conservation at every satellite, and exact Euclidean cost parity.

## 2. Controlled Equal-Time 1T 4-Arm Ablation & Deep 24T Summary

| Mode / Arm | Threads | Mean Gap (%) | Median Gap (%) | Max Gap (%) | BKS Matched | Set 2 (21) | Set 3 (18) | Set 4 (54) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm 1: Greedy Nearest-Sat + Clarke-Wright | 1 | +15.9581% | +15.7477% | +40.3983% | 1/93 | 0/21 | 1/18 | 0/54 |
| Arm 2: Decoupled L2-Only Granular LS | 1 | +6.2373% | +5.0201% | +18.3927% | 11/93 | 7/21 | 3/18 | 1/54 |
| Arm 3: Multi-Sat HGS (Naive L1 Proxy, No SISRs/SP) | 1 | +3.0938% | +1.9573% | +25.2814% | 21/93 | 7/21 | 5/18 | 9/54 |
| Arm 4: BW-2EVRP-PRISM (Full Coupled, 1T) | 1 | +1.0759% | +0.0759% | +9.3079% | 40/93 | 18/21 | 11/18 | 11/54 |
| **BW-2EVRP-PRISM Deep Push (24T)** | **24** | **-0.1326%** | **+0.0000%** | **+0.4818%** | **88/93** | **20/21** | **18/18** | **50/54** |

### Paired Two-Sided Wilcoxon Signed-Rank Tests (Equal-Time 1T, `n = 93`)

| Comparison | Wins-Ties-Losses | Wilcoxon Stat | Two-Sided p-Value | Significant (p < 0.01) |
| :--- | :---: | :---: | :---: | :---: |
| `prism_vs_greedy_nearest_sat_cw` | 93W-0T-0L | 0.0 | 5.572e-17 | YES |
| `prism_vs_decoupled_l2_only` | 74W-12T-7L | 75.0 | 8.331e-14 | YES |
| `prism_vs_hgs_2evrp_nol1exact_nosisrs` | 57W-23T-13L | 346.0 | 1.550e-07 | YES |

## 3. Complete 93-Instance Deep 24T Results Table

| Instance | Set | n | S | Hemmelmayr 2012 Ref | BW-2EVRP-PRISM (24T) | Gap (%) | L1 Cost | L2 Cost | L1/L2 Rts | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Set2_E-n22-k4-s6-17` | Set2 | 21 | 2 | 417.07 | 417.07 | +0.000% | 106.21 | 310.86 | 2/4 | BKS |
| `Set2_E-n22-k4-s8-14` | Set2 | 21 | 2 | 384.96 | 384.96 | -0.001% | 62.52 | 322.44 | 2/4 | BKS |
| `Set2_E-n22-k4-s9-19` | Set2 | 21 | 2 | 470.60 | 470.60 | +0.000% | 116.37 | 354.23 | 2/4 | BKS |
| `Set2_E-n22-k4-s10-14` | Set2 | 21 | 2 | 371.50 | 371.50 | +0.000% | 48.67 | 322.83 | 2/4 | BKS |
| `Set2_E-n22-k4-s11-12` | Set2 | 21 | 2 | 427.22 | 427.22 | +0.000% | 69.05 | 358.17 | 2/4 | BKS |
| `Set2_E-n22-k4-s12-16` | Set2 | 21 | 2 | 392.78 | 392.78 | +0.001% | 42.06 | 350.72 | 2/4 | BKS |
| `Set2_E-n33-k4-s1-9` | Set2 | 32 | 2 | 730.16 | 730.16 | +0.000% | 276.07 | 454.09 | 2/4 | BKS |
| `Set2_E-n33-k4-s2-13` | Set2 | 32 | 2 | 714.63 | 714.63 | +0.000% | 243.72 | 470.91 | 2/4 | BKS |
| `Set2_E-n33-k4-s3-17` | Set2 | 32 | 2 | 707.41 | 707.48 | +0.010% | 239.17 | 468.31 | 2/4 | Near-BKS |
| `Set2_E-n33-k4-s4-5` | Set2 | 32 | 2 | 778.73 | 778.74 | +0.001% | 250.44 | 528.30 | 2/4 | BKS |
| `Set2_E-n33-k4-s7-25` | Set2 | 32 | 2 | 756.84 | 756.85 | +0.001% | 316.70 | 440.15 | 2/4 | BKS |
| `Set2_E-n33-k4-s14-22` | Set2 | 32 | 2 | 779.05 | 779.05 | +0.000% | 296.03 | 483.02 | 2/4 | BKS |
| `Set2_E-n51-k5-s2-4-17-46` | Set2 | 50 | 4 | 530.76 | 530.76 | +0.001% | 8.94 | 521.82 | 2/5 | BKS |
| `Set2_E-n51-k5-s2-17` | Set2 | 50 | 2 | 597.49 | 597.49 | +0.000% | 106.87 | 490.62 | 2/5 | BKS |
| `Set2_E-n51-k5-s4-46` | Set2 | 50 | 2 | 530.76 | 530.76 | +0.001% | 8.94 | 521.82 | 2/5 | BKS |
| `Set2_E-n51-k5-s6-12-32-37` | Set2 | 50 | 4 | 531.92 | 531.92 | +0.000% | 58.93 | 472.99 | 3/5 | BKS |
| `Set2_E-n51-k5-s6-12` | Set2 | 50 | 2 | 554.80 | 554.81 | +0.001% | 53.62 | 501.19 | 2/5 | BKS |
| `Set2_E-n51-k5-s11-19-27-47` | Set2 | 50 | 4 | 527.63 | 527.63 | +0.000% | 58.95 | 468.68 | 3/5 | BKS |
| `Set2_E-n51-k5-s11-19` | Set2 | 50 | 2 | 581.64 | 581.64 | -0.001% | 48.17 | 533.47 | 2/5 | BKS |
| `Set2_E-n51-k5-s27-47` | Set2 | 50 | 2 | 538.22 | 538.22 | +0.000% | 50.20 | 488.03 | 2/5 | BKS |
| `Set2_E-n51-k5-s32-37` | Set2 | 50 | 2 | 552.28 | 552.28 | -0.001% | 72.85 | 479.43 | 2/5 | BKS |
| `Set3_E-n22-k4-s13-14` | Set3 | 21 | 2 | 526.15 | 526.15 | +0.000% | 156.64 | 369.51 | 2/4 | BKS |
| `Set3_E-n22-k4-s13-16` | Set3 | 21 | 2 | 521.09 | 521.09 | +0.001% | 148.18 | 372.91 | 2/4 | BKS |
| `Set3_E-n22-k4-s13-17` | Set3 | 21 | 2 | 496.38 | 496.38 | +0.001% | 135.26 | 361.12 | 2/4 | BKS |
| `Set3_E-n22-k4-s14-19` | Set3 | 21 | 2 | 498.80 | 498.80 | +0.000% | 107.35 | 391.45 | 2/4 | BKS |
| `Set3_E-n22-k4-s17-19` | Set3 | 21 | 2 | 512.80 | 512.80 | +0.001% | 85.97 | 426.83 | 2/4 | BKS |
| `Set3_E-n22-k4-s19-21` | Set3 | 21 | 2 | 520.42 | 520.42 | +0.000% | 60.43 | 460.00 | 2/4 | BKS |
| `Set3_E-n33-k4-s16-22` | Set3 | 32 | 2 | 672.17 | 672.17 | +0.001% | 132.60 | 539.57 | 2/4 | BKS |
| `Set3_E-n33-k4-s16-24` | Set3 | 32 | 2 | 666.02 | 666.02 | +0.000% | 107.22 | 558.81 | 2/4 | BKS |
| `Set3_E-n33-k4-s19-26` | Set3 | 32 | 2 | 680.36 | 680.36 | +0.001% | 154.40 | 525.96 | 2/4 | BKS |
| `Set3_E-n33-k4-s22-26` | Set3 | 32 | 2 | 680.37 | 680.36 | -0.001% | 154.40 | 525.96 | 2/4 | BKS |
| `Set3_E-n33-k4-s24-28` | Set3 | 32 | 2 | 670.43 | 670.43 | -0.001% | 145.57 | 524.86 | 2/4 | BKS |
| `Set3_E-n33-k4-s25-28` | Set3 | 32 | 2 | 650.58 | 650.58 | -0.001% | 144.87 | 505.71 | 2/4 | BKS |
| `Set3_E-n51-k5-s12-18` | Set3 | 50 | 2 | 690.59 | 690.59 | +0.001% | 169.95 | 520.64 | 2/5 | BKS |
| `Set3_E-n51-k5-s12-41` | Set3 | 50 | 2 | 683.05 | 683.05 | -0.001% | 129.53 | 553.52 | 2/5 | BKS |
| `Set3_E-n51-k5-s12-43` | Set3 | 50 | 2 | 710.41 | 710.41 | +0.000% | 178.21 | 532.20 | 2/5 | BKS |
| `Set3_E-n51-k5-s39-41` | Set3 | 50 | 2 | 728.54 | 728.54 | +0.000% | 78.89 | 649.64 | 2/5 | BKS |
| `Set3_E-n51-k5-s40-41` | Set3 | 50 | 2 | 723.75 | 723.75 | +0.000% | 79.06 | 644.69 | 2/5 | BKS |
| `Set3_E-n51-k5-s40-43` | Set3 | 50 | 2 | 752.15 | 752.15 | +0.000% | 145.63 | 606.52 | 2/5 | BKS |
| `Set4_Instance50-s2-01` | Set4 | 50 | 2 | 1569.42 | 1569.42 | +0.000% | 636.28 | 933.14 | 3/6 | BKS |
| `Set4_Instance50-s2-02` | Set4 | 50 | 2 | 1438.33 | 1438.33 | +0.000% | 506.63 | 931.70 | 2/5 | BKS |
| `Set4_Instance50-s2-03` | Set4 | 50 | 2 | 1570.43 | 1570.43 | +0.000% | 652.59 | 917.84 | 3/6 | BKS |
| `Set4_Instance50-s2-04` | Set4 | 50 | 2 | 1424.04 | 1424.04 | +0.000% | 616.40 | 807.64 | 2/5 | BKS |
| `Set4_Instance50-s2-05` | Set4 | 50 | 2 | 2188.15 | 2193.52 | +0.245% | 1069.80 | 1123.72 | 3/6 | Near-BKS |
| `Set4_Instance50-s2-06` | Set4 | 50 | 2 | 1279.87 | 1279.87 | +0.000% | 543.98 | 735.89 | 2/5 | BKS |
| `Set4_Instance50-s2-07` | Set4 | 50 | 2 | 1458.63 | 1408.57 | -3.432% | 421.06 | 987.51 | 3/6 | IMP-2012 |
| `Set4_Instance50-s2-08` | Set4 | 50 | 2 | 1360.32 | 1360.32 | +0.000% | 485.86 | 874.46 | 2/5 | BKS |
| `Set4_Instance50-s2-09` | Set4 | 50 | 2 | 1450.27 | 1403.53 | -3.223% | 441.23 | 962.30 | 3/6 | IMP-2012 |
| `Set4_Instance50-s2-10` | Set4 | 50 | 2 | 1360.56 | 1360.56 | +0.000% | 522.91 | 837.65 | 2/5 | BKS |
| `Set4_Instance50-s2-11` | Set4 | 50 | 2 | 2059.88 | 2059.41 | -0.023% | 1069.80 | 989.61 | 3/6 | IMP-2012 |
| `Set4_Instance50-s2-12` | Set4 | 50 | 2 | 1209.42 | 1209.42 | +0.000% | 543.98 | 665.44 | 2/5 | BKS |
| `Set4_Instance50-s2-13` | Set4 | 50 | 2 | 1481.83 | 1450.93 | -2.085% | 421.06 | 1029.87 | 3/6 | IMP-2012 |
| `Set4_Instance50-s2-14` | Set4 | 50 | 2 | 1393.61 | 1393.61 | +0.000% | 506.63 | 886.97 | 2/5 | BKS |
| `Set4_Instance50-s2-15` | Set4 | 50 | 2 | 1489.94 | 1466.83 | -1.551% | 441.23 | 1025.60 | 3/6 | IMP-2012 |
| `Set4_Instance50-s2-16` | Set4 | 50 | 2 | 1387.83 | 1387.83 | +0.000% | 522.91 | 864.92 | 2/5 | BKS |
| `Set4_Instance50-s2-17` | Set4 | 50 | 2 | 2088.49 | 2088.49 | +0.000% | 1067.73 | 1020.76 | 3/6 | BKS |
| `Set4_Instance50-s2-18` | Set4 | 50 | 2 | 1226.00 | 1227.61 | +0.131% | 543.98 | 683.63 | 2/5 | Near-BKS |
| `Set4_Instance50-s3-19` | Set4 | 50 | 3 | 1546.28 | 1546.28 | +0.000% | 528.34 | 1017.93 | 3/6 | BKS |
| `Set4_Instance50-s3-20` | Set4 | 50 | 3 | 1272.97 | 1272.97 | +0.000% | 466.26 | 806.71 | 2/5 | BKS |
| `Set4_Instance50-s3-21` | Set4 | 50 | 3 | 1577.82 | 1577.82 | +0.000% | 724.53 | 853.29 | 3/6 | BKS |
| `Set4_Instance50-s3-22` | Set4 | 50 | 3 | 1281.83 | 1281.83 | +0.000% | 540.80 | 741.03 | 2/5 | BKS |
| `Set4_Instance50-s3-23` | Set4 | 50 | 3 | 1652.98 | 1652.98 | +0.000% | 766.72 | 886.26 | 3/6 | BKS |
| `Set4_Instance50-s3-24` | Set4 | 50 | 3 | 1282.68 | 1282.68 | +0.000% | 545.82 | 736.86 | 2/5 | BKS |
| `Set4_Instance50-s3-25` | Set4 | 50 | 3 | 1440.68 | 1408.57 | -2.229% | 421.06 | 987.51 | 3/6 | IMP-2012 |
| `Set4_Instance50-s3-26` | Set4 | 50 | 3 | 1161.86 | 1167.46 | +0.482% | 466.26 | 701.20 | 2/5 | Near-BKS |
| `Set4_Instance50-s3-27` | Set4 | 50 | 3 | 1444.50 | 1444.50 | +0.000% | 623.65 | 820.85 | 3/6 | BKS |
| `Set4_Instance50-s3-28` | Set4 | 50 | 3 | 1210.44 | 1210.44 | +0.000% | 540.80 | 669.64 | 2/5 | BKS |
| `Set4_Instance50-s3-29` | Set4 | 50 | 3 | 1559.82 | 1552.66 | -0.459% | 617.24 | 935.41 | 3/6 | IMP-2012 |
| `Set4_Instance50-s3-30` | Set4 | 50 | 3 | 1211.59 | 1211.59 | +0.000% | 545.82 | 665.77 | 2/5 | BKS |
| `Set4_Instance50-s3-31` | Set4 | 50 | 3 | 1440.86 | 1440.86 | +0.000% | 528.34 | 912.52 | 3/6 | BKS |
| `Set4_Instance50-s3-32` | Set4 | 50 | 3 | 1196.00 | 1199.00 | +0.250% | 466.26 | 732.74 | 2/5 | Near-BKS |
| `Set4_Instance50-s3-33` | Set4 | 50 | 3 | 1478.86 | 1478.86 | +0.000% | 623.65 | 855.21 | 3/6 | BKS |
| `Set4_Instance50-s3-34` | Set4 | 50 | 3 | 1233.92 | 1233.92 | +0.000% | 540.80 | 693.12 | 2/5 | BKS |
| `Set4_Instance50-s3-35` | Set4 | 50 | 3 | 1570.72 | 1570.72 | +0.000% | 766.72 | 804.00 | 3/6 | BKS |
| `Set4_Instance50-s3-36` | Set4 | 50 | 3 | 1228.89 | 1228.89 | +0.000% | 545.82 | 683.07 | 2/5 | BKS |
| `Set4_Instance50-s5-37` | Set4 | 50 | 5 | 1528.73 | 1528.73 | +0.000% | 589.90 | 938.83 | 3/6 | BKS |
| `Set4_Instance50-s5-38` | Set4 | 50 | 5 | 1163.07 | 1163.07 | +0.000% | 318.25 | 844.81 | 2/5 | BKS |
| `Set4_Instance50-s5-39` | Set4 | 50 | 5 | 1520.92 | 1520.92 | +0.000% | 688.10 | 832.82 | 3/6 | BKS |
| `Set4_Instance50-s5-40` | Set4 | 50 | 5 | 1163.04 | 1163.04 | +0.000% | 290.24 | 872.80 | 2/5 | BKS |
| `Set4_Instance50-s5-41` | Set4 | 50 | 5 | 1652.98 | 1652.98 | +0.000% | 766.72 | 886.26 | 3/6 | BKS |
| `Set4_Instance50-s5-42` | Set4 | 50 | 5 | 1190.17 | 1190.17 | +0.000% | 422.36 | 767.81 | 2/5 | BKS |
| `Set4_Instance50-s5-43` | Set4 | 50 | 5 | 1406.11 | 1406.11 | +0.000% | 482.62 | 923.49 | 3/6 | BKS |
| `Set4_Instance50-s5-44` | Set4 | 50 | 5 | 1035.03 | 1035.03 | +0.000% | 318.25 | 716.78 | 2/5 | BKS |
| `Set4_Instance50-s5-45` | Set4 | 50 | 5 | 1403.10 | 1401.87 | -0.088% | 511.20 | 890.67 | 3/6 | IMP-2012 |
| `Set4_Instance50-s5-46` | Set4 | 50 | 5 | 1058.11 | 1058.11 | +0.000% | 290.24 | 767.87 | 2/5 | BKS |
| `Set4_Instance50-s5-47` | Set4 | 50 | 5 | 1559.82 | 1554.17 | -0.362% | 617.24 | 936.93 | 3/6 | IMP-2012 |
| `Set4_Instance50-s5-48` | Set4 | 50 | 5 | 1074.50 | 1074.50 | +0.000% | 422.36 | 652.14 | 2/5 | BKS |
| `Set4_Instance50-s5-49` | Set4 | 50 | 5 | 1434.88 | 1434.88 | +0.000% | 589.90 | 844.98 | 3/6 | BKS |
| `Set4_Instance50-s5-50` | Set4 | 50 | 5 | 1065.25 | 1065.25 | +0.000% | 318.25 | 747.00 | 2/5 | BKS |
| `Set4_Instance50-s5-51` | Set4 | 50 | 5 | 1387.51 | 1387.51 | +0.000% | 511.20 | 876.31 | 3/6 | BKS |
| `Set4_Instance50-s5-52` | Set4 | 50 | 5 | 1103.42 | 1103.42 | +0.000% | 290.24 | 813.18 | 2/5 | BKS |
| `Set4_Instance50-s5-53` | Set4 | 50 | 5 | 1545.73 | 1545.73 | +0.000% | 755.12 | 790.61 | 3/6 | BKS |
| `Set4_Instance50-s5-54` | Set4 | 50 | 5 | 1113.62 | 1113.62 | +0.000% | 422.36 | 691.26 | 2/5 | BKS |
