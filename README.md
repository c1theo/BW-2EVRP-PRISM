# BW-2EVRP-PRISM

Clean-room native C++20/OpenMP solver and zero-trust verification archive for the **Two-Echelon Capacitated Vehicle Routing Problem (2E-CVRP)** across **all 93 official canonical benchmarks** (`21` Perboli Set 2 + `18` Perboli Set 3 + `54` Crainic Set 4, `n = 21..50`, `S = 2..5`).

- **Preprint #183 (CC-BY-4.0):** [PREPRINT.pdf](PREPRINT.pdf)
- **Organization:** [BespokeWorks AI Ltd](https://bespokeworks.ai)
- **Deep 24T Headline (`seed=42`, uniform `1.0s/1.5s/2.5s`):** **88/93 (94.62%) Matched/Improved vs Hemmelmayr (2012) Tables 6-8** (**20/21 [95.24%] Set 2**, **PERFECT 18/18 [100.00%] Set 3**, **50/54 [92.59%] Set 4** incl. `9` verified improvements over 2012 ALNS Table 8 matching modern `Set4b` optima), **-0.1326%** overall mean gap, **+0.0000%** median gap.
- **Controlled Equal-Time 1T 4-Arm Ablation (`372` certs):** Strictly monotonic progression (`+15.9581% -> +6.2373% -> +3.0938% -> +1.0759%`) with unanimous **3-for-3** paired two-sided Wilcoxon sweep (`p = 5.57e-17`, `8.33e-14`, `1.55e-07`).
- **Zero-Trust Verification:** All **465/465** persisted `.2evrp.sol` certificates independently replayed (`max_cost_drift = 4.970e-07`, `0` violations, `0` impossible OPT beats); `python -m pytest -v test_2evrp_op16.py` passes **6/6** (`12/12` hostile negative controls + live `-Wall -Wextra -Werror` compile + `--self-test`).

## Quick Reproduction

```bash
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_2evrp_prism.cpp -o bw_2evrp_prism
./bw_2evrp_prism --self-test
python -m pytest -v test_2evrp_op16.py
```
