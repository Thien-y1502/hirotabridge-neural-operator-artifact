# Experiment and evidence ledger

| Item | Status | Evidence | Decision impact |
|---|---|---|---|
| Canonical tau identity | Complete | `verify_bilinear_identities.py`, `test_bilinear_and_tau.py`, `PROOFS.md` | Gate A passed |
| Periodic tau descriptor | Complete | Fourier curvature/translation unit test and Proposition 1.1 | Gate A passed |
| Solver step convergence | Complete | `results/full/solver_audit/` and hard-anchor convergence CSVs | Gate B passed |
| Solver grid convergence | Complete | `results/full/solver_audit/` plus N=256/N=512 anchor audits | Gate B passed |
| Integrable mass drift | Complete | Solver audit: maximum drift approximately `3e-15` | Gate B passed |
| Independent reference check | Complete | DOP853 cross-check, discrepancy approximately `8.8e-11` | Gate B passed |
| Full operator comparison | Complete | 40 checkpoints and `results/full/evaluation/` | Gate C passed |
| Defect scaling | Complete | `results/full/defect_expansion/`; smooth positive control and untapered negative control retained | Gate D passed with regularity caveat |
| Long-horizon OOD | Complete | Six frozen test splits and horizon curves | Gate D passed |
| Hierarchical inference | Complete | 10,000 seed/trajectory bootstrap draws and paired seed tests | Gate C passed |
| Reliability ranking | Complete | 5 seeds, 30 complete seed--split rows, AUROC/AP and risk--coverage | Gate D passed as empirical ranking only |
| Numerical-anchor failure audit | Complete | 4,400 hard-split snapshots; one deterministic step refinement; no censored samples | Gate B/D passed |
| Runtime/amortization | Complete | `runtime_benchmark.json`; accelerator/CPU and batching caveat explicit | Gate C passed conditionally on hardware |
| Colab artifact freeze | Complete | Tests, raw metrics, tables, figures, checkpoints, notebook, and SHA-256 manifest | Gate E passed |

Statuses must be changed only after the corresponding raw artifact exists.
