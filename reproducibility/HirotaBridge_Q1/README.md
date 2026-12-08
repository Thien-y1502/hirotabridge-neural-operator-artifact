# HirotaBridge Q1 Research Artifact

This repository develops and audits **HirotaBridge**, an integrability-defect-aware
neural operator for near-integrable ultrashort-pulse propagation.

The artifact is deliberately organized around scientific quality gates:

1. exact bilinear identities and gauge normalization;
2. converged reference trajectories from an independently audited solver;
3. trajectory-level train/validation/test splits;
4. strong operator and numerical baselines;
5. out-of-distribution, perturbation, ablation, and reliability experiments;
6. deterministic configurations, raw results, and machine-readable audits.

No claim of a Q1-ready result is made until all gates in
`research/QUALITY_GATES.md` pass.

## Normalized equation

The initial study uses the dimensionless Hirota equation

```text
i q_z + alpha (q_tt + 2 |q|^2 q)
      + i beta (q_ttt + 6 |q|^2 q_t) = 0.
```

Near-integrable experiments add controlled defect terms such as attenuation,
Raman response, and fourth-order dispersion. Their signs and normalization are
defined in one place, `src/hirotabridge/equations.py`, and must not be changed
inside individual experiments.

## Status

The theory, numerical audits, multi-seed experiments, reliability study,
publication figures, and reproducibility records are frozen. The accompanying
Elsevier CAS manuscript reports only claims supported by those records and
retains the centered-sensitivity solver as the stronger accuracy comparator.
`research/QUALITY_GATES.md` and `research/EXPERIMENT_LEDGER.md` identify the
supporting evidence and mandatory claim boundaries.

The clean source archive intentionally excludes large generated datasets,
checkpoints, and transient caches. The Colab notebook regenerates or restores
those artifacts through the configured pipeline. Scalar manuscript summaries
are provided with the manuscript source; complete row-level outputs should be
deposited separately when required by the selected journal's data policy.
