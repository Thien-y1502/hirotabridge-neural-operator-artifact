# Scientific quality gates

The manuscript may be drafted only after the following gates have been audited.

## A. Mathematical validity

- [x] The normalized physical equation and every defect sign are frozen.
- [x] Hirota-operator provenance and equation-specific related work are recorded in `BIBLIOGRAPHY_LEDGER.md`; normalized identities are derived in the artifact.
- [x] The normalized bilinear identities are independently checked symbolically.
- [x] A canonical gauge is stated together with its function-space assumptions.
- [x] The analytic bright soliton satisfies the solver test; multi-pulse behavior is instead covered by independent-solver and OOD-family audits because no two-soliton formula is used in data generation.
- [x] The perturbation-consistency theorem has a complete proof under explicit Banach-space regularity assumptions.
- [x] The conditional residual-to-solution error bound has a complete proof and is labelled conditional.
- [x] Regularity-sensitive defect assumptions are exercised with smooth positive and untapered negative controls; no empirical proxy is called a proof of regularity.

## B. Numerical reference

- [x] The reference solver passes step and grid convergence studies.
- [x] Conserved quantities converge in the integrable regime.
- [x] Reference tolerances are stricter than training-data tolerances.
- [x] An independent DOP853 implementation cross-checks a representative subset.

## C. Evaluation design

- [x] Entire trajectories, not windows, are assigned to splits.
- [x] OOD pulse-family, base-parameter, distance, compound-parameter, and defect splits are frozen.
- [x] FNO, capacity-matched FNO, DeepONet, structure-only operators, a numerical anchor, and centered sensitivities run.
- [x] Ablations use the frozen optimizer/epoch budget; parameter counts and completed seed counts are reported.
- [x] Seeds, trajectory-aware confidence intervals, and paired tests are prespecified.
- [x] Training and online inference costs are reported with hardware/batching caveats; break-even excludes offline data generation and is labelled accordingly.

## D. Claim validity

- [x] Tau/anchor/source-jet components are tested through prespecified ablations; effects are reported per split rather than universally claimed.
- [x] The first-order defect expansion exhibits the predicted scaling on the smooth admissible control.
- [x] The reliability score identifies high-error predictions beyond chance across all stress splits.
- [x] No claim relies only on in-distribution average error.
- [x] Negative controls, compound-stress degradation, the stronger sensitivity comparator, and the destabilizing untapered pulse remain in the artifact.

## E. Reproducibility

- [x] Editable installation succeeds in the recorded Colab environment.
- [x] Fourteen unit/integration tests pass locally and on Colab.
- [x] The clean Colab pipeline contains every generation, audit, training, evaluation, postprocessing, and packaging command used by the frozen run.
- [x] Raw metrics, processed tables, figures, logs, checkpoints, code, notebook, and SHA-256 checksums are packaged.
