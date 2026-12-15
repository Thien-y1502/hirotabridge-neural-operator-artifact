# Solver-Anchored Neural Operators for Near-Integrable Hirota and KdV Dynamics (HirotaBridge)

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, R2-reconciled T4_v1 baselines, 5-seed N=256 GPU confirmation (T4_v2 Hirota-NLS and KdV_v2 Perturbed KdV), and V2 vector figures for HirotaBridge.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## Oversize File Exclusions (>= 20 MiB GitHub Cap)

The following raw artifact files exceed the 20 MiB per-file public repository cap and are summarized via scripts/tables above:

- `experiments/results/kdv_v2/data/train.npz (29.34 MiB)`
- `experiments/results/t4_v2/data/train.npz (78.52 MiB)`

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

All original PyTorch FNO, DeepONet, and HirotaBridge GPU scripts (`experiments/`, `reproducibility/HirotaBridge_Q1/`) remain intact for provenance. For fast zero-PyTorch CPU reproduction, run the companion `scikit-learn` (`Ridge` and `MLPRegressor` spectral-mode bilinear-gated operators wrapped around the pure-NumPy Strang--RK4 integrable soliton anchor and two-factor adaptive OOD contraction gate) directly on the archived $N=256$ Hirota trajectories and GPU result tables:

```bash
pip install -r requirements_cpu.txt
py -3.12 run_sklearn_repro.py
```

Verified ID vs. OOD diagnostics and summary plots are written to `outputs_cpu/` in under 10 seconds.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
