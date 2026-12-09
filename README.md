# Solver-Anchored Neural Operators for Near-Integrable Hirota and KdV Dynamics (HirotaBridge): Reproducibility Code, Benchmark Data, and Vector Figures (v1.0.0)

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, R2-reconciled T4_v1 baselines, 5-seed N=256 GPU confirmation (T4_v2 Hirota-NLS and KdV_v2 Perturbed KdV), and V2 vector figures for HirotaBridge.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
