# Bridge-type flexure amplifiers (Mojo)

Mojo reimplementation of the **two-port dynamic stiffness model** for three bridge-type displacement amplifiers (rhombic, parallel, aligned) from:

> Mingxiang Ling, *A general two-port dynamic stiffness model and static/dynamic comparison for three bridge-type flexure displacement amplifiers*, [Mechanical Systems and Signal Processing **119** (2019) 486-500](https://doi.org/10.1016/j.ymssp.2018.10.007).

The library computes amplification ratio, input/output stiffness, and the first three natural frequencies. Core units are SI (m, N, Pa, Hz).

## Setup

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

```bash
uv sync
```

**LaTeX:** plots use matplotlib's LaTeX text rendering. Install a TeX distribution so `pdflatex` is on `PATH`. Without it, figure generation fails when saving labels that use Greek letters and math notation.

## Paper validation

```bash
uv run mojo run paper.mojo
```

Section 3 single-point checks and parameter sweeps. This writes three figures to `results_paper/` (each as PNG and SVG) that are almost identical to the figures in the paper:

| Image File | Paper | Content |
|------------|-------|---------|
| `fig4_rhombic` | Fig. 4 | theta sweep + literature comparisons |
| `fig5_parallel` | Fig. 5 | *H* sweep + comparisons |
| `fig6_aligned` | Fig. 6 | aligned theta sweep |

## Design exploration

```bash
uv run mojo run design.mojo
```

This is not part of the paper. I used the original method and built an extra tool around it to evaluate my custom piezo-driven layouts (based on a [SCL070718](https://www.piezodrive.com/product/7x7x18mm-closed-loop-stack-actuator-scl070718/) piezo stack, negative theta for preload, multi-material sweeps over angle and flexure thickness). Contours are written to `results_design/`.

Each design metric is a separate square colormap (PNG+SVG): amplification ratio \(R\), input/output stiffness, effective ratio \(R_{\mathrm{eff}}\), natural frequencies \(f_1\)–\(f_3\), and output force \(F_{\mathrm{out}}\). Parallel layouts also get an \(H\)-axis variant of each figure.

Edit `design.mojo` to change the study: sweep bounds and resolution and plot colormap are module-level `comptime` constants; which structures and materials run is set in `main()`.

## Layout

| Module | Role |
|--------|------|
| `model.mojo` | Two-port / transfer-matrix core |
| `geometry.mojo` | Rhombic / parallel / aligned factories |
| `materials.mojo` | Material presets |
| `analysis.mojo` | `compute_results` API |
| `sweeps.mojo` | 1D parameter sweeps (multi-core) |
| `references.mojo` | Literature ratios for Fig. 4-5 |
| `plotting.mojo` | Matplotlib helpers |
| `paper.mojo` | Paper validation |
| `design.mojo` | Piezo design tool |
