"""
Matplotlib plotting helpers for flexure amplifier sweeps.

Builds paper-style figures from `Sweep1DResults` via Python interop
(`std.python`). Prefer paths under `results_paper/` when saving from `paper.mojo`.

Plot labels use LaTeX (matplotlib `text.usetex`). A working LaTeX installation
is required on the host (e.g. TeX Live / MiKTeX).

Usage:
    from plotting import plot_sweep_1d, plot_rhombic_with_comparisons

    var results = sweep_rhombic_theta(...)
    plot_sweep_1d(
        results,
        "results_paper/fig6_aligned",
        title_prefix="Aligned Amplifier",
    )
"""

from std.python import Python, PythonObject
from sweeps import Sweep1DResults
from references import RhombicComparisonResults, ParallelComparisonResults


def save_figure(plt: PythonObject, base_path: String, dpi: Int = 600) raises:
    """
    Save the current matplotlib figure as PNG and SVG.

    Args:
        plt: matplotlib.pyplot module.
        base_path: Path without extension (e.g. "results_paper/fig4_rhombic").
        dpi: Resolution for the PNG (SVG is vector and ignores dpi).
    """
    var png_path = base_path + ".png"
    var svg_path = base_path + ".svg"
    plt.savefig(png_path, dpi=dpi)
    plt.savefig(svg_path)
    print("Saved:", png_path, "and", svg_path)


def configure_matplotlib_design() raises:
    """
    Enable LaTeX text rendering for design exploration figures.

    Requires a system LaTeX install (pdflatex and common packages).
    """
    var plt = Python.import_module("matplotlib.pyplot")
    var mpl = Python.import_module("matplotlib")
    # Headless-safe backend before creating figures.
    try:
        mpl.use("Agg")
    except e:
        pass
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 20
    plt.rcParams["axes.labelsize"] = 24
    plt.rcParams["axes.titlesize"] = 16
    plt.rcParams["legend.fontsize"] = 24
    plt.rcParams["xtick.labelsize"] = 20
    plt.rcParams["ytick.labelsize"] = 20
    # amsmath helps \mathrm and related macros in labels.
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def configure_matplotlib_paper() raises:
    """
    Enable LaTeX text rendering for paper validation figures.

    Same setup as design, with compact font sizes from the last commit.
    Requires a system LaTeX install (pdflatex and common packages).
    """
    var plt = Python.import_module("matplotlib.pyplot")
    var mpl = Python.import_module("matplotlib")
    # Headless-safe backend before creating figures.
    try:
        mpl.use("Agg")
    except e:
        pass
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["font.size"] = 10
    plt.rcParams["legend.fontsize"] = 9
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    # amsmath helps \mathrm and related macros in labels.
    plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"


def _axis_label_from_param(param_name: String, param_unit: String) -> String:
    if param_name == "theta":
        return r"$\theta$ (deg)"
    if param_name == "H":
        return r"$H$ (mm)"
    return param_name + " (" + param_unit + ")"


# ============================================================================
# Core Plotting Function
# ============================================================================


def plot_sweep_1d(
    results: Sweep1DResults,
    filename: String,
    title_prefix: String = "",
) raises:
    """
    Generate the standard 3-subplot figure (ratio, stiffness, frequencies).

    Args:
        results: Sweep1DResults from any sweep function.
        filename: Output path without extension (e.g. "results_paper/fig6_aligned").
            Writes both `.png` and `.svg`.
        title_prefix: Optional prefix for subplot titles.

    Raises:
        If matplotlib or LaTeX is unavailable or plotting fails.
    """
    configure_matplotlib_paper()
    var plt = Python.import_module("matplotlib.pyplot")
    var builtins = Python.import_module("builtins")

    var x_vals = builtins.list()
    var ratios = builtins.list()
    var stiffnesses = builtins.list()
    var f1_vals = builtins.list()
    var f2_vals = builtins.list()
    var f3_vals = builtins.list()

    for i in range(len(results.param_values)):
        x_vals.append(results.param_values[i])
        ratios.append(results.ratios[i])
        stiffnesses.append(results.stiffnesses[i])
        f1_vals.append(results.f1[i])
        f2_vals.append(results.f2[i])
        f3_vals.append(results.f3[i])

    var fig = plt.figure()
    fig.set_size_inches(8, 12)

    var x_label = _axis_label_from_param(results.param_name, results.param_unit)

    var ax1 = plt.subplot(3, 1, 1)
    ax1.plot(x_vals, ratios, "r-")
    ax1.set_ylabel(r"Amplification ratio")
    if title_prefix:
        ax1.set_title(
            r"(a) " + title_prefix + r" -- displacement amplification ratio"
        )
    else:
        ax1.set_title(r"(a) Displacement amplification ratio")
    ax1.grid(True)
    var legend_a = builtins.list()
    legend_a.append(r"Model")
    ax1.legend(legend_a)

    var ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x_vals, stiffnesses, "r-")
    ax2.set_ylabel(r"Input stiffness (N/$\mu$m)")
    if title_prefix:
        ax2.set_title(r"(b) " + title_prefix + r" -- input stiffness")
    else:
        ax2.set_title(r"(b) Input stiffness")
    ax2.grid(True)

    var ax3 = plt.subplot(3, 1, 3)
    ax3.plot(x_vals, f1_vals, "r-")
    ax3.plot(x_vals, f2_vals, "g--")
    ax3.plot(x_vals, f3_vals, "b-.")
    ax3.set_ylabel(r"Natural frequency (Hz)")
    ax3.set_xlabel(x_label)
    if title_prefix:
        ax3.set_title(r"(c) " + title_prefix + r" -- natural frequencies")
    else:
        ax3.set_title(r"(c) First three in-plane natural frequencies")
    ax3.grid(True)
    var legend_c = builtins.list()
    legend_c.append(r"$1^{\mathrm{st}}$ mode")
    legend_c.append(r"$2^{\mathrm{nd}}$ mode")
    legend_c.append(r"$3^{\mathrm{rd}}$ mode")
    ax3.legend(legend_c)

    plt.tight_layout()
    save_figure(plt, filename)
    _ = plt.close(fig)


# ============================================================================
# Rhombic Plotting with Comparison Curves
# ============================================================================


def plot_rhombic_with_comparisons(
    results: Sweep1DResults,
    comparisons: RhombicComparisonResults,
    filename: String,
) raises:
    """
    Plot a rhombic sweep with literature comparison curves (Figure 4).

    Args:
        results: From `sweep_rhombic_theta`.
        comparisons: From `generate_rhombic_comparisons`.
        filename: Output path without extension; writes `.png` and `.svg`.
    """
    configure_matplotlib_paper()
    var plt = Python.import_module("matplotlib.pyplot")
    var builtins = Python.import_module("builtins")

    var x_vals = builtins.list()
    var ratios = builtins.list()
    var stiffnesses = builtins.list()
    var f1_vals = builtins.list()
    var f2_vals = builtins.list()
    var f3_vals = builtins.list()
    var r23_py = builtins.list()
    var r28_py = builtins.list()
    var r31_py = builtins.list()

    for i in range(len(results.param_values)):
        x_vals.append(results.param_values[i])
        ratios.append(results.ratios[i])
        stiffnesses.append(results.stiffnesses[i])
        f1_vals.append(results.f1[i])
        f2_vals.append(results.f2[i])
        f3_vals.append(results.f3[i])
        r23_py.append(comparisons.ref23[i])
        r28_py.append(comparisons.ref28[i])
        r31_py.append(comparisons.ref31[i])

    var fig = plt.figure()
    fig.set_size_inches(8, 12)

    var ax1 = plt.subplot(3, 1, 1)
    ax1.plot(x_vals, ratios, "r-")
    ax1.plot(x_vals, r23_py, "k-")
    ax1.plot(x_vals, r28_py, "g--")
    ax1.plot(x_vals, r31_py, "b-.")
    ax1.set_ylabel(r"Amplification ratio")
    ax1.set_title(r"(a) Displacement amplification ratio")
    ax1.grid(True)
    var legend_a = builtins.list()
    legend_a.append(r"Proposed model")
    legend_a.append(r"Ref.\ [23]")
    legend_a.append(r"Ref.\ [28]")
    legend_a.append(r"Ref.\ [31]")
    ax1.legend(legend_a)

    var ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x_vals, stiffnesses, "r-")
    ax2.set_ylabel(r"Input stiffness (N/$\mu$m)")
    ax2.set_title(r"(b) Input stiffness")
    ax2.grid(True)

    var ax3 = plt.subplot(3, 1, 3)
    ax3.plot(x_vals, f1_vals, "r-")
    ax3.plot(x_vals, f2_vals, "g--")
    ax3.plot(x_vals, f3_vals, "b-.")
    ax3.set_ylabel(r"Natural frequency (Hz)")
    ax3.set_xlabel(r"$\theta$ (deg)")
    ax3.set_title(r"(c) First three in-plane natural frequencies")
    ax3.grid(True)
    var legend_c = builtins.list()
    legend_c.append(r"$1^{\mathrm{st}}$ mode")
    legend_c.append(r"$2^{\mathrm{nd}}$ mode")
    legend_c.append(r"$3^{\mathrm{rd}}$ mode")
    ax3.legend(legend_c)

    plt.tight_layout()
    save_figure(plt, filename)
    _ = plt.close(fig)


# ============================================================================
# Parallel Plotting with Comparison Curves
# ============================================================================


def plot_parallel_with_comparisons(
    results: Sweep1DResults,
    comparisons: ParallelComparisonResults,
    filename: String,
) raises:
    """
    Plot a parallel H-sweep with literature comparison curves (Figure 5).

    Args:
        results: From `sweep_parallel_H`.
        comparisons: From `generate_parallel_comparisons`.
        filename: Output path without extension; writes `.png` and `.svg`.
    """
    configure_matplotlib_paper()
    var plt = Python.import_module("matplotlib.pyplot")
    var builtins = Python.import_module("builtins")

    var x_vals = builtins.list()
    var ratios = builtins.list()
    var stiffnesses = builtins.list()
    var f1_vals = builtins.list()
    var f2_vals = builtins.list()
    var f3_vals = builtins.list()
    var r23_py = builtins.list()
    var r25_py = builtins.list()
    var r26_py = builtins.list()
    var r31_py = builtins.list()

    for i in range(len(results.param_values)):
        x_vals.append(results.param_values[i])
        ratios.append(results.ratios[i])
        stiffnesses.append(results.stiffnesses[i])
        f1_vals.append(results.f1[i])
        f2_vals.append(results.f2[i])
        f3_vals.append(results.f3[i])
        r23_py.append(comparisons.ref23[i])
        r25_py.append(comparisons.ref25[i])
        r26_py.append(comparisons.ref26[i])
        r31_py.append(comparisons.ref31[i])

    var fig = plt.figure()
    fig.set_size_inches(8, 12)

    var ax1 = plt.subplot(3, 1, 1)
    ax1.plot(x_vals, ratios, "r-")
    ax1.plot(x_vals, r23_py, "k-")
    ax1.plot(x_vals, r25_py, "c--")
    ax1.plot(x_vals, r26_py, "b-.")
    ax1.plot(x_vals, r31_py, "m:")
    ax1.set_ylabel(r"Amplification ratio")
    ax1.set_title(r"(a) Displacement amplification ratio")
    ax1.grid(True)
    var legend_a = builtins.list()
    legend_a.append(r"Model")
    legend_a.append(r"Ref.\ [23]")
    legend_a.append(r"Ref.\ [25]")
    legend_a.append(r"Ref.\ [26]")
    legend_a.append(r"Ref.\ [31]")
    ax1.legend(legend_a)

    var ax2 = plt.subplot(3, 1, 2)
    ax2.plot(x_vals, stiffnesses, "r-")
    ax2.set_ylabel(r"Input stiffness (N/$\mu$m)")
    ax2.set_title(r"(b) Input stiffness")
    ax2.grid(True)

    var ax3 = plt.subplot(3, 1, 3)
    ax3.plot(x_vals, f1_vals, "r-")
    ax3.plot(x_vals, f2_vals, "g--")
    ax3.plot(x_vals, f3_vals, "b-.")
    ax3.set_ylabel(r"Natural frequency (Hz)")
    ax3.set_xlabel(r"$H$ (mm)")
    ax3.set_title(r"(c) Natural frequencies")
    ax3.grid(True)
    var legend_c = builtins.list()
    legend_c.append(r"$1^{\mathrm{st}}$ mode")
    legend_c.append(r"$2^{\mathrm{nd}}$ mode")
    legend_c.append(r"$3^{\mathrm{rd}}$ mode")
    ax3.legend(legend_c)

    plt.tight_layout()
    save_figure(plt, filename)
    _ = plt.close(fig)
