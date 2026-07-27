"""
Piezo amplifier design exploration (not part of the Ling paper).

Sizes bridge-type amplifiers around a PiezoDrive SCL070718-class stack
(7 mm x 7 mm x 18 mm, ~24 um stroke, ~1900 N blocked force):

- Single stack between the input ports
- Negative theta (limbs lean inward) for correct motion direction (outward)
- single_sided=True: symmetric inputs about a central actuator
- 2D sweeps over theta and flexure thickness (and optional materials)

Usage:
    mojo run design.mojo

Contour plots are written under `results_design/` (created if missing).
"""

from std.math import pi, sin, tan
from std.python import Python, PythonObject
from std.algorithm import parallelize
from std.sys.info import num_physical_cores

from model import MaterialProperties, GeometricParameters
from materials import (
    aluminum_6061,
    aluminum_7075,
    steel_304ss,
    steel_17_4ph,
    titanium_ti6al4v,
    beryllium_copper,
    invar_36,
    bambu_ppa_cf,
)
from geometry import rhombic, parallel, aligned, InputPortParams
from analysis import compute_results, make_output_mass_from_block
from plotting import configure_matplotlib_latex

comptime RESULTS_DIR: StaticString = "results_design"


def ensure_results_dir() raises:
    var os = Python.import_module("os")
    os.makedirs(RESULTS_DIR, exist_ok=True)


def results_path(name: String) -> String:
    return String(RESULTS_DIR) + "/" + name


# ============================================================================
# Piezo Stack Parameters (SCL070718 from PiezoDrive)
# ============================================================================

# Stack cross-section used to size the input port (SCL070718: 7x7x18 mm).
comptime PIEZO_WIDTH: Float64 = 7.0e-3  # m
comptime PIEZO_BLOCKED_FORCE: Float64 = 1900.0  # N
comptime PIEZO_STIFFNESS: Float64 = 100.0e6  # N/m (~100 N/um)


# ============================================================================
# Base Geometry Configuration (piezo-scaled)
# ============================================================================

# Input port sized for the stack plus clearance
comptime PIEZO_CLEARANCE: Float64 = 2.0e-3  # m; total clearance (~1 mm each side)
comptime L0_BASE: Float64 = PIEZO_WIDTH + PIEZO_CLEARANCE  # m; input-port height
comptime H0_BASE: Float64 = 5.0e-3  # m; input-port width

# Optional depth sweep (min == max keeps a single d)
comptime D_BASE_MIN: Float64 = 9.0e-3  # m; out-of-plane depth
comptime D_BASE_MAX: Float64 = 9.0e-3  # m
comptime D_BASE_STEP: Float64 = 1.0e-3  # m

# Limb dimensions
comptime L_TOTAL: Float64 = 15.0e-3  # m; total limb length (rhombic)
comptime L_FLEX: Float64 = 2.0e-3  # m; flexure hinge length
comptime L_LINK: Float64 = 3.0e-3  # m; rigid link length (parallel / aligned)
comptime H_LINK: Float64 = 5.0e-3  # m; link thickness (treated as rigid)

# Output port dimensions
comptime L_OUT: Float64 = 4.0e-3  # m; output port length
comptime H_OUT: Float64 = 5.0e-3  # m; output port height


# ============================================================================
# Sweep Configuration
# ============================================================================

comptime THETA_MIN: Float64 = -10.0  # degrees
comptime THETA_MAX: Float64 = -6.0  # degrees (avoid singularity near 0 deg)
comptime THETA_STEPS: Int = 100

comptime H_FLEX_MIN: Float64 = 0.4e-3  # m
comptime H_FLEX_MAX: Float64 = 0.5e-3  # m
comptime H_FLEX_STEPS: Int = 100


# ============================================================================
# Plotting
# ============================================================================

comptime PLOT_CMAP: StaticString = "coolwarm"


# ============================================================================
# Design Constraints
# ============================================================================

comptime RATIO_MIN: Float64 = 10.0  # minimum amplification ratio
comptime STIFFNESS_MAX: Float64 = 50.0  # maximum input stiffness (N/um)
comptime PRELOAD_MIN: Float64 = 200.0  # minimum preload force (N)

# If True, fill f1-f3 for frequency contours (adaptive Hz scan).
# If False, static-only maps (much faster).
comptime DESIGN_COMPUTE_FREQS: Bool = True
comptime DESIGN_FREQ_COARSE_STEP: Float64 = 50.0  # Hz
comptime DESIGN_FREQ_FINE_STEP: Float64 = 10.0  # Hz


# ============================================================================
# Helper Functions
# ============================================================================


def get_input_port() -> InputPortParams:
    """Input port dimensions sized for the piezo stack."""
    return InputPortParams(L0=L0_BASE, h0=H0_BASE)


# ============================================================================
# Geometry Factories for Negative Theta
# ============================================================================


def make_rhombic_geometry(
    theta_deg: Float64, h_flex: Float64, d: Float64
) -> GeometricParameters:
    """
    Rhombic geometry at the given theta (may be negative).

    Uniform thickness for flexures and link (classic rhombic layout).
    """
    return rhombic(
        L=L_TOTAL,
        h=h_flex,
        d=d,
        theta_deg=theta_deg,
        L_flex=L_FLEX,
        input_port=get_input_port(),
    )


def compute_H_from_theta(theta_deg: Float64) -> Float64:
    """Vertical offset H for a parallel amplifier from inclination theta."""
    var theta_rad = theta_deg * pi / 180.0
    return L_LINK * tan(-theta_rad)  # positive H when theta is negative


def make_parallel_geometry(
    theta_deg: Float64, h_flex: Float64, d: Float64
) -> GeometricParameters:
    """
    Parallel geometry at the given theta (typically negative).

    Vertical offset: H = L_link * tan(|theta|) with sign handled so H > 0
    for theta < 0. Input-port height scales with H:
    L_0 = L0_BASE + H (keep the port as short as practical).
    """
    var H = compute_H_from_theta(theta_deg)

    # Scale input-port height with H to accommodate the offset
    var L_0 = L0_BASE + H
    var input_port = InputPortParams(L0=L_0, h0=H0_BASE)

    return parallel(
        L_flex=L_FLEX,
        L_link=L_LINK,
        h_flex=h_flex,
        h_link=H_LINK,
        d=d,
        H=H,
        input_port=input_port,
    )


def make_aligned_geometry(
    theta_deg: Float64, h_flex: Float64, d: Float64
) -> GeometricParameters:
    """
    Aligned geometry at the given theta (may be negative).

    All active beams share the same inclination angle.
    """
    return aligned(
        L_flex=L_FLEX,
        L_link=L_LINK,
        h_flex=h_flex,
        h_link=H_LINK,
        d=d,
        theta_deg=theta_deg,
        input_port=get_input_port(),
    )


# ============================================================================
# Preload Estimation
# ============================================================================


def estimate_preload(theta_deg: Float64, k_in: Float64) -> Float64:
    """
    Rough piezo preload estimate for negative-theta geometry.

    When theta < 0, the limbs tend to close on the stack. Approximate
    preload displacement and force:

        delta ~= 2 * L_TOTAL * |sin(theta)|
        F_preload ~= k_in * delta

    Actual preload depends on assembly and compliance; treat this as order-of-magnitude.

    Args:
        theta_deg: Inclination angle (expected negative).
        k_in: Input stiffness (N/m).

    Returns:
        Estimated preload force (N).
    """
    var theta_rad = theta_deg * pi / 180.0
    var delta = 2.0 * L_TOTAL * sin(-theta_rad)  # positive when theta < 0
    return k_in * delta


# ============================================================================
# 2D Sweep for Single Structure/Material
# ============================================================================


@fieldwise_init
struct DesignResult(Copyable, ImplicitlyCopyable, Movable):
    var theta_deg: Float64
    var h_flex_mm: Float64
    var H_mm: Float64
    var ratio: Float64
    var ratio_eff: Float64
    var output_force: Float64
    var stiffness: Float64
    var output_stiffness: Float64
    var f1: Float64
    var f2: Float64
    var f3: Float64
    var preload: Float64
    var meets_constraints: Bool

    def __init__(out self):
        """Zero-initialized design point."""
        self.theta_deg = 0.0
        self.h_flex_mm = 0.0
        self.H_mm = 0.0
        self.ratio = 0.0
        self.ratio_eff = 0.0
        self.output_force = 0.0
        self.stiffness = 0.0
        self.output_stiffness = 0.0
        self.f1 = 0.0
        self.f2 = 0.0
        self.f3 = 0.0
        self.preload = 0.0
        self.meets_constraints = False


def run_2d_sweep(
    mat: MaterialProperties,
    structure: String,
    d: Float64,
    verbose: Bool = True,
) -> List[DesignResult]:
    """
    Run 2D parameter sweep over theta and h_flex.

    Args:
        mat: Material properties.
        structure: "rhombic", "parallel", or "aligned".
        d: Depth dimension in meters.
        verbose: Print progress updates.

    Returns:
        List of DesignResult for all grid points.
    """
    var n_total = THETA_STEPS * H_FLEX_STEPS
    var results = List[DesignResult]()
    for _ in range(n_total):
        results.append(DesignResult())

    var output_mass = make_output_mass_from_block(L_OUT, H_OUT, d, mat.rho)
    var theta_step = (THETA_MAX - THETA_MIN) / Float64(THETA_STEPS - 1)
    var h_step = (H_FLEX_MAX - H_FLEX_MIN) / Float64(H_FLEX_STEPS - 1)

    def eval_point(
        idx: Int,
    ) {
        mut results,
        read mat,
        read structure,
        read d,
        read output_mass,
        read theta_step,
        read h_step,
        read verbose,
        read n_total,
    }:
        var i = idx // H_FLEX_STEPS
        var j = idx % H_FLEX_STEPS
        if verbose and j == 0 and i % 10 == 0:
            print("  Progress:", i + 1, "/", THETA_STEPS, "theta values")

        var theta_deg = THETA_MIN + Float64(i) * theta_step
        var h_flex = H_FLEX_MIN + Float64(j) * h_step

        var geom: GeometricParameters
        if structure == "rhombic":
            geom = make_rhombic_geometry(theta_deg, h_flex, d)
        elif structure == "parallel":
            geom = make_parallel_geometry(theta_deg, h_flex, d)
        else:
            geom = make_aligned_geometry(theta_deg, h_flex, d)

        var analysis = compute_results(
            mat,
            geom,
            output_mass,
            input_mass=0.0,
            single_sided=True,
            compute_freqs=DESIGN_COMPUTE_FREQS,
            freq_coarse_step=DESIGN_FREQ_COARSE_STEP,
            freq_fine_step=DESIGN_FREQ_FINE_STEP,
        )

        var result = DesignResult()
        result.theta_deg = theta_deg
        result.h_flex_mm = h_flex * 1000.0
        if structure == "parallel":
            result.H_mm = compute_H_from_theta(theta_deg) * 1000.0
        else:
            result.H_mm = 0.0
        result.ratio = analysis.amplification_ratio
        result.stiffness = analysis.input_stiffness / 1.0e6
        result.output_stiffness = analysis.output_stiffness / 1.0e6
        var K_a = analysis.input_stiffness
        result.ratio_eff = (
            PIEZO_STIFFNESS / (PIEZO_STIFFNESS + K_a)
        ) * result.ratio
        result.output_force = PIEZO_BLOCKED_FORCE / result.ratio_eff
        result.f1 = analysis.f1()
        result.f2 = analysis.f2()
        result.f3 = analysis.f3()
        result.preload = estimate_preload(theta_deg, analysis.input_stiffness)
        result.meets_constraints = (
            result.ratio >= RATIO_MIN
            and result.stiffness <= STIFFNESS_MAX
            and result.preload >= PRELOAD_MIN
        )
        results[idx] = result

    parallelize(eval_point, n_total, num_physical_cores())
    return results^


# ============================================================================
# Plotting Functions
# ============================================================================


def plot_ratio_stiffness_contours(
    results: List[DesignResult],
    structure: String,
    material_name: String,
    d_mm: Float64,
) raises:
    """
    Three-panel contours: amplification ratio, input stiffness, output stiffness.

    For parallel amplifiers, also saves a version with H on the x-axis.
    """
    configure_matplotlib_latex()
    var plt = Python.import_module("matplotlib.pyplot")
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")

    var theta_vals = np.abs(np.linspace(THETA_MIN, THETA_MAX, THETA_STEPS))
    var h_vals = np.linspace(
        H_FLEX_MIN * 1000.0, H_FLEX_MAX * 1000.0, H_FLEX_STEPS
    )

    var H_vals_list = builtins.list()
    for i in range(THETA_STEPS):
        var theta_deg = THETA_MIN + Float64(i) * (
            THETA_MAX - THETA_MIN
        ) / Float64(THETA_STEPS - 1)
        H_vals_list.append(compute_H_from_theta(theta_deg) * 1000.0)  # mm
    var H_offset_vals = np.array(H_vals_list)

    var ratio_rows = builtins.list()
    var stiff_rows = builtins.list()
    var out_stiff_rows = builtins.list()

    for i in range(THETA_STEPS):
        var ratio_row = builtins.list()
        var stiff_row = builtins.list()
        var out_stiff_row = builtins.list()

        for j in range(H_FLEX_STEPS):
            var idx = i * H_FLEX_STEPS + j
            ratio_row.append(results[idx].ratio)
            stiff_row.append(results[idx].stiffness)
            out_stiff_row.append(results[idx].output_stiffness)

        ratio_rows.append(ratio_row)
        stiff_rows.append(stiff_row)
        out_stiff_rows.append(out_stiff_row)

    var ratio_grid = np.abs(np.array(ratio_rows))
    var stiff_grid = np.array(stiff_rows)
    var out_stiff_grid = np.array(out_stiff_rows)

    var d_str = String(d_mm)

    def save_mechanics_figure(
        x_vals: PythonObject,
        x_label: String,
        filename_suffix: String,
        plt: PythonObject,
        structure: String,
        material_name: String,
        d_str: String,
        h_vals: PythonObject,
        ratio_grid: PythonObject,
        stiff_grid: PythonObject,
        out_stiff_grid: PythonObject,
    ) raises:
        var fig_info = plt.subplots(1, 3)
        var fig = fig_info[0]
        var axes = fig_info[1]
        fig.set_size_inches(15, 5)

        fig.suptitle(
            structure.upper()
            + r" amplifier -- "
            + material_name
            + r" ($d="
            + d_str
            + r"\,\mathrm{mm}$)",
            fontsize=14,
        )

        var ax1 = axes[0]
        var c1 = ax1.contourf(
            x_vals, h_vals, ratio_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c1, ax=ax1)
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax1.set_title(r"(a) Amplification ratio")

        var ax2 = axes[1]
        var c2 = ax2.contourf(
            x_vals, h_vals, stiff_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c2, ax=ax2)
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax2.set_title(r"(b) Input stiffness (N/$\mu$m)")

        var ax3 = axes[2]
        var c3 = ax3.contourf(
            x_vals, h_vals, out_stiff_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c3, ax=ax3)
        ax3.set_xlabel(x_label)
        ax3.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax3.set_title(r"(c) Output stiffness (N/$\mu$m)")

        plt.tight_layout()

        var filename = results_path(
            structure
            + "_"
            + material_name.replace(" ", "_")
            + "_d_"
            + d_str
            + "mm_mechanics"
            + filename_suffix
            + ".png"
        )
        plt.savefig(filename, dpi=150)
        print("Saved:", filename)
        _ = plt.close(fig)

    save_mechanics_figure(
        theta_vals,
        r"$\theta$ (deg)",
        String("_theta"),
        plt,
        structure,
        material_name,
        d_str,
        h_vals,
        ratio_grid,
        stiff_grid,
        out_stiff_grid,
    )

    if structure == "parallel":
        save_mechanics_figure(
            H_offset_vals,
            r"$H$ (mm)",
            String("_H"),
            plt,
            structure,
            material_name,
            d_str,
            h_vals,
            ratio_grid,
            stiff_grid,
            out_stiff_grid,
        )


def plot_frequency_contours(
    results: List[DesignResult],
    structure: String,
    material_name: String,
    d_mm: Float64,
) raises:
    """
    Three-panel contours for natural frequencies f1, f2, and f3.

    For parallel amplifiers, also saves a version with H on the x-axis.
    """
    configure_matplotlib_latex()
    var plt = Python.import_module("matplotlib.pyplot")
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")

    var theta_vals = np.abs(np.linspace(THETA_MIN, THETA_MAX, THETA_STEPS))
    var h_vals = np.linspace(
        H_FLEX_MIN * 1000.0, H_FLEX_MAX * 1000.0, H_FLEX_STEPS
    )

    var H_vals_list = builtins.list()
    for i in range(THETA_STEPS):
        var theta_deg = THETA_MIN + Float64(i) * (
            THETA_MAX - THETA_MIN
        ) / Float64(THETA_STEPS - 1)
        H_vals_list.append(compute_H_from_theta(theta_deg) * 1000.0)  # mm
    var H_offset_vals = np.array(H_vals_list)

    var f1_rows = builtins.list()
    var f2_rows = builtins.list()
    var f3_rows = builtins.list()

    for i in range(THETA_STEPS):
        var f1_row = builtins.list()
        var f2_row = builtins.list()
        var f3_row = builtins.list()

        for j in range(H_FLEX_STEPS):
            var idx = i * H_FLEX_STEPS + j
            f1_row.append(results[idx].f1)
            f2_row.append(results[idx].f2)
            f3_row.append(results[idx].f3)

        f1_rows.append(f1_row)
        f2_rows.append(f2_row)
        f3_rows.append(f3_row)

    var f1_grid = np.array(f1_rows)
    var f2_grid = np.array(f2_rows)
    var f3_grid = np.array(f3_rows)

    var d_str = String(d_mm)

    def save_frequency_figure(
        x_vals: PythonObject,
        x_label: String,
        filename_suffix: String,
        plt: PythonObject,
        structure: String,
        material_name: String,
        d_str: String,
        h_vals: PythonObject,
        f1_grid: PythonObject,
        f2_grid: PythonObject,
        f3_grid: PythonObject,
    ) raises:
        var fig_info = plt.subplots(1, 3)
        var fig = fig_info[0]
        var axes = fig_info[1]
        fig.set_size_inches(15, 5)

        fig.suptitle(
            structure.upper()
            + r" amplifier -- "
            + material_name
            + r" ($d="
            + d_str
            + r"\,\mathrm{mm}$) -- natural frequencies",
            fontsize=14,
        )

        var ax1 = axes[0]
        var c1 = ax1.contourf(
            x_vals, h_vals, f1_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c1, ax=ax1)
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax1.set_title(r"(a) $f_1$ (Hz)")

        var ax2 = axes[1]
        var c2 = ax2.contourf(
            x_vals, h_vals, f2_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c2, ax=ax2)
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax2.set_title(r"(b) $f_2$ (Hz)")

        var ax3 = axes[2]
        var c3 = ax3.contourf(
            x_vals, h_vals, f3_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c3, ax=ax3)
        ax3.set_xlabel(x_label)
        ax3.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax3.set_title(r"(c) $f_3$ (Hz)")

        plt.tight_layout()

        var filename = results_path(
            structure
            + "_"
            + material_name.replace(" ", "_")
            + "_d_"
            + d_str
            + "mm_frequencies"
            + filename_suffix
            + ".png"
        )
        plt.savefig(filename, dpi=150)
        print("Saved:", filename)
        _ = plt.close(fig)

    save_frequency_figure(
        theta_vals,
        r"$\theta$ (deg)",
        String("_theta"),
        plt,
        structure,
        material_name,
        d_str,
        h_vals,
        f1_grid,
        f2_grid,
        f3_grid,
    )

    if structure == "parallel":
        save_frequency_figure(
            H_offset_vals,
            r"$H$ (mm)",
            String("_H"),
            plt,
            structure,
            material_name,
            d_str,
            h_vals,
            f1_grid,
            f2_grid,
            f3_grid,
        )


def plot_effective_ratio_contours(
    results: List[DesignResult],
    structure: String,
    material_name: String,
    d_mm: Float64,
) raises:
    """
    Contours of R, input stiffness, and effective ratio R_eff.

    R_eff = (K_p / (K_p + K_a)) * R accounts for piezo-structure stiffness matching.
    Parallel layouts also get an H-axis variant of each figure.
    """
    configure_matplotlib_latex()
    var plt = Python.import_module("matplotlib.pyplot")
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")

    var theta_vals = np.abs(np.linspace(THETA_MIN, THETA_MAX, THETA_STEPS))
    var h_vals = np.linspace(
        H_FLEX_MIN * 1000.0, H_FLEX_MAX * 1000.0, H_FLEX_STEPS
    )

    var H_vals_list = builtins.list()
    for i in range(THETA_STEPS):
        var theta_deg = THETA_MIN + Float64(i) * (
            THETA_MAX - THETA_MIN
        ) / Float64(THETA_STEPS - 1)
        H_vals_list.append(compute_H_from_theta(theta_deg) * 1000.0)  # mm
    var H_offset_vals = np.array(H_vals_list)

    var ratio_rows = builtins.list()
    var stiff_rows = builtins.list()
    var ratio_eff_rows = builtins.list()

    for i in range(THETA_STEPS):
        var ratio_row = builtins.list()
        var stiff_row = builtins.list()
        var ratio_eff_row = builtins.list()

        for j in range(H_FLEX_STEPS):
            var idx = i * H_FLEX_STEPS + j
            ratio_row.append(results[idx].ratio)
            stiff_row.append(results[idx].stiffness)
            ratio_eff_row.append(results[idx].ratio_eff)

        ratio_rows.append(ratio_row)
        stiff_rows.append(stiff_row)
        ratio_eff_rows.append(ratio_eff_row)

    var ratio_grid = np.abs(np.array(ratio_rows))
    var stiff_grid = np.array(stiff_rows)
    var ratio_eff_grid = np.abs(np.array(ratio_eff_rows))

    var d_str = String(d_mm)

    def save_effective_ratio_figure(
        x_vals: PythonObject,
        x_label: String,
        filename_suffix: String,
        plt: PythonObject,
        structure: String,
        material_name: String,
        d_str: String,
        h_vals: PythonObject,
        ratio_grid: PythonObject,
        stiff_grid: PythonObject,
        ratio_eff_grid: PythonObject,
    ) raises:
        var fig_info = plt.subplots(1, 3)
        var fig = fig_info[0]
        var axes = fig_info[1]
        fig.set_size_inches(15, 5)

        fig.suptitle(
            structure.upper()
            + r" amplifier -- "
            + material_name
            + r" ($d="
            + d_str
            + r"\,\mathrm{mm}$) -- effective amplification",
            fontsize=14,
        )

        var ax1 = axes[0]
        var c1 = ax1.contourf(
            x_vals, h_vals, ratio_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c1, ax=ax1)
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax1.set_title(r"(a) Amplification ratio $R$")

        var ax2 = axes[1]
        var c2 = ax2.contourf(
            x_vals, h_vals, stiff_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c2, ax=ax2)
        ax2.set_xlabel(x_label)
        ax2.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax2.set_title(r"(b) Input stiffness (N/$\mu$m)")

        var ax3 = axes[2]
        var c3 = ax3.contourf(
            x_vals, h_vals, ratio_eff_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c3, ax=ax3)
        ax3.set_xlabel(x_label)
        ax3.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")
        ax3.set_title(r"(c) Effective ratio $R_{\mathrm{eff}}$")

        plt.tight_layout()

        var filename = results_path(
            structure
            + "_"
            + material_name.replace(" ", "_")
            + "_d_"
            + d_str
            + "mm_effective_ratio"
            + filename_suffix
            + ".png"
        )
        plt.savefig(filename, dpi=150)
        print("Saved:", filename)
        _ = plt.close(fig)

    save_effective_ratio_figure(
        theta_vals,
        r"$\theta$ (deg)",
        String("_theta"),
        plt,
        structure,
        material_name,
        d_str,
        h_vals,
        ratio_grid,
        stiff_grid,
        ratio_eff_grid,
    )

    if structure == "parallel":
        save_effective_ratio_figure(
            H_offset_vals,
            r"$H$ (mm)",
            String("_H"),
            plt,
            structure,
            material_name,
            d_str,
            h_vals,
            ratio_grid,
            stiff_grid,
            ratio_eff_grid,
        )


def plot_output_force_contours(
    results: List[DesignResult],
    structure: String,
    material_name: String,
    d_mm: Float64,
) raises:
    """
    Contour of estimated output force F_out = F_blocked / R_eff.

    Uses PIEZO_BLOCKED_FORCE. Parallel layouts also get an H-axis variant.
    """
    configure_matplotlib_latex()
    var plt = Python.import_module("matplotlib.pyplot")
    var np = Python.import_module("numpy")
    var builtins = Python.import_module("builtins")

    var theta_vals = np.abs(np.linspace(THETA_MIN, THETA_MAX, THETA_STEPS))
    var h_vals = np.linspace(
        H_FLEX_MIN * 1000.0, H_FLEX_MAX * 1000.0, H_FLEX_STEPS
    )

    var H_vals_list = builtins.list()
    for i in range(THETA_STEPS):
        var theta_deg = THETA_MIN + Float64(i) * (
            THETA_MAX - THETA_MIN
        ) / Float64(THETA_STEPS - 1)
        H_vals_list.append(compute_H_from_theta(theta_deg) * 1000.0)  # mm
    var H_offset_vals = np.array(H_vals_list)

    var force_rows = builtins.list()

    for i in range(THETA_STEPS):
        var force_row = builtins.list()

        for j in range(H_FLEX_STEPS):
            var idx = i * H_FLEX_STEPS + j
            force_row.append(results[idx].output_force)

        force_rows.append(force_row)

    var force_grid = np.array(force_rows)

    var d_str = String(d_mm)

    def save_force_figure(
        x_vals: PythonObject,
        x_label: String,
        filename_suffix: String,
        plt: PythonObject,
        structure: String,
        material_name: String,
        d_str: String,
        h_vals: PythonObject,
        force_grid: PythonObject,
    ) raises:
        var fig_info = plt.subplots(1, 1)
        var fig = fig_info[0]
        var ax = fig_info[1]
        fig.set_size_inches(8, 6)

        ax.set_title(
            structure.upper()
            + r" amplifier -- "
            + material_name
            + r" ($d="
            + d_str
            + r"\,\mathrm{mm}$) -- output force (N)",
            fontsize=14,
        )

        var c = ax.contourf(
            x_vals, h_vals, force_grid.T, 20, cmap=PythonObject(PLOT_CMAP)
        )
        plt.colorbar(c, ax=ax)
        ax.set_xlabel(x_label)
        ax.set_ylabel(r"$h_{\mathrm{flex}}$ (mm)")

        plt.tight_layout()

        var filename = results_path(
            structure
            + "_"
            + material_name.replace(" ", "_")
            + "_d_"
            + d_str
            + "mm_output_force"
            + filename_suffix
            + ".png"
        )
        plt.savefig(filename, dpi=150)
        print("Saved:", filename)
        _ = plt.close(fig)

    save_force_figure(
        theta_vals,
        r"$\theta$ (deg)",
        String("_theta"),
        plt,
        structure,
        material_name,
        d_str,
        h_vals,
        force_grid,
    )

    if structure == "parallel":
        save_force_figure(
            H_offset_vals,
            r"$H$ (mm)",
            String("_H"),
            plt,
            structure,
            material_name,
            d_str,
            h_vals,
            force_grid,
        )


# ============================================================================
# Ranking and Summary
# ============================================================================


def find_best_configurations(
    all_results: List[DesignResult],
    structure: String,
    material: String,
    top_n: Int = 5,
) -> List[DesignResult]:
    """
    Return up to top_n feasible designs, sorted by amplification ratio (descending).
    """
    var valid = List[DesignResult]()

    for i in range(len(all_results)):
        if all_results[i].meets_constraints:
            valid.append(all_results[i].copy())

    # Bubble sort by ratio (descending); fine for small top-N lists
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if valid[j].ratio > valid[i].ratio:
                var temp = valid[i].copy()
                valid[i] = valid[j].copy()
                valid[j] = temp^

    # Return top N
    var result = List[DesignResult]()
    for i in range(min(top_n, len(valid))):
        result.append(valid[i].copy())

    return result^


# ============================================================================
# Main Entry Point
# ============================================================================


def main() raises:
    """Run full design exploration; plots go under results_design/."""
    ensure_results_dir()

    print("\n" + "#" * 70)
    print("#  PIEZO AMPLIFIER DESIGN EXPLORATION")
    print("#  Stack: SCL070718 (7x7x18mm, ~24um stroke)")
    print("#  Plots -> ", RESULTS_DIR, "/")
    print("#" * 70)

    # Define materials and structures to explore
    var structures = List[String]()
    # structures.append("rhombic")
    structures.append("parallel")
    # structures.append("aligned")

    # Material info (name, properties pairs)
    var mat_names = List[String]()
    # mat_names.append("Al6061")
    mat_names.append("Al7075")
    # mat_names.append("SS304")
    mat_names.append("SS17-4PH")
    # mat_names.append("Ti6Al4V")
    # mat_names.append("BeCu")
    # mat_names.append("Invar36")
    # mat_names.append("BambuPPA-CF")

    # Collect all top results for final ranking
    var all_top_results = List[DesignResult]()
    var total_plots = 0

    # Outer loop over D_BASE values
    var d = D_BASE_MIN
    while d <= D_BASE_MAX + 1e-6:
        var d_mm = d * 1000.0
        print("\n" + "=" * 70)
        print("D_BASE =", d_mm, "mm")
        print("=" * 70)

        # Run sweeps for each combination
        for s_idx in range(len(structures)):
            var structure = structures[s_idx]

            for m_idx in range(len(mat_names)):
                var mat_name = mat_names[m_idx]
                var mat: MaterialProperties

                if mat_name == "Al6061":
                    mat = aluminum_6061()
                elif mat_name == "Al7075":
                    mat = aluminum_7075()
                elif mat_name == "SS304":
                    mat = steel_304ss()
                elif mat_name == "SS17-4PH":
                    mat = steel_17_4ph()
                elif mat_name == "Ti6Al4V":
                    mat = titanium_ti6al4v()
                elif mat_name == "BeCu":
                    mat = beryllium_copper()
                elif mat_name == "Invar36":
                    mat = invar_36()
                elif mat_name == "BambuPPA-CF":
                    mat = bambu_ppa_cf()
                else:
                    raise Error("Unknown material: " + mat_name)

                print("\n" + "-" * 50)
                print("Running:", structure, "-", mat_name, "- d =", d_mm, "mm")
                print("-" * 50)

                # Run 2D sweep
                var results = run_2d_sweep(mat, structure, d, verbose=True)

                # Generate contour plots (4 separate files)
                try:
                    plot_ratio_stiffness_contours(
                        results, structure, mat_name, d_mm
                    )
                    plot_frequency_contours(results, structure, mat_name, d_mm)
                    plot_effective_ratio_contours(
                        results, structure, mat_name, d_mm
                    )
                    plot_output_force_contours(
                        results, structure, mat_name, d_mm
                    )
                    total_plots += 4
                except e:
                    print("Plotting error:", e)

                # Find best configurations
                var best = find_best_configurations(
                    results, structure, mat_name, top_n=3
                )
                print("Found", len(best), "configurations meeting constraints")

                # Add to global ranking
                for i in range(len(best)):
                    all_top_results.append(best[i].copy())

        d += D_BASE_STEP

    # Print summary
    print("\n" + "#" * 70)
    print("#  DESIGN EXPLORATION COMPLETE")
    print("#" * 70)
    print("\nGenerated", total_plots, "contour plot files")
    print("Total configurations meeting constraints:", len(all_top_results))
