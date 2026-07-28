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

Square single-metric contour plots are written under `results_design/`
(created if missing); each figure is PNG+SVG.
"""

from std.math import pi, tan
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
from plotting import configure_matplotlib_design, save_figure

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


def run_2d_sweep(
    mat: MaterialProperties,
    structure: String,
    d: Float64,
) -> List[DesignResult]:
    """
    Run 2D parameter sweep over theta and h_flex.

    Args:
        mat: Material properties.
        structure: "rhombic", "parallel", or "aligned".
        d: Depth dimension in meters.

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
    }:
        var i = idx // H_FLEX_STEPS
        var j = idx % H_FLEX_STEPS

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
        results[idx] = result

    parallelize(eval_point, n_total, num_physical_cores())
    return results^


# ============================================================================
# Plotting Functions
# ============================================================================


def save_square_contour(
    plt: PythonObject,
    x_vals: PythonObject,
    h_vals: PythonObject,
    grid: PythonObject,
    x_label: String,
    structure: String,
    material_name: String,
    d_str: String,
    title_metric: String,
    file_tag: String,
    filename_suffix: String,
) raises:
    """
    One square contour figure for a single design metric (PNG+SVG).
    """
    var builtins = Python.import_module("builtins")

    var fig_info = plt.subplots(1, 1)
    var fig = fig_info[0]
    var ax = fig_info[1]
    # Extra width for a colorbar placed beside the square
    fig.set_size_inches(9, 8)

    ax.set_title(
        structure.upper()
        + r" amplifier -- "
        + material_name
        + r" ($d="
        + d_str
        + r"\,\mathrm{mm}$) -- "
        + title_metric,
        fontsize=18,
    )

    var c = ax.contourf(
        x_vals, h_vals, grid.T, 20, cmap=PythonObject(PLOT_CMAP)
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$h_{\mathrm{1}}$ (mm)")
    ax.set_box_aspect(1)

    plt.tight_layout()
    fig.subplots_adjust(right=0.86)
    _ = fig.canvas.draw()

    var bbox = ax.get_window_extent().transformed(fig.transFigure.inverted())
    var rect = builtins.list()
    rect.append(bbox.x1 + 0.025)
    rect.append(bbox.y0)
    rect.append(0.03)
    rect.append(bbox.height)
    var cax = fig.add_axes(rect)
    fig.colorbar(c, cax=cax)

    var filename = results_path(
        structure
        + "_"
        + material_name.replace(" ", "_")
        + "_d_"
        + d_str
        + "mm_"
        + file_tag
        + filename_suffix
    )
    save_figure(plt, filename)
    _ = plt.close(fig)


def save_metric_contours(
    plt: PythonObject,
    grid: PythonObject,
    h_vals: PythonObject,
    theta_vals: PythonObject,
    H_offset_vals: PythonObject,
    structure: String,
    material_name: String,
    d_str: String,
    title_metric: String,
    file_tag: String,
) raises:
    """Save theta (and H, for parallel) square contours for one metric."""
    save_square_contour(
        plt,
        theta_vals,
        h_vals,
        grid,
        r"$\theta$ (deg)",
        structure,
        material_name,
        d_str,
        title_metric,
        file_tag,
        String("_theta"),
    )
    if structure == "parallel":
        save_square_contour(
            plt,
            H_offset_vals,
            h_vals,
            grid,
            r"$H$ (mm)",
            structure,
            material_name,
            d_str,
            title_metric,
            file_tag,
            String("_H"),
        )


def plot_design_contours(
    results: List[DesignResult],
    structure: String,
    material_name: String,
    d_mm: Float64,
) raises:
    """
    Save one square colormap per design metric (no multi-panel figures).

    Metrics: R, input stiffness, output stiffness, R_eff, f1–f3, F_out.
    Parallel layouts also get an H-axis variant of each figure.
    """
    configure_matplotlib_design()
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
    var ratio_eff_rows = builtins.list()
    var f1_rows = builtins.list()
    var f2_rows = builtins.list()
    var f3_rows = builtins.list()
    var force_rows = builtins.list()

    for i in range(THETA_STEPS):
        var ratio_row = builtins.list()
        var stiff_row = builtins.list()
        var out_stiff_row = builtins.list()
        var ratio_eff_row = builtins.list()
        var f1_row = builtins.list()
        var f2_row = builtins.list()
        var f3_row = builtins.list()
        var force_row = builtins.list()

        for j in range(H_FLEX_STEPS):
            var idx = i * H_FLEX_STEPS + j
            ratio_row.append(results[idx].ratio)
            stiff_row.append(results[idx].stiffness)
            out_stiff_row.append(results[idx].output_stiffness)
            ratio_eff_row.append(results[idx].ratio_eff)
            f1_row.append(results[idx].f1)
            f2_row.append(results[idx].f2)
            f3_row.append(results[idx].f3)
            force_row.append(results[idx].output_force)

        ratio_rows.append(ratio_row)
        stiff_rows.append(stiff_row)
        out_stiff_rows.append(out_stiff_row)
        ratio_eff_rows.append(ratio_eff_row)
        f1_rows.append(f1_row)
        f2_rows.append(f2_row)
        f3_rows.append(f3_row)
        force_rows.append(force_row)

    var ratio_grid = np.abs(np.array(ratio_rows))
    var stiff_grid = np.array(stiff_rows)
    var out_stiff_grid = np.array(out_stiff_rows)
    var ratio_eff_grid = np.abs(np.array(ratio_eff_rows))
    var f1_grid = np.array(f1_rows)
    var f2_grid = np.array(f2_rows)
    var f3_grid = np.array(f3_rows)
    var force_grid = np.array(force_rows)

    var d_str = String(d_mm)

    save_metric_contours(
        plt,
        ratio_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$R$",
        String("ratio"),
    )
    save_metric_contours(
        plt,
        stiff_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$K_{\mathrm{in}}$ (N/$\mu$m)",
        String("stiffness"),
    )
    save_metric_contours(
        plt,
        out_stiff_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$K_{\mathrm{out}}$ (N/$\mu$m)",
        String("output_stiffness"),
    )
    save_metric_contours(
        plt,
        ratio_eff_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$R_{\mathrm{eff}}$",
        String("ratio_eff"),
    )
    save_metric_contours(
        plt,
        f1_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$f_1$ (Hz)",
        String("f1"),
    )
    save_metric_contours(
        plt,
        f2_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$f_2$ (Hz)",
        String("f2"),
    )
    save_metric_contours(
        plt,
        f3_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$f_3$ (Hz)",
        String("f3"),
    )
    save_metric_contours(
        plt,
        force_grid,
        h_vals,
        theta_vals,
        H_offset_vals,
        structure,
        material_name,
        d_str,
        r"$F_{\mathrm{out}}$ (N)",
        String("output_force"),
    )


# ============================================================================
# Main Entry Point
# ============================================================================


def main() raises:
    """Run full design exploration; plots go under results_design/."""
    ensure_results_dir()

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

    # Outer loop over D_BASE values
    var d = D_BASE_MIN
    while d <= D_BASE_MAX + 1e-6:
        var d_mm = d * 1000.0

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

                var results = run_2d_sweep(mat, structure, d)

                try:
                    plot_design_contours(results, structure, mat_name, d_mm)
                except e:
                    print("Plotting error:", e)

        d += D_BASE_STEP
