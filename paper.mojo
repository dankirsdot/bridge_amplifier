"""
Paper validation entry point for the flexure amplifier library.

Runs Section 3 single-point checks and parameter sweeps from:

  Mingxiang Ling, "A general two-port dynamic stiffness model and
  static/dynamic comparison for three bridge-type flexure displacement
  amplifiers," Mechanical Systems and Signal Processing 119 (2019) 486-500.

Usage:
    mojo run paper.mojo

Outputs under results_paper/ (created if missing):
    - Console: single-point analysis results
    - fig4_rhombic.png/.svg: rhombic amplifier sweep (Figure 4)
    - fig5_parallel.png/.svg: parallel amplifier sweep (Figure 5)
    - fig6_aligned.png/.svg: aligned amplifier sweep (Figure 6)
"""

from std.math import pi, tan
from std.python import Python

from materials import aluminum_6061
from geometry import rhombic_default, parallel_default
from analysis import compute_results, make_output_mass_from_block, OutputMass
from sweeps import (
    make_rhombic_config,
    make_parallel_config,
    make_aligned_config,
    sweep_rhombic_theta,
    sweep_parallel_H,
    sweep_aligned_theta,
    get_theta_values,
    get_H_values_meters,
)
from plotting import (
    plot_sweep_1d,
    plot_rhombic_with_comparisons,
    plot_parallel_with_comparisons,
)
from references import (
    generate_rhombic_comparisons,
    generate_parallel_comparisons,
)


# Output directory for paper validation plots (cwd-relative).
comptime RESULTS_DIR: StaticString = "results_paper"


def ensure_results_dir() raises:
    """Create results_paper/ if missing."""
    var os = Python.import_module("os")
    os.makedirs(RESULTS_DIR, exist_ok=True)


def results_path(name: String) -> String:
    """Join a filename into RESULTS_DIR."""
    return String(RESULTS_DIR) + "/" + name


def _get_output_mass() -> OutputMass:
    """Paper output mass: 4 mm x 6 mm x 10 mm aluminum block."""
    var mat = aluminum_6061()
    return make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)


# ============================================================================
# Rhombic Amplifier (Section 3.1)
# ============================================================================


def example_rhombic_single_point():
    """
    Single-point rhombic amplifier at theta = 10 deg.

    Rough kinematic check: ratio ~= 2 * cot(10 deg) ~= 11.3 (single-sided).
    The full model is typically somewhat lower.
    """
    var theta_deg = 10.0
    var geom = rhombic_default(
        L=15.0e-3,
        h=1.0e-3,
        d=10.0e-3,
        theta_deg=theta_deg,
        L_flex=3.0e-3,
    )

    var output_mass = _get_output_mass()
    var mat = aluminum_6061()
    var results = compute_results(
        mat, geom, output_mass, input_mass=0.0, single_sided=True
    )

    print("Rhombic single-point (Section 3.1), theta =", theta_deg, "deg")
    print(
        "Expected ratio (approx 2*cot theta):",
        2.0 / tan(theta_deg * pi / 180.0),
    )
    results.dump()


def example_rhombic_sweep() raises:
    """Theta sweep for rhombic amplifier (Figure 4)."""
    var config = make_rhombic_config(
        L=15.0e-3,
        h=1.0e-3,
        d=10.0e-3,
        L_flex=3.0e-3,
    )

    var output_mass = _get_output_mass()
    var mat = aluminum_6061()

    var results = sweep_rhombic_theta(
        mat=mat,
        config=config,
        output_mass=output_mass,
        theta_start=0.01,
        theta_end=30.0,
        num_steps=500,
        single_sided=True,
        input_mass=0.0,
        verbose=False,
    )

    var theta_values = get_theta_values(results)
    var comparisons = generate_rhombic_comparisons(
        mat,
        L=15.0e-3,
        h=1.0e-3,
        d=10.0e-3,
        theta_values=theta_values,
        single_sided=True,
    )

    try:
        plot_rhombic_with_comparisons(
            results,
            comparisons,
            filename=results_path("fig4_rhombic"),
        )
    except e:
        print("Plotting error:", e)


# ============================================================================
# Parallel Amplifier (Section 3.2)
# ============================================================================


def example_parallel_single_point():
    """Single-point parallel amplifier at equivalent theta = 10 deg."""
    var L_flex = 3.0e-3
    var L_link = 9.0e-3
    var h_flex = 0.5e-3
    var h_link = 4.0e-3
    var d = 10.0e-3

    var theta_target = 10.0
    var theta_rad = theta_target * pi / 180.0
    var H = L_link * tan(theta_rad)

    var geom = parallel_default(
        L_flex=L_flex,
        L_link=L_link,
        h_flex=h_flex,
        h_link=h_link,
        d=d,
        H=H,
    )

    var output_mass = _get_output_mass()
    var mat = aluminum_6061()
    var results = compute_results(mat, geom, output_mass, single_sided=True)

    print(
        "Parallel single-point (Section 3.2), equivalent theta =",
        theta_target,
        "deg, H =",
        H * 1e3,
        "mm",
    )
    results.dump()


def example_parallel_sweep() raises:
    """H sweep for parallel amplifier (Figure 5)."""
    var L_flex = 3.0e-3
    var L_link = 9.0e-3
    var h_flex = 0.5e-3
    var h_link = 4.0e-3
    var d = 10.0e-3

    var config = make_parallel_config(
        L_flex=L_flex,
        L_link=L_link,
        h_flex=h_flex,
        h_link=h_link,
        d=d,
    )

    var output_mass = _get_output_mass()
    var mat = aluminum_6061()

    var results = sweep_parallel_H(
        mat=mat,
        config=config,
        output_mass=output_mass,
        H_start=0.01e-3,
        H_end=5.0e-3,
        num_steps=500,
        single_sided=True,
        input_mass=0.0,
        verbose=False,
    )

    var H_values = get_H_values_meters(results)
    var L0_total = L_flex + L_link

    var comparisons = generate_parallel_comparisons(
        mat,
        L0=L0_total,
        h_flex=h_flex,
        h_link=h_link,
        d=d,
        L_link=L_link,
        H_values=H_values,
        single_sided=True,
    )

    try:
        plot_parallel_with_comparisons(
            results,
            comparisons,
            filename=results_path("fig5_parallel"),
        )
    except e:
        print("Plotting error:", e)


# ============================================================================
# Aligned Amplifier (Section 3.3)
# ============================================================================


def example_aligned_sweep() raises:
    """Theta sweep for aligned amplifier (Figure 6)."""
    var config = make_aligned_config(
        L_flex=3.0e-3,
        L_link=9.0e-3,
        h_flex=0.5e-3,
        h_link=4.0e-3,
        d=10.0e-3,
    )

    var output_mass = _get_output_mass()
    var mat = aluminum_6061()

    var results = sweep_aligned_theta(
        mat=mat,
        config=config,
        output_mass=output_mass,
        theta_start=0.01,
        theta_end=30.0,
        num_steps=100,
        single_sided=True,
        input_mass=0.0,
        verbose=False,
    )

    try:
        plot_sweep_1d(
            results,
            results_path("fig6_aligned"),
            "Aligned Amplifier",
        )
    except e:
        print("Plotting error:", e)


# ============================================================================
# Entry point
# ============================================================================


def main() raises:
    """Run paper Section 3 validation and write figures to results_paper/."""
    ensure_results_dir()

    example_rhombic_single_point()
    example_parallel_single_point()

    example_rhombic_sweep()
    example_parallel_sweep()
    example_aligned_sweep()
