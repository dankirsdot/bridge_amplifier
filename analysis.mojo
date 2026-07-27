"""
Unified analysis API for flexure amplifiers.

Exposes `compute_results()` for static metrics (amplification ratio, input
and output stiffness) and optional natural frequencies for any geometry
built by `geometry.mojo`.

Usage:
    from analysis import compute_results, make_output_mass_from_block
    from geometry import rhombic_default
    from materials import aluminum_6061

    var geom = rhombic_default(
        L=15e-3, h=1e-3, d=10e-3, theta_deg=10.0, L_flex=3e-3
    )
    var mass = make_output_mass_from_block(
        4e-3, 6e-3, 10e-3, aluminum_6061().rho
    )
    var results = compute_results(aluminum_6061(), geom, mass)
    results.dump()
"""

from model import (
    MaterialProperties,
    GeometricParameters,
    calculate_static_metrics,
    calculate_natural_frequencies,
)


# ============================================================================
# Output Mass Configuration
# ============================================================================


@fieldwise_init
struct OutputMass(Copyable, ImplicitlyCopyable, Movable):
    """
    Lumped mass and rotational inertia at the output port.

    The output port typically has a rigid block (the "output shuttle")
    whose mass and inertia affect the natural frequencies but not the
    static amplification ratio.

    Attributes:
        m: Translational mass (kg).
        J: Rotational inertia about z-axis (kg*m^2).
    """

    var m: Float64
    var J: Float64


def make_output_mass_from_block(
    width: Float64, height: Float64, depth: Float64, rho: Float64
) -> OutputMass:
    """
    Compute mass and inertia from a rectangular block.

    Assumes a uniform density rectangular block with dimensions
    width x height x depth. The rotational inertia is computed
    about the centroid using the standard formula for a cuboid.

    Args:
        width: Block width in x-direction (m).
        height: Block height in y-direction (m).
        depth: Block depth in z-direction (m).
        rho: Material density (kg/m^3).

    Returns:
        OutputMass with computed m and J values.
    """
    var volume = width * height * depth
    var m = volume * rho
    # Cuboid rotational inertia about the centroid: J = m/12 * (w^2 + h^2)
    var J = (m / 12.0) * (width**2 + height**2)
    return OutputMass(m=m, J=J)


# ============================================================================
# Analysis Results
# ============================================================================


struct AmplifierResults(Copyable, Movable):
    """
    Results from a single-point amplifier analysis.

    Metrics:
    - Amplification ratio (dimensionless; single-sided convention when requested)
    - Input and output stiffness (N/m)
    - First three natural frequencies (Hz), if computed

    Attributes:
        amplification_ratio: Output displacement over input stroke.
        input_stiffness: Force per unit input displacement (N/m).
        output_stiffness: Force per unit output displacement with free inputs (N/m).
        natural_frequencies: Natural frequencies in Hz (may be empty).
    """

    var amplification_ratio: Float64
    var input_stiffness: Float64
    var output_stiffness: Float64
    var natural_frequencies: List[Float64]

    def __init__(out self):
        """Create empty results (for initialization)."""
        self.amplification_ratio = 0.0
        self.input_stiffness = 0.0
        self.output_stiffness = 0.0
        self.natural_frequencies = List[Float64]()

    def __init__(
        out self,
        ratio: Float64,
        stiffness: Float64,
        k_out: Float64,
        var freqs: List[Float64],
    ):
        """
        Create results with specified values.

        Args:
            ratio: Amplification ratio.
            stiffness: Input stiffness (N/m).
            k_out: Output stiffness (N/m).
            freqs: Natural frequencies (Hz).
        """
        self.amplification_ratio = ratio
        self.input_stiffness = stiffness
        self.output_stiffness = k_out
        self.natural_frequencies = freqs^

    def __init__(out self, *, copy: Self):
        self.amplification_ratio = copy.amplification_ratio
        self.input_stiffness = copy.input_stiffness
        self.output_stiffness = copy.output_stiffness
        self.natural_frequencies = List[Float64](
            capacity=len(copy.natural_frequencies)
        )
        for i in range(len(copy.natural_frequencies)):
            self.natural_frequencies.append(copy.natural_frequencies[i])

    def __init__(out self, *, deinit move: Self):
        self.amplification_ratio = move.amplification_ratio
        self.input_stiffness = move.input_stiffness
        self.output_stiffness = move.output_stiffness
        self.natural_frequencies = move.natural_frequencies^

    def dump(self):
        """Print results to stdout in human-readable format."""
        print("=" * 50)
        print("Amplifier Analysis Results")
        print("=" * 50)
        print("Amplification Ratio:", self.amplification_ratio)
        print("Input Stiffness:", self.input_stiffness, "N/m")
        print("                ", self.input_stiffness / 1.0e6, "N/um")
        print("Output Stiffness:", self.output_stiffness, "N/m")
        print("                 ", self.output_stiffness / 1.0e6, "N/um")
        print("Natural Frequencies:")
        for i in range(len(self.natural_frequencies)):
            print("  Mode", i + 1, ":", self.natural_frequencies[i], "Hz")
        print("=" * 50)

    def f1(self) -> Float64:
        """First natural frequency (Hz), or 0.0 if not computed."""
        if len(self.natural_frequencies) >= 1:
            return self.natural_frequencies[0]
        return 0.0

    def f2(self) -> Float64:
        """Second natural frequency (Hz), or 0.0 if not computed."""
        if len(self.natural_frequencies) >= 2:
            return self.natural_frequencies[1]
        return 0.0

    def f3(self) -> Float64:
        """Third natural frequency (Hz), or 0.0 if not computed."""
        if len(self.natural_frequencies) >= 3:
            return self.natural_frequencies[2]
        return 0.0


# ============================================================================
# Main Analysis Function
# ============================================================================


def compute_results(
    mat: MaterialProperties,
    geom: GeometricParameters,
    output_mass: OutputMass,
    input_mass: Float64 = 0.0,
    single_sided: Bool = True,
    compute_freqs: Bool = True,
    freq_coarse_step: Float64 = 10.0,
    freq_fine_step: Float64 = 10.0,
) -> AmplifierResults:
    """
    Compute static and optional dynamic analysis for an amplifier.

    Static metrics share one assembly at omega = 0. Natural frequencies use a
    coarse/fine determinant zero search. Defaults of 10 Hz / 10 Hz match the
    original dense frequency scan for numerical consistency.

    Args:
        mat: Material properties (Young's modulus E, density rho).
        geom: Geometry from `geometry.mojo` factory functions.
        output_mass: Lumped mass and inertia at the output port.
        input_mass: Lumped mass at each input port (kg). Default: 0.
        single_sided: If True, scale ratio and input stiffness by 2 (paper convention).
        compute_freqs: If False, skip the natural-frequency search (static only).
        freq_coarse_step: Coarse scan step in Hz (default 10).
        freq_fine_step: Refinement step near sign changes in Hz (default 10).

    Returns:
        AmplifierResults with ratio, stiffnesses, and optional frequencies.
    """
    var static = calculate_static_metrics(mat, geom, single_sided)

    var freqs = List[Float64]()
    if compute_freqs:
        freqs = calculate_natural_frequencies(
            mat,
            geom,
            output_mass.m,
            output_mass.J,
            input_mass,
            coarse_step=freq_coarse_step,
            fine_step=freq_fine_step,
        )

    return AmplifierResults(
        static.amplification_ratio,
        static.input_stiffness,
        static.output_stiffness,
        freqs^,
    )
