"""
One-dimensional parameter sweeps for flexure amplifiers.

Configuration structs hold fixed geometry; sweep functions vary theta or H
and call `compute_results` at each point. Independent points can run across
CPU cores via `parallelize`.

Usage:
    from sweeps import make_rhombic_config, sweep_rhombic_theta

    var config = make_rhombic_config(L=15e-3, h=1e-3, d=10e-3, L_flex=3e-3)
    var results = sweep_rhombic_theta(
        aluminum_6061(), config, mass, 0.01, 30.0, 500
    )
"""

from std.algorithm import parallelize
from std.sys.info import num_physical_cores

from model import MaterialProperties
from geometry import (
    rhombic,
    parallel,
    aligned,
    InputPortParams,
    default_input_port,
)
from analysis import OutputMass, compute_results


# ============================================================================
# Sweep Results Container
# ============================================================================


struct Sweep1DResults(Copyable, Movable):
    """
    Results from a 1D parameter sweep.

    Contains all computed metrics at each parameter value, ready for plotting.

    Attributes:
        param_values: The swept parameter values.
        param_name: Name for axis labels (e.g., "theta", "H").
        param_unit: Unit for axis labels (e.g., "deg", "mm").
        ratios: Amplification ratio at each parameter value.
        stiffnesses: Input stiffness in N/um (scaled from N/m at storage time).
        f1, f2, f3: Natural frequencies (Hz) at each parameter value.
    """

    var param_values: List[Float64]
    var param_name: String
    var param_unit: String
    var ratios: List[Float64]
    var stiffnesses: List[Float64]
    var f1: List[Float64]
    var f2: List[Float64]
    var f3: List[Float64]

    def __init__(
        out self, capacity: Int, param_name: String, param_unit: String
    ):
        """
        Create sweep results with pre-allocated capacity.

        Args:
            capacity: Expected number of sweep points.
            param_name: Name of the swept parameter.
            param_unit: Unit of the swept parameter.
        """
        self.param_values = List[Float64](capacity=capacity)
        self.param_name = param_name
        self.param_unit = param_unit
        self.ratios = List[Float64](capacity=capacity)
        self.stiffnesses = List[Float64](capacity=capacity)
        self.f1 = List[Float64](capacity=capacity)
        self.f2 = List[Float64](capacity=capacity)
        self.f3 = List[Float64](capacity=capacity)

    def __init__(out self, *, copy: Self):
        self.param_values = List[Float64](capacity=len(copy.param_values))
        self.param_name = copy.param_name
        self.param_unit = copy.param_unit
        self.ratios = List[Float64](capacity=len(copy.ratios))
        self.stiffnesses = List[Float64](capacity=len(copy.stiffnesses))
        self.f1 = List[Float64](capacity=len(copy.f1))
        self.f2 = List[Float64](capacity=len(copy.f2))
        self.f3 = List[Float64](capacity=len(copy.f3))

        for i in range(len(copy.param_values)):
            self.param_values.append(copy.param_values[i])
        for i in range(len(copy.ratios)):
            self.ratios.append(copy.ratios[i])
        for i in range(len(copy.stiffnesses)):
            self.stiffnesses.append(copy.stiffnesses[i])
        for i in range(len(copy.f1)):
            self.f1.append(copy.f1[i])
        for i in range(len(copy.f2)):
            self.f2.append(copy.f2[i])
        for i in range(len(copy.f3)):
            self.f3.append(copy.f3[i])

    def __init__(out self, *, deinit move: Self):
        self.param_values = move.param_values^
        self.param_name = move.param_name^
        self.param_unit = move.param_unit^
        self.ratios = move.ratios^
        self.stiffnesses = move.stiffnesses^
        self.f1 = move.f1^
        self.f2 = move.f2^
        self.f3 = move.f3^


# ============================================================================
# Rhombic Amplifier Sweep
# ============================================================================


@fieldwise_init
struct RhombicSweepConfig(Copyable, Movable):
    """
    Configuration for rhombic amplifier geometry.

    Captures all parameters except the one being swept (theta).

    Attributes:
        L: Total limb length (m).
        h: Flexure thickness (m).
        d: Out-of-plane depth (m).
        L_flex: Flexure hinge length (m).
        input_port: Input port dimensions.
    """

    var L: Float64
    var h: Float64
    var d: Float64
    var L_flex: Float64
    var input_port: InputPortParams


def make_rhombic_config(
    L: Float64,
    h: Float64,
    d: Float64,
    L_flex: Float64,
) -> RhombicSweepConfig:
    """Create rhombic sweep config with default input port."""
    return RhombicSweepConfig(
        L=L, h=h, d=d, L_flex=L_flex, input_port=default_input_port()
    )


def sweep_rhombic_theta(
    mat: MaterialProperties,
    config: RhombicSweepConfig,
    output_mass: OutputMass,
    theta_start: Float64,
    theta_end: Float64,
    num_steps: Int,
    single_sided: Bool = True,
    input_mass: Float64 = 0.0,
    verbose: Bool = True,
    compute_freqs: Bool = True,
    freq_coarse_step: Float64 = 50.0,
    freq_fine_step: Float64 = 10.0,
    use_parallel: Bool = True,
) -> Sweep1DResults:
    """
    Sweep inclination angle theta for a rhombic amplifier.

    With paper defaults this reproduces Figure 4. Independent points may run
    in parallel across CPU cores (`use_parallel`).
    """
    var results = Sweep1DResults(num_steps, "theta", "deg")
    var step_size = (theta_end - theta_start) / Float64(num_steps - 1)

    # Preallocate slots for thread-safe writes by index.
    for _ in range(num_steps):
        results.param_values.append(0.0)
        results.ratios.append(0.0)
        results.stiffnesses.append(0.0)
        results.f1.append(0.0)
        results.f2.append(0.0)
        results.f3.append(0.0)

    def eval_point(
        i: Int,
    ) {
        mut results,
        read mat,
        read config,
        read output_mass,
        read theta_start,
        read step_size,
        read single_sided,
        read input_mass,
        read compute_freqs,
        read freq_coarse_step,
        read freq_fine_step,
        read verbose,
        read num_steps,
    }:
        if verbose and i % 20 == 0:
            print("Rhombic sweep: step", i, "/", num_steps)

        var theta_deg = theta_start + Float64(i) * step_size
        var geom = rhombic(
            L=config.L,
            h=config.h,
            d=config.d,
            theta_deg=theta_deg,
            L_flex=config.L_flex,
            input_port=config.input_port,
        )
        var ar = compute_results(
            mat,
            geom,
            output_mass,
            input_mass=input_mass,
            single_sided=single_sided,
            compute_freqs=compute_freqs,
            freq_coarse_step=freq_coarse_step,
            freq_fine_step=freq_fine_step,
        )
        results.param_values[i] = theta_deg
        results.ratios[i] = ar.amplification_ratio
        results.stiffnesses[i] = ar.input_stiffness / 1.0e6
        results.f1[i] = ar.f1()
        results.f2[i] = ar.f2()
        results.f3[i] = ar.f3()

    if use_parallel and num_steps > 1:
        parallelize(eval_point, num_steps, num_physical_cores())
    else:
        for i in range(num_steps):
            eval_point(i)

    return results^


# ============================================================================
# Parallel Amplifier Sweep
# ============================================================================


@fieldwise_init
struct ParallelSweepConfig(Copyable, Movable):
    """
    Configuration for parallel amplifier geometry.

    Captures all parameters except the one being swept (H).

    Attributes:
        L_flex: Horizontal flexure length (m).
        L_link: Link horizontal projection (m).
        h_flex: Flexure thickness (m).
        h_link: Link thickness (m).
        d: Out-of-plane depth (m).
        input_port: Input port dimensions.
    """

    var L_flex: Float64
    var L_link: Float64
    var h_flex: Float64
    var h_link: Float64
    var d: Float64
    var input_port: InputPortParams


def make_parallel_config(
    L_flex: Float64,
    L_link: Float64,
    h_flex: Float64,
    h_link: Float64,
    d: Float64,
) -> ParallelSweepConfig:
    """Create parallel sweep config with default input port."""
    return ParallelSweepConfig(
        L_flex=L_flex,
        L_link=L_link,
        h_flex=h_flex,
        h_link=h_link,
        d=d,
        input_port=default_input_port(),
    )


def sweep_parallel_H(
    mat: MaterialProperties,
    config: ParallelSweepConfig,
    output_mass: OutputMass,
    H_start: Float64,
    H_end: Float64,
    num_steps: Int,
    single_sided: Bool = True,
    input_mass: Float64 = 0.0,
    verbose: Bool = True,
    compute_freqs: Bool = True,
    freq_coarse_step: Float64 = 50.0,
    freq_fine_step: Float64 = 10.0,
    use_parallel: Bool = True,
) -> Sweep1DResults:
    """
    Sweep vertical offset H for a parallel amplifier.

    With paper defaults this reproduces Figure 5. Stored `param_values` are
    in millimetres for plotting; use `get_H_values_meters` for SI units.
    """
    var results = Sweep1DResults(num_steps, "H", "mm")
    var step_size = (H_end - H_start) / Float64(num_steps - 1)

    for _ in range(num_steps):
        results.param_values.append(0.0)
        results.ratios.append(0.0)
        results.stiffnesses.append(0.0)
        results.f1.append(0.0)
        results.f2.append(0.0)
        results.f3.append(0.0)

    def eval_point(
        i: Int,
    ) {
        mut results,
        read mat,
        read config,
        read output_mass,
        read H_start,
        read step_size,
        read single_sided,
        read input_mass,
        read compute_freqs,
        read freq_coarse_step,
        read freq_fine_step,
        read verbose,
        read num_steps,
    }:
        if verbose and i % 20 == 0:
            print("Parallel sweep: step", i, "/", num_steps)

        var H = H_start + Float64(i) * step_size
        var geom = parallel(
            L_flex=config.L_flex,
            L_link=config.L_link,
            h_flex=config.h_flex,
            h_link=config.h_link,
            d=config.d,
            H=H,
            input_port=config.input_port,
        )
        var ar = compute_results(
            mat,
            geom,
            output_mass,
            input_mass=input_mass,
            single_sided=single_sided,
            compute_freqs=compute_freqs,
            freq_coarse_step=freq_coarse_step,
            freq_fine_step=freq_fine_step,
        )
        results.param_values[i] = H * 1000.0
        results.ratios[i] = ar.amplification_ratio
        results.stiffnesses[i] = ar.input_stiffness / 1.0e6
        results.f1[i] = ar.f1()
        results.f2[i] = ar.f2()
        results.f3[i] = ar.f3()

    if use_parallel and num_steps > 1:
        parallelize(eval_point, num_steps, num_physical_cores())
    else:
        for i in range(num_steps):
            eval_point(i)

    return results^


# ============================================================================
# Aligned Amplifier Sweep
# ============================================================================


@fieldwise_init
struct AlignedSweepConfig(Copyable, Movable):
    """
    Configuration for aligned amplifier geometry.

    Captures all parameters except the one being swept (theta).

    Attributes:
        L_flex: Flexure length (m).
        L_link: Central link length (m).
        h_flex: Flexure thickness (m).
        h_link: Link thickness (m).
        d: Out-of-plane depth (m).
        input_port: Input port dimensions.
    """

    var L_flex: Float64
    var L_link: Float64
    var h_flex: Float64
    var h_link: Float64
    var d: Float64
    var input_port: InputPortParams


def make_aligned_config(
    L_flex: Float64,
    L_link: Float64,
    h_flex: Float64,
    h_link: Float64,
    d: Float64,
) -> AlignedSweepConfig:
    """Create aligned sweep config with default input port."""
    return AlignedSweepConfig(
        L_flex=L_flex,
        L_link=L_link,
        h_flex=h_flex,
        h_link=h_link,
        d=d,
        input_port=default_input_port(),
    )


def sweep_aligned_theta(
    mat: MaterialProperties,
    config: AlignedSweepConfig,
    output_mass: OutputMass,
    theta_start: Float64,
    theta_end: Float64,
    num_steps: Int,
    single_sided: Bool = True,
    input_mass: Float64 = 0.0,
    verbose: Bool = True,
    compute_freqs: Bool = True,
    freq_coarse_step: Float64 = 50.0,
    freq_fine_step: Float64 = 10.0,
    use_parallel: Bool = True,
) -> Sweep1DResults:
    """
    Sweep inclination angle theta for an aligned amplifier.

    With paper defaults this reproduces Figure 6.
    """
    var results = Sweep1DResults(num_steps, "theta", "deg")
    var step_size = (theta_end - theta_start) / Float64(num_steps - 1)

    for _ in range(num_steps):
        results.param_values.append(0.0)
        results.ratios.append(0.0)
        results.stiffnesses.append(0.0)
        results.f1.append(0.0)
        results.f2.append(0.0)
        results.f3.append(0.0)

    def eval_point(
        i: Int,
    ) {
        mut results,
        read mat,
        read config,
        read output_mass,
        read theta_start,
        read step_size,
        read single_sided,
        read input_mass,
        read compute_freqs,
        read freq_coarse_step,
        read freq_fine_step,
        read verbose,
        read num_steps,
    }:
        if verbose and i % 20 == 0:
            print("Aligned sweep: step", i, "/", num_steps)

        var theta_deg = theta_start + Float64(i) * step_size
        var geom = aligned(
            L_flex=config.L_flex,
            L_link=config.L_link,
            h_flex=config.h_flex,
            h_link=config.h_link,
            d=config.d,
            theta_deg=theta_deg,
            input_port=config.input_port,
        )
        var ar = compute_results(
            mat,
            geom,
            output_mass,
            input_mass=input_mass,
            single_sided=single_sided,
            compute_freqs=compute_freqs,
            freq_coarse_step=freq_coarse_step,
            freq_fine_step=freq_fine_step,
        )
        results.param_values[i] = theta_deg
        results.ratios[i] = ar.amplification_ratio
        results.stiffnesses[i] = ar.input_stiffness / 1.0e6
        results.f1[i] = ar.f1()
        results.f2[i] = ar.f2()
        results.f3[i] = ar.f3()

    if use_parallel and num_steps > 1:
        parallelize(eval_point, num_steps, num_physical_cores())
    else:
        for i in range(num_steps):
            eval_point(i)

    return results^


# ============================================================================
# Utility: Extract values from sweep results (for comparison curves)
# ============================================================================


def get_theta_values(results: Sweep1DResults) -> List[Float64]:
    """
    Copy swept parameter values (e.g. theta in degrees) for reference models.

    Args:
        results: Sweep results from a theta sweep.

    Returns:
        New list of param_values.
    """
    var values = List[Float64](capacity=len(results.param_values))
    for i in range(len(results.param_values)):
        values.append(results.param_values[i])
    return values^


def get_H_values_meters(results: Sweep1DResults) -> List[Float64]:
    """
    Convert stored H values from millimetres back to metres.

    Args:
        results: Sweep results from an H sweep (`param_values` in mm).

    Returns:
        List of H values in metres.
    """
    var values = List[Float64](capacity=len(results.param_values))
    for i in range(len(results.param_values)):
        values.append(results.param_values[i] / 1000.0)  # mm -> m
    return values^
