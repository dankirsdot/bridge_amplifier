"""Correctness tests against older non-parallel code baselines."""

from std.testing import assert_equal, assert_true, TestSuite
from std.math import abs, tan, pi

from model import (
    Matrix,
    calculate_static_metrics,
    calculate_natural_frequencies,
)
from materials import aluminum_6061
from geometry import rhombic_default, parallel_default
from analysis import (
    compute_results,
    make_output_mass_from_block,
    AmplifierResults,
)
from sweeps import make_rhombic_config, sweep_rhombic_theta


# Golden values for paper-style rhombic / parallel Section 3 cases.
comptime GOLD_R_RATIO: Float64 = 9.44664051182569
comptime GOLD_R_KIN: Float64 = 11324312.562799096
comptime GOLD_R_KOUT: Float64 = 214193.27958347052
comptime GOLD_R_F1: Float64 = 623.9210930233994
comptime GOLD_R_F2: Float64 = 1514.8316123700224
comptime GOLD_R_F3: Float64 = 3283.804877542215

comptime GOLD_P_RATIO: Float64 = 14.357899414419181
comptime GOLD_P_KIN: Float64 = 3694255.518354297
comptime GOLD_P_KOUT: Float64 = 33456.07032223177
comptime GOLD_P_F1: Float64 = 282.75609563193814
comptime GOLD_P_F2: Float64 = 502.92434959835987
comptime GOLD_P_F3: Float64 = 1235.8090800810685


def almost_eq(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def test_matrix_copy_and_move() raises:
    var a = Matrix[2]()
    a[0, 0] = 1.0
    a[0, 1] = 2.0
    a[1, 0] = 3.0
    a[1, 1] = 4.0

    var b = a.copy()
    assert_equal(b[0, 0], 1.0)
    assert_equal(b[1, 1], 4.0)
    b[0, 0] = 99.0
    assert_equal(a[0, 0], 1.0)

    var c = a^
    assert_equal(c[1, 0], 3.0)


def test_pod_implicit_copy() raises:
    var mat = aluminum_6061()
    var mat2 = mat
    assert_equal(mat2.E, 71.0e9)
    assert_equal(mat2.rho, 2770.0)

    var geom = rhombic_default(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, theta_deg=10.0, L_flex=3.0e-3
    )
    var geom2 = geom.copy()
    assert_equal(geom2.d, 10.0e-3)
    assert_equal(geom2.L_2, 3.0e-3)


def test_amplifier_results_lifecycle() raises:
    var freqs = List[Float64]()
    freqs.append(100.0)
    freqs.append(200.0)
    freqs.append(300.0)

    var r = AmplifierResults(1.5, 1.0e6, 2.0e5, freqs^)
    var r2 = r.copy()
    assert_equal(r2.amplification_ratio, 1.5)
    assert_equal(r2.f1(), 100.0)
    assert_equal(r2.f3(), 300.0)
    r2.amplification_ratio = 9.0
    assert_equal(r.amplification_ratio, 1.5)


def test_rhombic_golden_static_and_modes() raises:
    """Rhombic theta = 10 deg must match golden static and modal results (dense scan).
    """
    var mat = aluminum_6061()
    var geom = rhombic_default(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, theta_deg=10.0, L_flex=3.0e-3
    )
    var mass = make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)
    var results = compute_results(
        mat,
        geom,
        mass,
        input_mass=0.0,
        single_sided=True,
        compute_freqs=True,
        freq_coarse_step=10.0,
        freq_fine_step=10.0,
    )

    assert_true(almost_eq(results.amplification_ratio, GOLD_R_RATIO, 1e-9))
    assert_true(almost_eq(results.input_stiffness, GOLD_R_KIN, 1e-2))
    assert_true(almost_eq(results.output_stiffness, GOLD_R_KOUT, 1e-2))
    assert_true(almost_eq(results.f1(), GOLD_R_F1, 0.05))
    assert_true(almost_eq(results.f2(), GOLD_R_F2, 0.05))
    assert_true(almost_eq(results.f3(), GOLD_R_F3, 0.05))


def test_parallel_golden() raises:
    var mat = aluminum_6061()
    var H = 9.0e-3 * tan(10.0 * pi / 180.0)
    var geom = parallel_default(
        L_flex=3.0e-3,
        L_link=9.0e-3,
        h_flex=0.5e-3,
        h_link=4.0e-3,
        d=10.0e-3,
        H=H,
    )
    var mass = make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)
    var results = compute_results(
        mat,
        geom,
        mass,
        single_sided=True,
        freq_coarse_step=10.0,
        freq_fine_step=10.0,
    )
    assert_true(almost_eq(results.amplification_ratio, GOLD_P_RATIO, 1e-9))
    assert_true(almost_eq(results.input_stiffness, GOLD_P_KIN, 1e-2))
    assert_true(almost_eq(results.output_stiffness, GOLD_P_KOUT, 1e-2))
    assert_true(almost_eq(results.f1(), GOLD_P_F1, 0.05))
    assert_true(almost_eq(results.f2(), GOLD_P_F2, 0.05))
    assert_true(almost_eq(results.f3(), GOLD_P_F3, 0.05))


def test_static_only_matches_static() raises:
    var mat = aluminum_6061()
    var geom = rhombic_default(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, theta_deg=10.0, L_flex=3.0e-3
    )
    var mass = make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)
    var full = compute_results(
        mat, geom, mass, single_sided=True, compute_freqs=True
    )
    var static_only = compute_results(
        mat, geom, mass, single_sided=True, compute_freqs=False
    )
    assert_true(
        almost_eq(
            static_only.amplification_ratio, full.amplification_ratio, 1e-12
        )
    )
    assert_true(
        almost_eq(static_only.input_stiffness, full.input_stiffness, 1e-9)
    )
    assert_true(
        almost_eq(static_only.output_stiffness, full.output_stiffness, 1e-9)
    )
    assert_equal(static_only.f1(), 0.0)


def test_adaptive_freqs_match_dense() raises:
    var mat = aluminum_6061()
    var geom = rhombic_default(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, theta_deg=10.0, L_flex=3.0e-3
    )
    var mass = make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)
    var dense = compute_results(
        mat,
        geom,
        mass,
        single_sided=True,
        freq_coarse_step=10.0,
        freq_fine_step=10.0,
    )
    var adapt = compute_results(
        mat,
        geom,
        mass,
        single_sided=True,
        freq_coarse_step=50.0,
        freq_fine_step=10.0,
    )
    assert_true(almost_eq(adapt.f1(), dense.f1(), 0.05))
    assert_true(almost_eq(adapt.f2(), dense.f2(), 0.05))
    assert_true(almost_eq(adapt.f3(), dense.f3(), 0.05))


def test_shared_static_metrics() raises:
    var mat = aluminum_6061()
    var geom = rhombic_default(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, theta_deg=10.0, L_flex=3.0e-3
    )
    var s = calculate_static_metrics(mat, geom, True)
    assert_true(almost_eq(s.amplification_ratio, GOLD_R_RATIO, 1e-9))
    assert_true(almost_eq(s.input_stiffness, GOLD_R_KIN, 1e-2))
    assert_true(almost_eq(s.output_stiffness, GOLD_R_KOUT, 1e-2))


def test_parallel_sweep_matches_serial() raises:
    """Parallel and serial 1D sweeps agree on a small grid."""
    var mat = aluminum_6061()
    var mass = make_output_mass_from_block(4.0e-3, 6.0e-3, 10.0e-3, mat.rho)
    var config = make_rhombic_config(
        L=15.0e-3, h=1.0e-3, d=10.0e-3, L_flex=3.0e-3
    )
    var n = 8
    var serial = sweep_rhombic_theta(
        mat,
        config,
        mass,
        5.0,
        15.0,
        n,
        compute_freqs=True,
        freq_coarse_step=50.0,
        freq_fine_step=10.0,
        use_parallel=False,
        verbose=False,
    )
    var par = sweep_rhombic_theta(
        mat,
        config,
        mass,
        5.0,
        15.0,
        n,
        compute_freqs=True,
        freq_coarse_step=50.0,
        freq_fine_step=10.0,
        use_parallel=True,
        verbose=False,
    )
    for i in range(n):
        assert_true(almost_eq(serial.ratios[i], par.ratios[i], 1e-9))
        assert_true(almost_eq(serial.stiffnesses[i], par.stiffnesses[i], 1e-9))
        assert_true(almost_eq(serial.f1[i], par.f1[i], 0.05))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
