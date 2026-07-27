"""
Two-port dynamic stiffness model for bridge-type flexure amplifiers.

Core numerics from Ling (2019): beam dynamic stiffness, transfer-matrix
limb assembly, full-system static response, and natural-frequency search.
"""

from std.math import pi, sin, cos, sinh, cosh, sqrt, max, min
from std.collections import InlineArray


@fieldwise_init
struct GeometricParameters(Copyable, ImplicitlyCopyable, Movable):
    var L_1: Float64
    var L_2: Float64
    var L_3: Float64
    var L_4: Float64
    var h_1: Float64
    var h_2: Float64
    var h_3: Float64
    var h_4: Float64
    var theta_1: Float64
    var theta_2: Float64
    var theta_3: Float64
    var theta_4: Float64
    var H: Float64
    var d: Float64

    def area(self, h: Float64) -> Float64:
        return h * self.d

    def moment_of_inertia(self, h: Float64) -> Float64:
        return (self.d * h**3) / 12.0


@fieldwise_init
struct MaterialProperties(Copyable, ImplicitlyCopyable, Movable):
    var E: Float64
    var rho: Float64


struct Matrix[size: Int](Copyable, Movable):
    """Fixed-size dense matrix with stack storage (no heap List)."""

    var data: InlineArray[Float64, Self.size * Self.size]

    def __init__(out self):
        self.data = InlineArray[Float64, Self.size * Self.size](fill=0.0)

    def __init__(out self, *, copy: Self):
        self.data = copy.data

    def __init__(out self, *, deinit move: Self):
        self.data = move.data^

    def __getitem__(self, row: Int, col: Int) -> Float64:
        return self.data[row * Self.size + col]

    def __setitem__(mut self, row: Int, col: Int, val: Float64):
        self.data[row * Self.size + col] = val

    def transpose(self) -> Matrix[Self.size]:
        var res = Matrix[Self.size]()
        for i in range(Self.size):
            for j in range(Self.size):
                res[j, i] = self[i, j]
        return res^

    @always_inline
    def __matmul__(self, other: Matrix[Self.size]) -> Matrix[Self.size]:
        var res = Matrix[Self.size]()
        # Unroll-friendly fixed-n multiply (n is comptime).
        for i in range(Self.size):
            for j in range(Self.size):
                var sum: Float64 = 0.0
                for k in range(Self.size):
                    sum += self[i, k] * other[k, j]
                res[i, j] = sum
        return res^

    def __neg__(self) -> Matrix[Self.size]:
        var res = Matrix[Self.size]()
        for i in range(Self.size):
            for j in range(Self.size):
                res[i, j] = -self[i, j]
        return res^

    def __add__(self, other: Matrix[Self.size]) -> Matrix[Self.size]:
        var res = Matrix[Self.size]()
        for i in range(Self.size):
            for j in range(Self.size):
                res[i, j] = self[i, j] + other[i, j]
        return res^

    def __sub__(self, other: Matrix[Self.size]) -> Matrix[Self.size]:
        var res = Matrix[Self.size]()
        for i in range(Self.size):
            for j in range(Self.size):
                res[i, j] = self[i, j] - other[i, j]
        return res^


def cot(x: Float64) -> Float64:
    return cos(x) / sin(x)


def csc(x: Float64) -> Float64:
    return 1.0 / sin(x)


def get_beam_stiffness(
    mat: MaterialProperties,
    geom: GeometricParameters,
    omega: Float64,
    l: Float64,
    h: Float64,
) -> Matrix[6]:
    var A = geom.area(h)
    var I = geom.moment_of_inertia(h)

    var d = InlineArray[Float64, 8](fill=0.0)

    if omega < 1e-6:
        # Static limits
        d[0] = (mat.E * A) / l
        d[4] = -(mat.E * A) / l
        d[1] = (12.0 * mat.E * I) / l**3
        d[2] = -(6.0 * mat.E * I) / l**2
        d[3] = (4.0 * mat.E * I) / l
        d[5] = -(12.0 * mat.E * I) / l**3
        d[6] = (6.0 * mat.E * I) / l**2
        d[7] = (2.0 * mat.E * I) / l
    else:
        var alpha_sq = (omega**2 * l**2 * mat.rho) / mat.E
        var alpha = sqrt(alpha_sq)

        var beta_4 = (omega**2 * l**4 * mat.rho * A) / (mat.E * I)
        var beta = sqrt(sqrt(beta_4))

        var R = 1.0 - cos(beta) * cosh(beta)

        if alpha < 1e-4:
            # Axial static limit for small alpha to avoid division by zero
            d[0] = (mat.E * A) / l
            d[4] = -(mat.E * A) / l
        else:
            d[0] = (mat.E * A * alpha * cot(alpha)) / l
            d[4] = -(mat.E * A * alpha * csc(alpha)) / l

        d[1] = (
            mat.E
            * I
            * beta**3
            * (cos(beta) * sinh(beta) + sin(beta) * cosh(beta))
        ) / (R * l**3)
        d[2] = -(mat.E * I * beta**2 * (sin(beta) * sinh(beta))) / (
            R * l**2
        )
        d[3] = (
            mat.E * I * beta * (sin(beta) * cosh(beta) - cos(beta) * sinh(beta))
        ) / (R * l)
        d[5] = -(mat.E * I * beta**3 * (sin(beta) + sinh(beta))) / (
            R * l**3
        )
        d[6] = (mat.E * I * beta**2 * (cosh(beta) - cos(beta))) / (R * l**2)
        d[7] = (mat.E * I * beta * (sinh(beta) - sin(beta))) / (R * l)

    var K = Matrix[6]()
    K[0, 0] = d[0]
    K[0, 3] = d[4]
    K[1, 1] = d[1]
    K[1, 2] = -d[2]
    K[1, 4] = d[5]
    K[1, 5] = d[6]
    K[2, 1] = -d[2]
    K[2, 2] = d[3]
    K[2, 4] = -d[6]
    K[2, 5] = d[7]
    K[3, 0] = d[4]
    K[3, 3] = d[0]
    K[4, 1] = d[5]
    K[4, 2] = -d[6]
    K[4, 4] = d[1]
    K[4, 5] = d[2]
    K[5, 1] = d[6]
    K[5, 2] = d[7]
    K[5, 4] = d[2]
    K[5, 5] = d[3]

    return K^


def get_rotation_matrix_z(theta: Float64) -> Matrix[3]:
    var R = Matrix[3]()
    var c = cos(theta)
    var s = sin(theta)

    R[0, 0] = c
    R[0, 1] = s
    R[0, 2] = 0.0
    R[1, 0] = -s
    R[1, 1] = c
    R[1, 2] = 0.0
    R[2, 0] = 0.0
    R[2, 1] = 0.0
    R[2, 2] = 1.0

    return R^


def get_rotation_matrix(theta: Float64) -> Matrix[6]:
    var R = Matrix[6]()
    var R_z = get_rotation_matrix_z(theta)

    set_submatrix_3x3(R, R_z, 0, 0)
    set_submatrix_3x3(R, R_z, 3, 3)

    return R^


def transform_matrix(K_hat: Matrix[6], theta: Float64) -> Matrix[6]:
    var R = get_rotation_matrix(theta)
    return R.transpose() @ K_hat @ R^


def inverse_3x3(M: Matrix[3]) -> Matrix[3]:
    var res = Matrix[3]()
    var t1 = M[0, 0] * (M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1])
    var t2 = M[0, 1] * (M[1, 0] * M[2, 2] - M[1, 2] * M[2, 0])
    var t3 = M[0, 2] * (M[1, 0] * M[2, 1] - M[1, 1] * M[2, 0])
    var det = t1 - t2 + t3

    if abs(det) < 1e-50:
        print("Warning: Singular 3x3 matrix")
        return res^

    var invDet = 1.0 / det

    res[0, 0] = (M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]) * invDet
    res[0, 1] = (M[0, 2] * M[2, 1] - M[0, 1] * M[2, 2]) * invDet
    res[0, 2] = (M[0, 1] * M[1, 2] - M[0, 2] * M[1, 1]) * invDet

    res[1, 0] = (M[1, 2] * M[2, 0] - M[1, 0] * M[2, 2]) * invDet
    res[1, 1] = (M[0, 0] * M[2, 2] - M[0, 2] * M[2, 0]) * invDet
    res[1, 2] = (M[1, 0] * M[0, 2] - M[0, 0] * M[1, 2]) * invDet

    res[2, 0] = (M[1, 0] * M[2, 1] - M[1, 1] * M[2, 0]) * invDet
    res[2, 1] = (M[2, 0] * M[0, 1] - M[0, 0] * M[2, 1]) * invDet
    res[2, 2] = (M[0, 0] * M[1, 1] - M[1, 0] * M[0, 1]) * invDet

    return res^


def get_submatrix_3x3(
    K: Matrix[6], row_start: Int, col_start: Int
) -> Matrix[3]:
    var res = Matrix[3]()
    for i in range(3):
        for j in range(3):
            res[i, j] = K[row_start + i, col_start + j]
    return res^


def set_submatrix_3x3(
    mut K: Matrix[6], block: Matrix[3], row_start: Int, col_start: Int
):
    for i in range(3):
        for j in range(3):
            K[row_start + i, col_start + j] = block[i, j]


def get_transfer_from_stiffness(K: Matrix[6]) -> Matrix[6]:
    var k11 = get_submatrix_3x3(K, 0, 0)
    var k12 = get_submatrix_3x3(K, 0, 3)
    var k21 = get_submatrix_3x3(K, 3, 0)
    var k22 = get_submatrix_3x3(K, 3, 3)

    var k12_inv = inverse_3x3(k12)

    # According to the paper's convention T maps [x_j; F_j] -> [x_k; -F_k].
    # The negative sign on F_k is required for direct chain multiplication:
    # it satisfies equilibrium F_j_next + F_k = 0 => F_j_next = -F_k,
    # ensuring the input vector of the next element [x; F_j_next] matches [x; -F_k].
    var t11 = -(k12_inv @ k11)
    var t21 = -(k21 + k22 @ t11)
    var t22 = -(k22 @ k12_inv)
    var t12 = k12_inv^

    var T = Matrix[6]()
    set_submatrix_3x3(T, t11, 0, 0)
    set_submatrix_3x3(T, t12, 0, 3)
    set_submatrix_3x3(T, t21, 3, 0)
    set_submatrix_3x3(T, t22, 3, 3)

    return T^


def get_stiffness_from_transfer(T: Matrix[6]) -> Matrix[6]:
    var t11 = get_submatrix_3x3(T, 0, 0)
    var t12 = get_submatrix_3x3(T, 0, 3)
    var t21 = get_submatrix_3x3(T, 3, 0)
    var t22 = get_submatrix_3x3(T, 3, 3)

    var t12_inv = inverse_3x3(t12)

    # Convert back from T ([x; -F] convention) to K (standard F=Kx).
    # Since T outputs -F_k and K requires +F_k, we must negate the rows
    # corresponding to forces (2nd block row) when deriving K from T.
    # Note: Eq. 13 in the paper has a typo and misses this negative sign.
    var k11 = -(t12_inv @ t11)
    var k22 = -(t22 @ t12_inv)
    var k12 = t12_inv^
    var k21 = -(t21 + t22 @ k11)

    var K = Matrix[6]()
    set_submatrix_3x3(K, k11, 0, 0)
    set_submatrix_3x3(K, k12, 0, 3)
    set_submatrix_3x3(K, k21, 3, 0)
    set_submatrix_3x3(K, k22, 3, 3)

    return K^


def assemble_system_matrix_limb(
    mat: MaterialProperties, geom: GeometricParameters, omega: Float64
) -> Matrix[6]:
    # Beam 1
    var K1_hat = get_beam_stiffness(mat, geom, omega, geom.L_1, geom.h_1)
    var K1 = transform_matrix(K1_hat, geom.theta_1)
    var T1 = get_transfer_from_stiffness(K1)

    # Beam 2
    var K2_hat = get_beam_stiffness(mat, geom, omega, geom.L_2, geom.h_2)
    var K2 = transform_matrix(K2_hat, geom.theta_2)
    var T2 = get_transfer_from_stiffness(K2)

    # Beam 3
    var K3_hat = get_beam_stiffness(mat, geom, omega, geom.L_3, geom.h_3)
    var K3 = transform_matrix(K3_hat, geom.theta_3)
    var T3 = get_transfer_from_stiffness(K3)

    # Beam 4
    var K4_hat = get_beam_stiffness(mat, geom, omega, geom.L_4, geom.h_4)
    var K4 = transform_matrix(K4_hat, geom.theta_4)
    var T4 = get_transfer_from_stiffness(K4)

    var T_total = T4 @ T3 @ T2 @ T1

    var K_limb = get_stiffness_from_transfer(T_total)

    return K_limb^


def set_submatrix_9x9(
    mut K: Matrix[9], block: Matrix[3], row_start: Int, col_start: Int
):
    for i in range(3):
        for j in range(3):
            K[row_start + i, col_start + j] = block[i, j]


def assemble_full_system_matrix(
    mat: MaterialProperties, geom: GeometricParameters, omega: Float64
) -> Matrix[9]:
    # Limb 1 (top left, 1st quadrant)
    var geom1 = geom.copy()
    var K_limb1 = assemble_system_matrix_limb(mat, geom1, omega)

    # Limb 2 (top right, 2nd quadrant)
    var geom2 = geom.copy()
    geom2.theta_1 = pi - geom2.theta_1
    geom2.theta_2 = pi - geom2.theta_2
    geom2.theta_3 = pi - geom2.theta_3
    geom2.theta_4 = pi - geom2.theta_4
    var K_limb2 = assemble_system_matrix_limb(mat, geom2, omega)

    # Limbs 3 and 4 use opposite orientation relative to the paper's figures.
    # This lets the same geometry object describe all four limbs.

    # Limb 3 (bottom right, 3rd quadrant)
    var geom3 = geom.copy()
    geom3.theta_1 = pi + geom3.theta_1
    geom3.theta_2 = pi + geom3.theta_2
    geom3.theta_3 = pi + geom3.theta_3
    geom3.theta_4 = pi + geom3.theta_4
    var K_limb3 = assemble_system_matrix_limb(mat, geom3, omega)

    # Limb 4 (bottom left, 4th quadrant)
    var geom4 = geom.copy()
    geom4.theta_1 = -geom4.theta_1
    geom4.theta_2 = -geom4.theta_2
    geom4.theta_3 = -geom4.theta_3
    geom4.theta_4 = -geom4.theta_4
    var K_limb4 = assemble_system_matrix_limb(mat, geom4, omega)

    var K_sys = Matrix[9]()

    var k1_11 = get_submatrix_3x3(K_limb1, 0, 0)
    var k1_12 = get_submatrix_3x3(K_limb1, 0, 3)
    var k1_21 = get_submatrix_3x3(K_limb1, 3, 0)
    var k1_22 = get_submatrix_3x3(K_limb1, 3, 3)

    var k2_11 = get_submatrix_3x3(K_limb2, 0, 0)
    var k2_12 = get_submatrix_3x3(K_limb2, 0, 3)
    var k2_21 = get_submatrix_3x3(K_limb2, 3, 0)
    var k2_22 = get_submatrix_3x3(K_limb2, 3, 3)

    var k3_11 = get_submatrix_3x3(K_limb3, 0, 0)
    var k4_11 = get_submatrix_3x3(K_limb4, 0, 0)

    # Node 0 (InR): L1_Start + L4_End
    set_submatrix_9x9(K_sys, k1_11 + k4_11, 0, 0)

    # Node 1 (InL): L2_Start + L3_End
    set_submatrix_9x9(K_sys, k2_11 + k3_11, 3, 3)

    # Node 2 (Out): L1_End + L2_End
    set_submatrix_9x9(K_sys, k1_22 + k2_22, 6, 6)

    # Couplings
    # InR -> Out (L1)
    set_submatrix_9x9(K_sys, k1_12, 0, 6)
    set_submatrix_9x9(K_sys, k1_21, 6, 0)

    # InL -> Out (L2)
    set_submatrix_9x9(K_sys, k2_12, 3, 6)
    set_submatrix_9x9(K_sys, k2_21, 6, 3)

    return K_sys^


def solve_static_response_9x9(K_sys: Matrix[9], F: Matrix[9]) -> Matrix[9]:
    var A = K_sys.copy()
    var B = F.copy()
    var n = 9
    for i in range(n):
        var max_row = i
        var max_val = abs(A[i, i])
        for k in range(i + 1, n):
            if abs(A[k, i]) > max_val:
                max_val = abs(A[k, i])
                max_row = k
        for col in range(i, n):
            var temp = A[i, col]
            A[i, col] = A[max_row, col]
            A[max_row, col] = temp
        var temp_b = B[i, 0]
        B[i, 0] = B[max_row, 0]
        B[max_row, 0] = temp_b

        if abs(A[i, i]) < 1e-20:
            print("Singular 9x9")
            return Matrix[9]()

        for k in range(i + 1, n):
            var factor = A[k, i] / A[i, i]
            for j in range(i, n):
                A[k, j] = A[k, j] - factor * A[i, j]
            B[k, 0] = B[k, 0] - factor * B[i, 0]

    var X = Matrix[9]()
    for i in range(n - 1, -1, -1):
        var sum = 0.0
        for j in range(i + 1, n):
            sum += A[i, j] * X[j, 0]
        X[i, 0] = (B[i, 0] - sum) / A[i, i]
    return X^


@fieldwise_init
struct StaticMetrics(Copyable, ImplicitlyCopyable, Movable):
    """Static performance metrics from a single omega=0 assembly."""

    var amplification_ratio: Float64
    var input_stiffness: Float64
    var output_stiffness: Float64


def calculate_static_metrics(
    mat: MaterialProperties,
    geom: GeometricParameters,
    use_single_sided: Bool = False,
) -> StaticMetrics:
    """
    Ratio, input stiffness, and output stiffness from one static assembly.

    Builds the system once at omega = 0 and solves two load cases (input pair
    and free-input output force). Output stiffness is K_out = F_out / x_out
    with F_in = 0 (paper Eq. (A4)).
    """
    var K_sys = assemble_full_system_matrix(mat, geom, 0.0)
    var f = 100.0

    # Input loading: equal and opposite Fx at input ports.
    var F_in = Matrix[9]()
    F_in[0, 0] = f
    F_in[3, 0] = -f
    var X_in = solve_static_response_9x9(K_sys, F_in)

    var x_out_y = X_in[7, 0]
    var x_in1_x = X_in[0, 0]
    var x_in2_x = X_in[3, 0]

    var ratio: Float64 = 0.0
    var k_in: Float64 = 1e20
    if abs(x_in1_x - x_in2_x) >= 1e-12:
        ratio = x_out_y / (x_in1_x - x_in2_x)
        k_in = f / (x_in1_x - x_in2_x)
        if use_single_sided:
            ratio = ratio * 2.0
            k_in = k_in * 2.0

    # Output loading: Fy at output port, free inputs.
    var F_out = Matrix[9]()
    F_out[7, 0] = f
    var X_out = solve_static_response_9x9(K_sys, F_out)
    var x_out_only = X_out[7, 0]
    var k_out: Float64 = 1e20
    if abs(x_out_only) >= 1e-12:
        k_out = f / x_out_only

    return StaticMetrics(
        amplification_ratio=ratio,
        input_stiffness=k_in,
        output_stiffness=k_out,
    )


def determinant_9x9(K: Matrix[9]) -> Float64:
    var A = K.copy()
    var n = 9
    var det = 1.0

    for i in range(n):
        var max_row = i
        var max_val = abs(A[i, i])
        for k in range(i + 1, n):
            if abs(A[k, i]) > max_val:
                max_val = abs(A[k, i])
                max_row = k

        if max_row != i:
            for col in range(i, n):
                var temp = A[i, col]
                A[i, col] = A[max_row, col]
                A[max_row, col] = temp
            det = -det

        if abs(A[i, i]) < 1e-50:
            return 0.0

        det *= A[i, i]

        for k in range(i + 1, n):
            var factor = A[k, i] / A[i, i]
            for j in range(i, n):
                A[k, j] = A[k, j] - factor * A[i, j]

    return det


def _dynamic_det(
    mat: MaterialProperties,
    geom: GeometricParameters,
    f_hz: Float64,
    m_out: Float64,
    J_out: Float64,
    m_in: Float64,
) -> Float64:
    """Determinant of dynamic stiffness matrix at frequency f_hz (Hz)."""
    var omega = f_hz * 2.0 * pi
    var K_sys = assemble_full_system_matrix(mat, geom, omega)

    var inertia_out = -(omega**2) * m_out
    K_sys[6, 6] = K_sys[6, 6] + inertia_out
    K_sys[7, 7] = K_sys[7, 7] + inertia_out

    var rot_inertia_out = -(omega**2) * J_out
    K_sys[8, 8] = K_sys[8, 8] + rot_inertia_out

    var inertia_in = -(omega**2) * m_in
    K_sys[0, 0] += inertia_in
    K_sys[1, 1] += inertia_in
    K_sys[3, 3] += inertia_in
    K_sys[4, 4] += inertia_in

    return determinant_9x9(K_sys)


def _try_append_root(
    mut frequencies: List[Float64],
    mat: MaterialProperties,
    geom: GeometricParameters,
    f_lo: Float64,
    det_lo: Float64,
    f_hi: Float64,
    det_hi: Float64,
    m_out: Float64,
    J_out: Float64,
    m_in: Float64,
) -> Bool:
    """
    Linearly interpolate a root in [f_lo, f_hi] and accept it if it is not a pole.

    Returns True if a mode was appended.
    """
    if det_hi == det_lo:
        return False
    var f_root = f_lo - det_lo * (f_hi - f_lo) / (det_hi - det_lo)
    var det_root = _dynamic_det(mat, geom, f_root, m_out, J_out, m_in)
    var max_endpoint_det = max(abs(det_hi), abs(det_lo))
    if abs(det_root) < max_endpoint_det:
        frequencies.append(f_root)
        return True
    return False


def calculate_natural_frequencies(
    mat: MaterialProperties,
    geom: GeometricParameters,
    m_out: Float64,
    J_out: Float64,
    m_in: Float64,
    start_f: Float64 = 100.0,
    end_f: Float64 = 100000.0,
    coarse_step: Float64 = 10.0,
    fine_step: Float64 = 10.0,
    max_modes: Int = 3,
) -> List[Float64]:
    """
    Find natural frequencies from dynamic-stiffness determinant zero crossings.

    Defaults coarse_step = fine_step = 10 Hz match the original dense scan.
    For a faster adaptive search, use e.g. coarse_step = 50 and fine_step = 10:
    coarse stepping with fine refinement on each sign change.
    """
    var frequencies = List[Float64]()
    if coarse_step <= 0.0 or fine_step <= 0.0:
        return frequencies^

    var f = start_f
    var prev_det = _dynamic_det(mat, geom, f, m_out, J_out, m_in)
    var f_prev = f
    f += coarse_step

    while f < end_f + 1e-12:
        if len(frequencies) >= max_modes:
            break

        var det = _dynamic_det(mat, geom, f, m_out, J_out, m_in)

        if det * prev_det < 0.0:
            # Refine within [f_prev, f] using fine_step for root accuracy.
            var fa = f_prev
            var da = prev_det
            var fb = fa + fine_step
            if fb > f:
                fb = f
            while fa < f - 1e-15 and len(frequencies) < max_modes:
                var db = _dynamic_det(mat, geom, fb, m_out, J_out, m_in)
                if da * db < 0.0:
                    _ = _try_append_root(
                        frequencies,
                        mat,
                        geom,
                        fa,
                        da,
                        fb,
                        db,
                        m_out,
                        J_out,
                        m_in,
                    )
                    # Advance past this crossing and continue searching.
                    da = db
                    fa = fb
                    fb = min(fa + fine_step, f)
                    if fa >= f - 1e-15:
                        break
                    continue
                elif abs(db) < 1e-12:
                    frequencies.append(fb)
                da = db
                fa = fb
                fb = min(fa + fine_step, f)
                if fa >= f - 1e-15:
                    break
        elif abs(det) < 1e-12:
            frequencies.append(f)

        prev_det = det
        f_prev = f
        f += coarse_step

    return frequencies^


# Note: Reference comparison functions have been moved to references.mojo.
