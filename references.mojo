"""
Literature comparison formulas for paper Figures 4-5.

Simplified analytical ratio models plotted against this library's two-port
dynamic stiffness results. Equation numbers refer to Ling (2019).

References (as cited in the paper):
- Ref [23]: Eq. (19), rhombic
- Ref [28]: Eq. (20), rhombic
- Ref [31]: Eq. (21) rhombic; Eq. (24) parallel
- Ref [25]: Eq. (22), parallel (implemented like Eq. (19); OCR of the paper
  formula may be unreliable for the flexure-link-flexure layout)
- Ref [26]: Eq. (23), parallel
"""

from std.math import pi, sin, cos, tan, atan2
from model import MaterialProperties


# ============================================================================
# Section 3.1 - Rhombic Amplifier Comparisons
# ============================================================================


def ratio_ref23(
    mat: MaterialProperties,
    L: Float64,
    h: Float64,
    d: Float64,
    theta_deg: Float64,
) -> Float64:
    """
    Eq 19 (Ref [23]): Rhombic amplifier ratio.

    R = (K_l L^2 sin theta cos theta) / (2 K_h cos^2 theta + K_l L^2 sin^2 theta)

    Args:
        mat: Material properties.
        L: Total limb length (m).
        h: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        theta_deg: Inclination angle (degrees).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    var theta_rad = theta_deg * pi / 180.0
    var A = d * h
    var I = (d * h**3) / 12.0
    var K_l = mat.E * A / L
    var K_h = mat.E * I / L

    var num = K_l * L**2 * sin(theta_rad) * cos(theta_rad)
    var den = (
        2.0 * K_h * cos(theta_rad) ** 2 + K_l * L**2 * sin(theta_rad) ** 2
    )
    return num / den


def ratio_ref28(
    mat: MaterialProperties,
    L: Float64,
    h: Float64,
    d: Float64,
    theta_deg: Float64,
) -> Float64:
    """
    Eq 20 (Ref [28]): Rhombic amplifier ratio.

    R = L / ((2 K_h cot theta) / (K_l L) + L tan theta)

    Args:
        mat: Material properties.
        L: Total limb length (m).
        h: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        theta_deg: Inclination angle (degrees).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    var theta_rad = theta_deg * pi / 180.0
    var A = d * h
    var I = (d * h**3) / 12.0
    var K_l = mat.E * A / L
    var K_h = mat.E * I / L

    var cot_t = 1.0 / tan(theta_rad)
    var tan_t = tan(theta_rad)
    var term1 = (2.0 * K_h * cot_t) / (K_l * L)
    var term2 = L * tan_t
    return L / (term1 + term2)


def ratio_ref31_rhombic(
    mat: MaterialProperties,
    L: Float64,
    h: Float64,
    d: Float64,
    theta_deg: Float64,
) -> Float64:
    """
    Eq 21 (Ref [31]): Rhombic amplifier ratio.

    R = (K_l L^2 sin theta cos theta) / (12 K_h cos^2 theta + K_l L^2 sin^2 theta)

    Note: This differs from Eq 19 by using 12 K_h instead of 2 K_h,
    accounting for different boundary condition assumptions.

    Args:
        mat: Material properties.
        L: Total limb length (m).
        h: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        theta_deg: Inclination angle (degrees).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    var theta_rad = theta_deg * pi / 180.0
    var A = d * h
    var I = (d * h**3) / 12.0
    var K_l = mat.E * A / L
    var K_h = mat.E * I / L

    var num = K_l * L**2 * sin(theta_rad) * cos(theta_rad)
    var den = (
        12.0 * K_h * cos(theta_rad) ** 2 + K_l * L**2 * sin(theta_rad) ** 2
    )
    return num / den


# ============================================================================
# Section 3.2 - Parallel Amplifier Comparisons
# ============================================================================


def ratio_ref25_parallel(
    mat: MaterialProperties,
    L0: Float64,
    h_flex: Float64,
    d: Float64,
    H: Float64,
) -> Float64:
    """
    Eq 22 (Ref [25]): Parallel amplifier ratio.

    The paper notes that Ref. [23] (Eq. (19)) and Ref. [25] are nearly equal
    (Section 3.2). This implementation uses the Eq. (19) structure with
    L0 = L_flex + L_link and theta = atan(H / L0), because the printed Eq. (22)
    may not be reliable after OCR.

    R = (K_l L0^2 sin theta cos theta) / (2 K_h cos^2 theta + K_l L0^2 sin^2 theta)

    Args:
        mat: Material properties.
        L0: Total horizontal length (m).
        h_flex: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        H: Vertical offset (m).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    # Handle very small H (avoid 0/0)
    if H < 1e-10:
        return 0.0

    # Compute stiffness coefficients (same as Eq 19)
    var A = d * h_flex
    var I = (d * h_flex**3) / 12.0
    var K_l = mat.E * A / L0  # N/m
    var K_h = mat.E * I / L0  # N*m

    # Compute angle from H and L0
    var L_diag = (L0**2 + H**2) ** 0.5
    var s = H / L_diag  # sin(theta)
    var c = L0 / L_diag  # cos(theta)

    # Use Eq 19 formula structure (which matches Ref 23 behavior)
    # R = (K_l L0^2 sin theta cos theta) / (2 K_h cos^2 theta + K_l L0^2 sin^2 theta)
    var num = K_l * L0**2 * s * c
    var den = 2.0 * K_h * c**2 + K_l * L0**2 * s**2

    # Avoid division by zero
    if abs(den) < 1e-20:
        return 0.0

    return num / den


def ratio_ref26_parallel(
    mat: MaterialProperties,
    L0: Float64,
    h_flex: Float64,
    d: Float64,
    H: Float64,
) -> Float64:
    """
    Eq 23 (Ref [26]): Parallel amplifier ratio.

    R = (K_l L0 H) / (4 K_h + K_l H^2)

    Args:
        mat: Material properties.
        L0: Total horizontal length (m).
        h_flex: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        H: Vertical offset (m).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    var A = d * h_flex
    var I = (d * h_flex**3) / 12.0
    var K_l = mat.E * A / L0
    var K_h = mat.E * I / L0

    var num = K_l * L0 * H
    var den = 4.0 * K_h + K_l * H**2

    return num / den


def ratio_ref31_parallel(
    mat: MaterialProperties,
    L0: Float64,
    h_flex: Float64,
    h_link: Float64,
    d: Float64,
    H: Float64,
    L_link: Float64,
) -> Float64:
    """
    Eq 24 (Ref [31]): Parallel amplifier ratio with link stiffness correction.

    R = (K_l L0 H) / (4 K_h + K_l H^2 + 4 K_h (K_l / K_l2))

    where K_l2 is the axial stiffness of the link element.

    Args:
        mat: Material properties.
        L0: Total horizontal length (m).
        h_flex: Flexure thickness (m).
        h_link: Link thickness (m).
        d: Out-of-plane thickness (m).
        H: Vertical offset (m).
        L_link: Link length (m).

    Returns:
        Displacement amplification ratio (differential convention).
    """
    var A = d * h_flex
    var I = (d * h_flex**3) / 12.0
    var K_l = mat.E * A / L0
    var K_h = mat.E * I / L0

    var A2 = d * h_link
    var K_l2 = mat.E * A2 / L_link

    # Correction term: 4.0 * K_h * (K_l / K_l2)
    var num = K_l * L0 * H
    var den = 4.0 * K_h + K_l * H**2 + 4.0 * K_h * (K_l / K_l2)

    return num / den


# ============================================================================
# Result container for rhombic comparisons
# ============================================================================


struct RhombicComparisonResults(Copyable, Movable):
    """Container for rhombic comparison curves."""

    var ref23: List[Float64]
    var ref28: List[Float64]
    var ref31: List[Float64]

    def __init__(out self, capacity: Int):
        self.ref23 = List[Float64](capacity=capacity)
        self.ref28 = List[Float64](capacity=capacity)
        self.ref31 = List[Float64](capacity=capacity)

    def __init__(out self, *, copy: Self):
        self.ref23 = List[Float64](capacity=len(copy.ref23))
        self.ref28 = List[Float64](capacity=len(copy.ref28))
        self.ref31 = List[Float64](capacity=len(copy.ref31))
        for i in range(len(copy.ref23)):
            self.ref23.append(copy.ref23[i])
        for i in range(len(copy.ref28)):
            self.ref28.append(copy.ref28[i])
        for i in range(len(copy.ref31)):
            self.ref31.append(copy.ref31[i])

    def __init__(out self, *, deinit move: Self):
        self.ref23 = move.ref23^
        self.ref28 = move.ref28^
        self.ref31 = move.ref31^


def generate_rhombic_comparisons(
    mat: MaterialProperties,
    L: Float64,
    h: Float64,
    d: Float64,
    theta_values: List[Float64],
    single_sided: Bool,
) -> RhombicComparisonResults:
    """
    Build literature ratio curves for a rhombic theta sweep (Figure 4).

    Args:
        mat: Material properties.
        L: Total limb length (m).
        h: Flexure thickness (m).
        d: Out-of-plane thickness (m).
        theta_values: Angles in degrees.
        single_sided: If True, multiply ratios by 2.

    Returns:
        RhombicComparisonResults with ref23, ref28, and ref31 series.
    """
    var results = RhombicComparisonResults(len(theta_values))

    var factor: Float64 = 1.0
    if single_sided:
        factor = 2.0

    for i in range(len(theta_values)):
        var theta = theta_values[i]
        results.ref23.append(ratio_ref23(mat, L, h, d, theta) * factor)
        results.ref28.append(ratio_ref28(mat, L, h, d, theta) * factor)
        results.ref31.append(ratio_ref31_rhombic(mat, L, h, d, theta) * factor)

    return results^


# ============================================================================
# Result container for parallel comparisons
# ============================================================================


struct ParallelComparisonResults(Copyable, Movable):
    """Container for parallel comparison curves."""

    var ref23: List[Float64]
    var ref25: List[Float64]
    var ref26: List[Float64]
    var ref31: List[Float64]

    def __init__(out self, capacity: Int):
        self.ref23 = List[Float64](capacity=capacity)
        self.ref25 = List[Float64](capacity=capacity)
        self.ref26 = List[Float64](capacity=capacity)
        self.ref31 = List[Float64](capacity=capacity)

    def __init__(out self, *, copy: Self):
        self.ref23 = List[Float64](capacity=len(copy.ref23))
        self.ref25 = List[Float64](capacity=len(copy.ref25))
        self.ref26 = List[Float64](capacity=len(copy.ref26))
        self.ref31 = List[Float64](capacity=len(copy.ref31))
        for i in range(len(copy.ref23)):
            self.ref23.append(copy.ref23[i])
        for i in range(len(copy.ref25)):
            self.ref25.append(copy.ref25[i])
        for i in range(len(copy.ref26)):
            self.ref26.append(copy.ref26[i])
        for i in range(len(copy.ref31)):
            self.ref31.append(copy.ref31[i])

    def __init__(out self, *, deinit move: Self):
        self.ref23 = move.ref23^
        self.ref25 = move.ref25^
        self.ref26 = move.ref26^
        self.ref31 = move.ref31^


def generate_parallel_comparisons(
    mat: MaterialProperties,
    L0: Float64,
    h_flex: Float64,
    h_link: Float64,
    d: Float64,
    L_link: Float64,
    H_values: List[Float64],
    single_sided: Bool,
) -> ParallelComparisonResults:
    """
    Build literature ratio curves for a parallel H sweep (Figure 5).

    Args:
        mat: Material properties.
        L0: Total horizontal length (m).
        h_flex: Flexure thickness (m).
        h_link: Link thickness (m).
        d: Out-of-plane thickness (m).
        L_link: Link length (m).
        H_values: Vertical offsets in metres.
        single_sided: If True, multiply ratios by 2.

    Returns:
        ParallelComparisonResults with ref23, ref25, ref26, and ref31 series.
    """
    var results = ParallelComparisonResults(len(H_values))

    var factor: Float64 = 1.0
    if single_sided:
        factor = 2.0

    for i in range(len(H_values)):
        var H = H_values[i]
        # Ref [23] form uses theta = atan(H / L0)
        var theta_deg = atan2(H, L0) * 180.0 / pi
        results.ref23.append(
            ratio_ref23(mat, L0, h_flex, d, theta_deg) * factor
        )
        results.ref25.append(
            ratio_ref25_parallel(mat, L0, h_flex, d, H) * factor
        )
        results.ref26.append(
            ratio_ref26_parallel(mat, L0, h_flex, d, H) * factor
        )
        results.ref31.append(
            ratio_ref31_parallel(mat, L0, h_flex, h_link, d, H, L_link) * factor
        )

    return results^
