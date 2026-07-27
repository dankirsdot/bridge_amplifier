"""
Material property presets for flexure amplifier analysis.

Factory functions return `MaterialProperties` (Young's modulus and density)
so analyses share consistent values instead of scattered magic numbers.

Usage:
    from materials import aluminum_6061, steel_304ss

    var mat = aluminum_6061()
    var results = compute_results(mat, geom, mass)
"""

from model import MaterialProperties


# ============================================================================
# Common Engineering Materials (as factory functions)
# ============================================================================


def aluminum_6061() -> MaterialProperties:
    """6061-T6 aluminum: E = 71 GPa, rho = 2770 kg/m^3 (paper default)."""
    return MaterialProperties(E=71.0e9, rho=2770.0)


def aluminum_7075() -> MaterialProperties:
    """7075-T6 aluminum: E = 71.7 GPa, rho = 2810 kg/m^3 (higher strength)."""
    return MaterialProperties(E=71.7e9, rho=2810.0)


def steel_304ss() -> MaterialProperties:
    """304 stainless steel: E = 193 GPa, rho = 8000 kg/m^3."""
    return MaterialProperties(E=193.0e9, rho=8000.0)


def steel_17_4ph() -> MaterialProperties:
    """17-4 PH stainless steel: E = 197 GPa, rho = 7800 kg/m^3 (common for flexures)."""
    return MaterialProperties(E=197.0e9, rho=7800.0)


def titanium_ti6al4v() -> MaterialProperties:
    """Ti-6Al-4V titanium: E = 113.8 GPa, rho = 4430 kg/m^3 (high strength-to-weight)."""
    return MaterialProperties(E=113.8e9, rho=4430.0)


def beryllium_copper() -> MaterialProperties:
    """Beryllium copper C17200: E = 131 GPa, rho = 8250 kg/m^3 (fatigue resistant)."""
    return MaterialProperties(E=131.0e9, rho=8250.0)


def invar_36() -> MaterialProperties:
    """Invar 36: E = 141 GPa, rho = 8050 kg/m^3 (low thermal expansion)."""
    return MaterialProperties(E=141.0e9, rho=8050.0)


def bambu_ppa_cf() -> MaterialProperties:
    """Bambu PPA-CF: E = 9.86 GPa, rho = 1250 kg/m^3 (printed polymer composite)."""
    return MaterialProperties(E=9.86e9, rho=1250.0)


# ============================================================================
# Factory Function for Custom Materials
# ============================================================================


def custom_material(E: Float64, rho: Float64) -> MaterialProperties:
    """
    Create a custom material with given properties.

    Args:
        E: Young's modulus in Pascals (Pa).
        rho: Density in kg/m^3.

    Returns:
        MaterialProperties instance ready for analysis.

    Example:
        var polymer = custom_material(E=3.0e9, rho=1200.0)
    """
    return MaterialProperties(E=E, rho=rho)
