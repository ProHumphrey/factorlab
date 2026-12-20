"""SIC code -> Fama-French 12 industries.

Ranges follow Ken French's Data Library definition (Siccodes12). GICS is
proprietary; FF12 is free, standard in academic work, and SEC provides SIC codes.
"""

from __future__ import annotations

FF12_NAMES = {
    "NoDur": "Consumer non-durables",
    "Durbl": "Consumer durables",
    "Manuf": "Manufacturing",
    "Enrgy": "Energy",
    "Chems": "Chemicals",
    "BusEq": "Business equipment (tech)",
    "Telcm": "Telecom",
    "Utils": "Utilities",
    "Shops": "Retail & wholesale",
    "Hlth": "Healthcare",
    "Money": "Finance",
    "Other": "Other",
}

_RANGES: dict[str, list[tuple[int, int]]] = {
    "NoDur": [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    "Durbl": [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714),
              (3716, 3716), (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)],
    "Manuf": [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569),
              (3580, 3629), (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749),
              (3752, 3791), (3793, 3799), (3830, 3839), (3860, 3899)],
    "Enrgy": [(1200, 1399), (2900, 2999)],
    "Chems": [(2800, 2829), (2840, 2899)],
    "BusEq": [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    "Telcm": [(4800, 4899)],
    "Utils": [(4900, 4949)],
    "Shops": [(5000, 5999), (7200, 7299), (7600, 7699)],
    "Hlth": [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    "Money": [(6000, 6999)],
}


def ff12(sic: int | float | None) -> str | None:
    """FF12 code for a SIC code; None if unknown."""
    if sic is None or sic != sic:  # None or NaN
        return None
    sic = int(sic)
    for industry, ranges in _RANGES.items():
        if any(lo <= sic <= hi for lo, hi in ranges):
            return industry
    return "Other"
