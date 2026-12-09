"""HAL-RISE: correlated-error exposure of hardware-aware code layouts.

A Breakwater subproject. It takes physical layouts of quantum error-correcting codes, in particular layouts
produced by MIT EQuS's open-source Hardware-Aware Layout package (HAL, https://github.com/EQuS/HAL, MIT
licence), and asks how exposed each layout is to spatially correlated bursts such as particle impacts.

HAL-RISE is an independent PACER research initiative that uses HAL as an external, unmodified dependency.
It is not an official EQuS project or collaboration.

Breakwater core never imports HAL. Layouts cross the boundary as `PlacedCode` JSON files; only
`hal_adapter` imports HAL, and only to write those files.
"""

from .exposure import BurstModel, census, erasure_logicals, exposure_profile
from .layout import PlacedCode, surface_code
from .protection import greedy_protection

__all__ = [
    "PlacedCode",
    "surface_code",
    "BurstModel",
    "census",
    "erasure_logicals",
    "exposure_profile",
    "greedy_protection",
]
