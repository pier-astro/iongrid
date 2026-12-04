"""Edit these values in the copied campaign directory."""

from pathlib import Path

from iongrid.sampling import cartesian, lhs
from iongrid.sed import native, table, agn_sed

import numpy as np
import astropy.units as u

ROOT = Path(__file__).resolve().parent
ENGINE = "xstar"
EXECUTABLE = "/data-fast/dragon/software/heasoft-6.36/x86_64-pc-linux-gnu-libc2.39/bin/xstar"
TEMPLATE = ROOT / "xstar.par"

# Fixed SED parameters (logtbb, alpha_ox, gamma_x are varied below):
ENERGY = np.logspace(-4, 3, 1000)   # keV (0.1 eV to 1 MeV)
T_IR = (0.01 * u.Ry).to(u.K, equivalencies=u.temperature_energy()).value   # 0.01 Ry -> ~1578.88 K
LOWCUT_X = (10 * u.Ry).to(u.keV).value                                     # 10 Ry -> ~0.136057 keV
SED = agn_sed(energy=ENERGY, t_ir=T_IR, alpha_uv=-0.5, lowcut_x=LOWCUT_X, highcut_x=150.0)

# Sampling:
SAMPLING = "lhs"       # "lhs", "sobol" or "cartesian"

if SAMPLING == "cartesian":
    PARAMS = cartesian(
        log_t_bb=[4.5, 5.0, 5.5],
        alpha_ox=[-2.2, -1.5, -0.8],
        gamma_x=[1.4, 2.0, 2.6],
        alphaabund=[1/3, 1.0, 3.0],
        feabund=[1/3, 1.0, 3.0],
        nifeabund=[0.63, 1.0, 1.58],
        lognh=[20.0, 22.5, 25.0],
        logxi=[2.0, 4.5, 7.0],
        vturb=[50.0, 1000.0, 10000.0],
    )

elif SAMPLING in ("lhs", "sobol"):
    # Full parameter space. Every population is sampled inside these bounds:
    BOUNDS = {
        # SED:
        "log_t_bb":   (4.5, 5.5),
        "alpha_ox":   (-2.2, -0.8),
        "gamma_x":    (1.4, 2.6),
        # Abundances:
        "alphaabund": (1/3, 3.0),
        "feabund":    (1/3, 3.0),
        "nifeabund":  (0.50, 2.0),
        # Slab (not abundances):
        "lognh":      (20.0, 25.0),
        "logxi":      (2.0, 7.0),
        "vturb":      (50.0, 10000.0),
    }
    LOG_SAMPLED = ("alphaabund", "feabund", "nifeabund", "vturb")

    # Each population is its own LHS (or Sobol) with its own seed.
    # "bounds" only lists the parameters whose range is narrowed for that population.
    # With "sobol", every "samples" must be a power of two.
    POPULATIONS = [
        # Anchors: 18 points, each parameter at its min and max at least once.
        dict(samples=2 * len(BOUNDS), seed=1, anchors=True, method="lhs"),
        # Main populations:
        dict(samples=2**14, seed=12345),                                   # whole space
        dict(samples=2**12, seed=777,   bounds={"lognh": (22.5, 25.0)}),   # high N_H
        dict(samples=2**12, seed=34562, bounds={"logxi": (2.0, 5.0)}),     # low ionization
        ]

    PARAMS = []
    for pop in POPULATIONS:
        PARAMS += lhs(
            bounds={**BOUNDS, **pop.get("bounds", {})},
            samples=pop["samples"],
            seed=pop["seed"],
            anchors=pop.get("anchors", False),
            logarithmic=LOG_SAMPLED,
            method=pop.get("method", SAMPLING),
        )
else:
    raise ValueError("SAMPLING must be 'lhs', 'sobol' or 'cartesian'")

# Cleaning spectra:
CLEAN = "clean"  # "raw", "clean", or "both".
EPS_T = 1e-5
EPS_E = 1e-5
