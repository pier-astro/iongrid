"""Explicit native and tabulated incident spectra."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import astropy.units as u
import astropy.constants as const


@dataclass(frozen=True)
class _Table:
    source: object
    axes: tuple[str, ...]

    def resolve(self, params):
        key = tuple(params[name] for name in self.axes)
        if callable(self.source):
            return self.source(*key)
        if isinstance(self.source, Mapping):
            lookup = key[0] if len(key) == 1 else key
            try:
                return self.source[lookup]
            except KeyError as error:
                raise ValueError(f"No tabulated SED for {dict(zip(self.axes, key))}") from error
        return self.source


def native():
    """Use the engine's native SED parameters."""
    return None


def table(source, *, axes=()):
    """Select a native file or an (energy_keV, relative photons/keV) spectrum."""
    axes = tuple(axes)
    if len(set(axes)) != len(axes):
        raise ValueError("SED axes must be unique")
    if isinstance(source, Mapping) and not axes:
        raise ValueError("A SED mapping requires axes")
    if axes and not (callable(source) or isinstance(source, Mapping)):
        raise ValueError("SED axes require a mapping or callable")
    return _Table(source, axes)


def spectrum(source):
    """Validate the common array convention before engine-specific conversion."""
    arrays = np.asarray(source, dtype=float)
    if arrays.ndim != 2 or arrays.shape[0] != 2:
        raise ValueError("A tabulated SED requires two one-dimensional arrays")
    energy, photons = arrays
    if (len(energy) < 2 or not np.all(np.isfinite([energy, photons]))
            or np.any(energy <= 0) or np.any(np.diff(energy) <= 0)
            or np.any(photons < 0) or not np.any(photons > 0)):
        raise ValueError("Expected increasing positive keV and finite nonnegative photon density")
    return energy, photons


def agn_sed(energy, t_ir, alpha_uv, lowcut_x, highcut_x):
    """Big blue bump + X-ray power law. Free axes: log_t_bb, alpha_ox, gamma_x."""
    # Constants:
    K_BOLTZ = const.k_B.to(u.keV / u.K).value                            # Boltzmann constant (keV / K)
    E_2500A = (2500 * u.AA).to(u.keV, equivalencies=u.spectral()).value  # Energy (keV) of 2500 Å, ~0.00496 keV
    E_2KEV = 2.0                                                         # Energy (keV) of the X-ray anchor
    def sed(log_t_bb, alpha_ox, gamma_x):
        e = energy
        # Big blue bump:
        def bbb(x):
            return x**alpha_uv * np.exp(-x / (K_BOLTZ * 10**log_t_bb)) * np.exp(-(K_BOLTZ * t_ir) / x)
        # Flux at 2 keV:
        f_2kev = bbb(E_2500A) * (E_2KEV / E_2500A) ** alpha_ox
        # Shape of X-ray powerlaw:
        shape = (e / E_2KEV) ** (1.0 - gamma_x) * np.exp(-(e - E_2KEV) / highcut_x)
        # Re-scale X-ray powerlaw shape w/ flux at 2 keV and add low-energy cut-off:
        xray = f_2kev * shape * np.exp(-lowcut_x / e + lowcut_x / E_2KEV)
        # table() wants photons/keV, so divide F_freq by E:
        return np.array([e, (bbb(e) + xray) / e])   
    return table(sed, axes=("log_t_bb", "alpha_ox", "gamma_x"))


def native_file(source):
    return isinstance(source, (str, Path))
