"""Gaussian kernel density estimates with Silverman's bandwidth, computed exactly.

R's ``density()`` takes Silverman's rule of thumb (``bw.nrd0``) by default and bins
the values before a fast Fourier transform; these functions sum every kernel instead,
for the violins of :func:`~cytepool.plotting.plot_variance_fractions` and the first
mode of a distribution of benchmark doses.

References:
    Silverman BW (1986). Density Estimation for Statistics and Data Analysis. Chapman
    and Hall, London.
"""

import math

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

_BLOCK = 64  # points of the grid computed at a time


def silverman_bandwidth(values: FloatArray) -> float:
    """Silverman's rule of thumb, R's bw.nrd0, for values that span a range.

    Where the quartiles coincide, bw.nrd0 takes the standard deviation alone (found
    by probing R 4.4.3; its help page says only that the result stays positive).
    """
    spread = float(np.std(values, ddof=1))
    first, third = np.percentile(values, [25.0, 75.0])
    quartiles = float(third - first) / 1.34
    if quartiles > 0.0:
        spread = min(spread, quartiles)
    return 0.9 * spread * math.pow(values.size, -0.2)


def kernel_density(
    values: FloatArray, grid: FloatArray, bandwidth: float
) -> FloatArray:
    """The Gaussian kernel density estimate of the values at the grid points."""
    density = np.empty(grid.size)
    for start in range(0, grid.size, _BLOCK):
        z = (grid[start : start + _BLOCK, np.newaxis] - values) / bandwidth
        density[start : start + _BLOCK] = np.sum(np.exp(-0.5 * z * z), axis=1)
    scaled: FloatArray = density / (values.size * bandwidth * math.sqrt(2.0 * math.pi))
    return scaled


def kernel_density_slope(
    values: FloatArray, grid: FloatArray, bandwidth: float
) -> FloatArray:
    """The derivative of the Gaussian kernel density estimate at the grid points."""
    slope = np.empty(grid.size)
    for start in range(0, grid.size, _BLOCK):
        z = (grid[start : start + _BLOCK, np.newaxis] - values) / bandwidth
        slope[start : start + _BLOCK] = -np.sum(z * np.exp(-0.5 * z * z), axis=1)
    scale = values.size * bandwidth * bandwidth * math.sqrt(2.0 * math.pi)
    scaled: FloatArray = slope / scale
    return scaled
