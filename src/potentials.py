"""Short-range potentials V(x) for zero-energy radial scattering.

Each potential has the signature ``V(x, v0, r0)`` and is 
registered by name in ``POTENTIALS``.
"""

import numpy as np

# Registry: potential name -> function V(x, v0, r0)
POTENTIALS = {}


def register_potential(name):
  """Decorator that registers a potential function in POTENTIALS under `name`."""
  def decorator(func):
    POTENTIALS[name] = func
    return func
  return decorator


@register_potential('gaussian')
def gaussian(x, v0=1.0, r0=1.0):
  """Gaussian potential.

    V(x) = - v0 * Exp[-(x / r0)^2] / r0^2
  """
  return - v0 * np.exp(-(x / r0)**2) / r0**2


@register_potential('square-well')
def square_well(x, v0=1.0, r0=1.0):
  """Attractive square well of radius r0.

    V(x) = -v0 / r0^2   for x <= r0,   0 otherwise
  """
  return np.where(x <= r0, -v0 / r0**2, 0.0)


@register_potential('poschl-teller')
def poschl_teller(x, v0=1.0, r0=1.0):
  """Attractive Pöschl-Teller potential.

    V(x) = -(v0 / r0^2) / cosh^2(x / r0)
  """
  return - v0 / (r0**2 * np.cosh(x / r0)**2)
