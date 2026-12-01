"""Zero-energy scattering with the Numerov method.

Solves the radial s-wave problem  u''(r) = 2 V(r) u(r) and extracts the 
scattering length a_s and the effective range r_eff. ``run`` tunes the 
potential parameters (v0, r0) so that (a_s, r_eff) match target values.
"""

from absl import logging

import numpy as np
from scipy.integrate import simpson

from src import potentials

# |V(x)| below this value is considered zero, i.e. outside the potential range.
V_CUTOFF = 1e-15


def _converged(value, target, rel_tol, abs_tol=1e-12):
  """Relative test that also works for target == 0."""
  return abs(value - target) <= rel_tol * abs(target) + abs_tol


def find_range(V, x_limit=1e6, tol=1e-12):
  """Finds the point beyond which the potential vanishes (|V| < V_CUTOFF).

  Phase 1 (bracketing): doubles the upper bound until |V| < V_CUTOFF there.
  Phase 2 (bisection): shrinks the bracket [xmin, xmax] until it is narrower
  than tol, keeping |V(xmin)| >= V_CUTOFF and |V(xmax)| < V_CUTOFF.

  Assumes |V| decays monotonically (at least past its last crossing of
  V_CUTOFF), which holds for the potentials in ``potentials.py``.

  Args:
    V: Callable V(x) accepting a numpy array.
    x_limit: Give up if no point below V_CUTOFF is found up to this x.
    tol: Final width of the bracket.

  Returns:
    xmax, the upper end of the final bracket (|V(xmax)| < V_CUTOFF).

  Raises:
    RuntimeError: If the potential does not vanish before x_limit.
  """
  is_outside = lambda x: abs(V(x)) < V_CUTOFF

  # Phase 1: bracket the range.
  xmin = 0.
  xmax = 1e-2
  while not is_outside(xmax):
    xmin = xmax
    xmax *= 2.
    if xmax > x_limit:
      raise RuntimeError(f'Potential does not vanish below x={x_limit}.')

  # Phase 2: bisection.
  while xmax - xmin > tol:
    xmid = 0.5 * (xmin + xmax)
    if is_outside(xmid):
      xmax = xmid
    else:
      xmin = xmid

  return xmax


def solve(x, dx, V):
  """Integrates u''(x) = 2 V(x) u(x) outwards with the Numerov method.

  Initial conditions are u(0) = 0 and u(dx) = 1 (arbitrary normalisation).

  Args:
    x: Uniform grid, shape (n,).
    dx: Grid spacing.
    V: Callable V(x) accepting a numpy array.

  Returns:
    Array u evaluated on the grid x.
  """
  u = np.zeros_like(x)
  u[1] = 1.0

  # Write the equation as u''(x) = -k(x) u(x).
  k = - 2. * V(x)

  # Numerov recurrence:
  #   (1 + dx^2 k_{i+1}/12) u_{i+1} = 2 (1 - 5 dx^2 k_i/12) u_i
  #                                   - (1 + dx^2 k_{i-1}/12) u_{i-1}
  for i in range(1, np.size(x) - 1):
    f_i = 1. - 5. * dx**2 * k[i] / 12.
    f_ip = 1 + dx**2 * k[i+1] / 12.
    f_im = 1 + dx**2 * k[i-1] / 12.
    u[i+1] = (2. * u[i] * f_i - u[i-1] * f_im) / f_ip

  return u


def compute_as_n_re_curves(dx, r0, pot, npoints):
  """Computes a_s and r_eff for npoints values of v0 in [0.01, 50].

  Args:
    dx: Grid spacing.
    r0: Range parameter of the potential.
    pot: Potential name (key of ``potentials.POTENTIALS``).
    npoints: Number of v0 values, equally spaced in [0.01, 50].

  Returns:
    Tuple (a_s, r_eff) of numpy arrays of length npoints.
  """
  v0_values = np.linspace(0.01, 50.0, npoints)

  a_s_list = []
  r_eff_list = []

  for v0 in v0_values:
    a_s, r_eff, _, _ = compute_as_n_re(dx, pot, v0, r0)
    a_s_list.append(a_s)
    r_eff_list.append(r_eff)

  return np.array(a_s_list), np.array(r_eff_list)


def compute_as_n_re(dx, pot, v0, r0, verbose=False):
  """Computes the scattering length and effective range of a potential.

  Args:
    dx: Grid spacing.
    pot: Potential name (key of ``potentials.POTENTIALS``).
    v0: Strength parameter of the potential.
    r0: Range parameter of the potential (must be > 0).
    verbose: If True, logs the parameters and results.

  Returns:
    Tuple (a_s, r_eff, u, C) where u is the zero-energy solution on the grid,
    rescaled so that it matches 1 - r/a_s at the edge of the potential, and C
    is the rescaling constant.

  Raises:
    ValueError: If the potential is unknown or r0 is non-positive.
  """
  if pot not in potentials.POTENTIALS:
    raise ValueError(f'Unknown potential {pot}. Available: {list(potentials.POTENTIALS.keys())}')
  if r0 <= 0.:
    raise ValueError(f'Invalid value for r0={r0}. Only positive values are accepted.')

  V = lambda x: potentials.POTENTIALS[pot](x, v0, r0)

  # Grid: potential range R (n+1 points including 0) plus 3 extra points 
  # beyond it (used to evaluate the logarithmic derivative where V = 0).
  ngrid = int(find_range(V) / dx) + 4
  R = (ngrid - 4) * dx

  if verbose:
    logging.info('Computing scattering length and effective range for: %s', pot)
    logging.info('Chosen parameters are: v0=%1.6f, r0=%1.6f, dx=%1.6f', v0, r0, dx)
    logging.info('Considered potential range R: %1.6f', R)
    logging.info('For this range R, V(R+dx) = %1.6e', V(R+dx))
    logging.info('Number of grid points: %d', ngrid)

  x = np.linspace(0.0, (ngrid - 1) * dx, ngrid,  dtype=np.float64)
  u = solve(x, dx, V)

  # Scattering length: outside the potential u(r) ∝ (r - a_s), so a_s is the
  # zero of the straight line through x[nid], with slope from a centred
  # finite difference.
  nid = ngrid - 2
  a_s = dx * nid - (2. * dx * u[nid]) / (u[nid + 1] - u[nid - 1])

  # Asymptotic zero-energy solution for r > R.
  u_asymptotic = lambda x: 1. - x / a_s

  # Rescale u so that it matches the asymptotic solution at the potential edge.
  nid = ngrid - 3
  C = u_asymptotic(R) / u[nid - 1]
  u *= C

  # Effective range: r_eff = 2 * int_0^R [u_asymptotic^2 - u^2] dr
  r_eff = 2. * (simpson(u_asymptotic(x)[:nid]**2, dx=dx) - simpson(u[:nid]**2, dx=dx))

  if verbose:
    logging.info('Computed scattering length: %1.6f', a_s)
    logging.info('Computed effective range: %1.6f', r_eff)
    logging.info('Computed normalisation constant: %1.6f', C)

  return a_s, r_eff, u, C


def run(cfg):
  """Tunes (v0, r0) so that (a_s, r_eff) match the targets in ``cfg``.

  Strategy: v0 mainly controls a_s and r0 mainly controls r_eff, so we
  alternate between (1) adjusting v0 at fixed r0 until a_s matches and
  (2) adjusting r0 at fixed v0 until r_eff matches, until both are within
  the relative tolerance. Each adjustment is a step search: when the error
  changes sign, the step is reversed and shrunk by a factor 1.1.
  Progress is printed to stdout; nothing is returned.

  Args:
    cfg: Object with attributes ``dx`` (grid spacing), ``pot`` (potential
      name), ``a_s`` (target scattering length) and ``r_eff`` (target effective
      range), e.g. the absl FLAGS.
  """
  # Looser tolerance for very large |a_s| (close to a resonance, where a_s
  # is extremely sensitive to v0).
  if abs(cfg.a_s) < 1000:
    rel_tol = 1e-4
  else:
    rel_tol = 1e-2

  # Initial guess
  v0 = 0.01
  r0 = 1.0

  a_s, r_eff, _, _ = compute_as_n_re(cfg.dx, cfg.pot, v0, r0)

  # Signs used to detect that the search has overshot the target.
  sign_err_a_s = np.sign(a_s - cfg.a_s)   # sign of (a_s - target)
  sign_a_s = np.sign(a_s)                # sign of a_s itself
  sign_err_r_eff = np.sign(r_eff - cfg.r_eff)

  step_v0 = 0.1
  step_r0 = - 0.1 * sign_err_r_eff

  while (not _converged(r_eff, cfg.r_eff, rel_tol)) or (not _converged(a_s, cfg.a_s, rel_tol)):

    # (1) Vary v0 until a_s matches the target.
    while not _converged(a_s, cfg.a_s, rel_tol):

      v0 += step_v0
      a_s, r_eff, _, _ = compute_as_n_re(cfg.dx, cfg.pot, v0, r0)

      # a_s changes sign by passing through infinity (a resonance), not
      # through the target: flip the reference sign so this is not mistaken
      # for an overshoot.
      if (np.sign(a_s) != sign_a_s) and abs(a_s) > 10.:
        sign_err_a_s = -sign_err_a_s
        sign_a_s = np.sign(a_s)

      # Overshoot of the a_s target: reverse the step and shrink it.
      if np.sign(a_s - cfg.a_s) != sign_err_a_s:
        step_v0 /= -1.1
        sign_err_a_s = np.sign(a_s - cfg.a_s)

      # Keep the r_eff sign (and r0 step direction) up to date.
      if np.sign(r_eff - cfg.r_eff) != sign_err_r_eff:
        step_r0 *= -1
        sign_err_r_eff = np.sign(r_eff - cfg.r_eff)

      print(f'vary v0 -> v0: {v0:1.6f}, r0: {r0:1.6f}, a_s: {a_s:1.6f}, r_eff: {r_eff:1.6f}')

    # (2) Vary r0 until r_eff matches the target.
    while not _converged(r_eff, cfg.r_eff, rel_tol):

      r0 += step_r0
      a_s, r_eff, _, _ = compute_as_n_re(cfg.dx, cfg.pot, v0, r0)

      # Overshoot of the r_eff target: reverse the step and shrink it.
      if np.sign(r_eff - cfg.r_eff) != sign_err_r_eff:
        step_r0 /= -1.1
        sign_err_r_eff = np.sign(r_eff - cfg.r_eff)

      print(f'vary r0 -> v0: {v0:1.6f}, r0: {r0:1.6f}, a_s: {a_s:1.6f}, r_eff: {r_eff:1.6f}')
