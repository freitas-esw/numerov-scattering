"""Analytic a_s and r_eff, compared against the Numerov results (plots)."""

import numpy as np
import matplotlib.pyplot as plt

from scipy.special import digamma

from src import plotparams
from src import numerov


def as_square_well(r0, v0):
  """Scattering length of the square well, a_s = r0 (1 - tan(k)/k), k = sqrt(2 v0)."""
  k = np.sqrt(2. * v0)
  return r0 * (1. - np.tan(k) / k)


def as_poschl_teller(r0, v0):
  """Scattering length of the Pöschl-Teller potential (analytic, digamma form)."""
  mu = 1. / r0
  lmb = 0.5 * (1. + np.sqrt(1. + 8. * v0))
  aux1 = 0.5 * np.pi / np.tan(np.pi * lmb / 2.)
  aux2 = np.euler_gamma + digamma(lmb)
  return (aux1 + aux2) / mu


def reff_square_well(r0, v0):
  """Effective range of the square well; k0R = sqrt(2 v0)."""
  k0R = np.sqrt(2. * v0)
  aux1 = k0R / (np.tan(k0R) - k0R)
  aux2 = 1. / (k0R * np.tan(k0R) - k0R**2)
  return r0 * (1. - aux1**2 / 3. + aux2)


def square_well_plots(npoints, r0=1.0, vmin=0.01, vmax=50.0):
  """Plots a_s/R and r_eff/R vs sqrt(2 v0): Numerov (dots) vs exact (line).

  Saves 'square_well_as_vs_v0.svg' and 'square_well_re_vs_v0.svg'.
  """
  cs = plotparams.colors

  dx = 0.0001
  pot = 'square-well'

  # Must match the v0 grid used inside numerov.compute_as_n_re_curves.
  v0 = np.linspace(vmin, vmax, npoints)

  a_s_num, r_eff_num = numerov.compute_as_n_re_curves(dx, r0, pot, npoints)

  a_s_num = a_s_num / r0
  r_eff_num = r_eff_num / r0
  
  a_s_exact = as_square_well(r0, v0) / r0
  r_eff_exact = reff_square_well(r0, v0) / r0

  # --- Scattering length ---
  fig, ax = plt.subplots(figsize=[5.5, 4.5])
  ax.plot(np.sqrt(2. * v0), a_s_exact, color=cs[1], zorder=0)
  ax.scatter(np.sqrt(2. * v0), a_s_num, s=5, marker='.', color=cs[0], zorder=1)
  ax.set_ylim([-10.,10.])
  ax.set_ylabel('$a_s / R$')
  ax.set_xlabel('$\\sqrt{2 v_0}$')
  fig.tight_layout()
  fig.savefig('square_well_as_vs_v0.svg', transparent=True, dpi=300)
  plt.close(fig)

  # --- Effective range ---
  fig, ax = plt.subplots(figsize=[5.5, 4.5])
  ax.plot(np.sqrt(2. * v0), r_eff_exact, color=cs[1], zorder=0)
  ax.scatter(np.sqrt(2. * v0), r_eff_num, s=5, marker='.', color=cs[0], zorder=1)
  ax.set_ylim([-10.,10.])
  ax.set_ylabel('$r_{\\rm{eff}} / R$')
  ax.set_xlabel('$\\sqrt{2 v_0}$')
  fig.tight_layout()
  fig.savefig('square_well_re_vs_v0.svg', transparent=True, dpi=300)
  plt.close(fig)


def poschl_teller_plots(npoints, r0=1.0, vmin=0.01, vmax=50.):
  """Plots a_s/R vs v0 for Pöschl-Teller: Numerov (dots) vs exact (line).

  Saves 'poschl_teller_as_vs_v0.svg'.
  """
  cs = plotparams.colors

  dx = 0.0001
  pot = 'poschl-teller'

  # Must match the v0 grid used inside numerov.compute_as_n_re_curves.
  v0 = np.linspace(vmin, vmax, npoints)

  a_s_num, _ = numerov.compute_as_n_re_curves(dx, r0, pot, npoints)

  a_s_exact = as_poschl_teller(r0, v0)

  fig, ax = plt.subplots(figsize=[5.5, 4.5])
  ax.plot(v0, a_s_exact, color=cs[1], zorder=0)
  ax.scatter(v0, a_s_num, s=5, marker='.', color=cs[0], zorder=1)
  ax.set_ylim([-100.,100.])
  ax.set_ylabel('$a_s$')
  ax.set_xlabel('$v_0$')
  fig.tight_layout()
  fig.savefig('poschl_teller_as_vs_v0.svg', transparent=True, dpi=300)
  plt.close(fig)
