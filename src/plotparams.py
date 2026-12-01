"""Global matplotlib style (APS-like). Importing this module applies it."""

import matplotlib as mpl

# Default color cycle, exposed for use in plotting scripts.
prop_cycle = mpl.rcParams['axes.prop_cycle']
colors = prop_cycle.by_key()['color']

# --- Figure and fonts ---
mpl.rcParams['figure.dpi']     = 100
mpl.rcParams['font.size']      = 17
mpl.rcParams['axes.linewidth'] = 1.25

mpl.rcParams['font.weight']        = 'normal'
mpl.rcParams['axes.labelweight']   = 'normal'
mpl.rcParams['axes.titleweight']   = 'normal'

# --- Legend ---
mpl.rcParams['legend.frameon'] = False
mpl.rcParams['legend.loc']     = 'upper center'

# --- x ticks: inward, minor ticks visible, mirrored on top ---
mpl.rcParams['xtick.labelsize']     = 15
mpl.rcParams['xtick.direction']     = 'in'
mpl.rcParams['xtick.major.width']   = 1.25
mpl.rcParams['xtick.major.size']    = 5
mpl.rcParams['xtick.minor.visible'] = True
mpl.rcParams['xtick.minor.width']   = 1.25
mpl.rcParams['xtick.minor.size']    = 3.5
mpl.rcParams['xtick.top']           = 'on'

# --- y ticks: inward, minor ticks visible, mirrored on the right ---
mpl.rcParams['ytick.labelsize']     = 15
mpl.rcParams['ytick.direction']     = 'in'
mpl.rcParams['ytick.major.width']   = 1.25
mpl.rcParams['ytick.major.size']    = 5
mpl.rcParams['ytick.minor.visible'] = True
mpl.rcParams['ytick.minor.width']   = 1.25
mpl.rcParams['ytick.minor.size']    = 3.5
mpl.rcParams['ytick.right']         = 'on'

# --- Text: mathtext with Computer Modern, no external LaTeX needed ---
mpl.rcParams['text.usetex']      = False
mpl.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['font.family']      = 'STIXGeneral'
