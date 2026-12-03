"""Chart colors shared by every notebook (EDA, model and paper figures).

eda_utils.py and model_utils.py import from this file, so change colors here only.
Restart the notebook kernel after editing this file so all changes are picked up.
"""
import matplotlib as mpl
from matplotlib.colors import to_hex

# Premade colormap closest to the Rays navy and gold
CMAP = 'cividis'
_cmap = mpl.colormaps[CMAP]

NAVY = to_hex(_cmap(0.0))   # '#00224e': panel titles, park tick marks
BLUE = to_hex(_cmap(0.1))   # '#083370': main data color, positive values
GOLD = to_hex(_cmap(0.85))  # '#d6c35d': contrast color, negative values

# Neutrals for axis labels and reference lines
GRAY, RULE = '#5B6676', '#C9D1DB'
