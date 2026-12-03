"""Helpers shared by the EDA notebooks in eda/ and the paper figures.

Put this folder on the path, then import the names a notebook needs, for example:
    sys.path.append('../utils')
    from eda_utils import aggregate_by_venue, top_by_abs

Restart the notebook kernel after editing this file so all changes are picked up.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from seaborn.utils import relative_luminance

from plot_style import CMAP

# One row per (venue, pitch type) in every venue-level table
VENUE_KEYS = ['venue_id', 'venue_label', 'pitchname']


# 1. Per-venue slopes
def fit_slope(x, y):
    # Drop rows where either variable is missing
    ok = x.notna() & y.notna()
    x = x[ok].to_numpy(dtype=float)
    y = y[ok].to_numpy(dtype=float)
    if len(x) < 2:
        return np.nan

    # Least-squares slope
    x_dev = x - x.mean()
    y_dev = y - y.mean()
    return (x_dev * y_dev).sum() / (x_dev ** 2).sum()


def per_venue_slopes(whiff_subset, chars):
    # Fit one slope of strict whiff on each z-scored characteristic per (venue, pitch type)
    rows = []
    for (vid, pname), grp in whiff_subset.groupby(['venue_id', 'pitchname']):
        for c in chars:
            rows.append({
                'venue_id': vid,
                'venue_label': grp['venue_label'].iloc[0],
                'pitchname': pname,
                'n_swings': len(grp),
                'char': c,
                'coefficient': fit_slope(grp[c + '_z'], grp['whiff_strict'])
            })
    return pd.DataFrame(rows)


# 2. Venue-level aggregation
def aggregate_by_venue(df, value_cols, count_name, count_at):
    # Mean of each value column per (venue, pitch type), with the row count inserted at position count_at
    grp = df.groupby(VENUE_KEYS)
    venue_means = grp[value_cols].mean()
    venue_means.insert(count_at, count_name, grp.size())
    return venue_means.reset_index()


# 3. Correlations across venues, one pitch type at a time
def whiff_correlations(venue_df, features, pitch_types):
    # Long table: correlation of each venue feature with strict whiff rate, per pitch type
    results = []
    for p_type in pitch_types:
        ptype_data = venue_df[venue_df['pitchname'] == p_type]
        if ptype_data.empty:
            continue

        whiff_corr = ptype_data[features].corrwith(ptype_data['whiff_strict'])
        stacked = whiff_corr.rename('correlation').rename_axis('venue_feature').reset_index()
        stacked['pitchname'] = p_type
        results.append(stacked)

    return pd.concat(results, ignore_index=True)[['pitchname', 'venue_feature', 'correlation']]


def trait_correlations(venue_df, features, chars, pitch_types):
    # Long table: correlation of each venue feature with each average pitch trait, per pitch type
    results = []
    for p_type in pitch_types:
        ptype_data = venue_df[venue_df['pitchname'] == p_type]
        if ptype_data.empty:
            continue

        cross_corr = ptype_data[features + chars].corr().loc[features, chars]
        stacked = cross_corr.stack().rename('correlation').rename_axis(['venue_feature', 'pitch_trait']).reset_index()
        stacked['pitchname'] = p_type
        results.append(stacked)

    return pd.concat(results, ignore_index=True)[['pitchname', 'venue_feature', 'pitch_trait', 'correlation']]


def top_by_abs(df, col, n=15):
    # The n rows with the largest absolute value of col
    return df.reindex(df[col].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


# 4. Charts
def plot_heatmap(data, title, xlabel='', ylabel='', figsize=(10, 8), cmap=CMAP, fmt='.3f', limit=1):
    # limit pins a diverging scale to +/-limit; limit=None lets seaborn scale to the data
    vmin, vmax = (None, None) if limit is None else (-limit, limit)
    plt.figure(figsize=figsize)
    ax = sns.heatmap(data, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=.5)

    # Write the numbers ourselves: seaborn's annot=True only labels the first row with seaborn < 0.12.3
    # and matplotlib >= 3.8. Dark text on light cells and white text on dark cells, as seaborn does.
    mesh = ax.collections[0]
    for (i, j), v in np.ndenumerate(np.asarray(data, dtype=float)):
        if np.isnan(v):
            continue
        text_color = 'black' if relative_luminance(mesh.cmap(mesh.norm(v))) > .408 else 'white'
        ax.text(j + .5, i + .5, format(v, fmt), ha='center', va='center', color=text_color)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()
