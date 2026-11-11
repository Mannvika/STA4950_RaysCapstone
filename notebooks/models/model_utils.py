"""Helpers shared by the model notebooks: the baseline whiff models, the venue GLM,
the venue XGBoost model, the indirect effect, the pitcher park ranking and the park fit.

Import the names a notebook needs, for example:
    from model_utils import fit_baseline_models, add_baseline_predictions

Restart the notebook kernel after editing this file so the change is picked up.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
import xgboost as xgb

# Chart colors live in notebooks/plot_style.py, one folder up, so the EDA notebooks share them
sys.path.append(str(Path(__file__).resolve().parent.parent))
from plot_style import NAVY, BLUE, GOLD, GRAY, RULE

# 1. Shared constants
PITCH_NAMES = {'FF': 'Four-seam', 'FC': 'Cutter', 'SL': 'Slider', 'SI': 'Sinker'}

# Pitch types that get a venue adjustment; SL failed the home-team check and stays at the baseline
VENUE_PITCHES = ['FF', 'FC', 'SI']

# Baseline controls (always in the model) and the z-scored pitch traits forward selection can add
CONTROL = ['home_pitcher', 'same_hand']
CANDIDATES = ['relspeed_z', 'spinrate_z', 'horzbreak_arm_z', 'inducedvertbreak_z']

# The five outfield depths averaged into one direction-free measure of park size
DEPTHS = ['LF Depth (ft)', 'LCF Depth (ft)', 'CF Depth (ft)', 'RCF Depth (ft)', 'RF Depth (ft)']


# 2. Whiff-rate conversions
def logit(p):
    # Log-odds of a probability
    return np.log(p / (1 - p))


def sigmoid(x):
    # Probability from log-odds (the inverse of logit)
    return 1 / (1 + np.exp(-x))


def new_rate(p, beta):
    # Apply a logistic coefficient to a baseline whiff rate
    odds = p / (1 - p) * np.exp(beta)
    return odds / (1 + odds)


def to_pts(base, beta):
    # Change in whiff rate, in percentage points, from applying beta to the base rate
    return (new_rate(base, beta) - base) * 100


# 3. Baseline models
def forward_selection_aic(df, target, control_features, candidates):
    # Drop missing values across all potential features so every model is fit on the same rows
    df_clean = df.dropna(subset=[target] + control_features + candidates).copy()
    current, remaining = control_features.copy(), candidates.copy()
    best_aic = smf.logit(f"{target} ~ {' + '.join(current)}", data=df_clean).fit(disp=False).aic

    # Add the candidate with the lowest AIC until no remaining candidate lowers it
    while remaining:
        scores = sorted(
            (smf.logit(f"{target} ~ {' + '.join(current + [f])}", data=df_clean).fit(disp=False).aic, f)
            for f in remaining
        )
        new_aic, best_feature = scores[0]
        if new_aic >= best_aic:
            break
        current.append(best_feature)
        remaining.remove(best_feature)
        best_aic = new_aic

    return smf.logit(f"{target} ~ {' + '.join(current)}", data=df_clean).fit(disp=False), current


def fit_baseline_models(swings, pitch_types):
    # One forward-selected baseline model per pitch type, plus the features each one selected
    models, selected = {}, {}
    for pitch in pitch_types:
        models[pitch], selected[pitch] = forward_selection_aic(
            swings[swings['pitchname'] == pitch], 'whiff_strict', CONTROL, CANDIDATES)
    return models, selected


def add_baseline_predictions(swings, models):
    # Keep the rows the baseline was fit on (no missing traits)
    model_swings = swings.dropna(subset=CONTROL + CANDIDATES).copy()

    # Baseline whiff probability for each swing, clipped away from 0 and 1 so the log-odds stay finite
    model_swings['base_p'] = np.nan
    for pitch, m in models.items():
        rows = model_swings['pitchname'] == pitch
        model_swings.loc[rows, 'base_p'] = m.predict(model_swings[rows]).clip(1e-6, 1 - 1e-6)

    # Baseline log-odds, used as the venue models' offset
    model_swings['base_logit'] = logit(model_swings['base_p'])
    return model_swings


# 4. Same-pitcher shape shifts
# Each trait's deviation from the pitcher's own average for that pitch type and season
DEV = [c.replace('_z', '_dev') for c in CANDIDATES]


def add_shape_shifts(model_swings, models):
    # Adds pitcher_key, the DEV columns and shape_logit in place, and returns the shape coefficients.
    # The data has no numeric pitcher ID, so a pitcher is identified by name and throwing hand
    model_swings['pitcher_key'] = model_swings['pitcher'] + ' (' + model_swings['pitcherthrows'] + ')'
    pitcher_mean = model_swings.groupby(['pitcher_key', 'pitchname', 'season'])[CANDIDATES].transform('mean')
    for z_col, dev_col in zip(CANDIDATES, DEV):
        model_swings[dev_col] = model_swings[z_col] - pitcher_mean[z_col]

    # Baseline coefficient of each trait per pitch type (0 for traits the baseline did not select)
    shape_coefs = pd.DataFrame({p: m.params.reindex(CANDIDATES).fillna(0) for p, m in models.items()}).T

    # Log-odds effect of the swing's shape shift, so removing it gives the pitcher's own average shape
    model_swings['shape_logit'] = sum(model_swings[dev_col] * model_swings['pitchname'].map(shape_coefs[z_col])
                                      for z_col, dev_col in zip(CANDIDATES, DEV))
    return shape_coefs


# 5. Neutral pitcher and park adjustments (pitcher park ranking and park fit)
PARK_COLS = ['direct_logit', 'indirect_logit', 'total_logit']


def add_neutral_prediction(model_swings, models):
    # Adds the shape shifts (add_shape_shifts) and the neutral log-odds and probability in place:
    # each pitch at the pitcher's own average shape, thrown by a visiting pitcher (home-team edge removed)
    add_shape_shifts(model_swings, models)
    home_coef = model_swings['pitchname'].map({p: m.params['home_pitcher'] for p, m in models.items()})
    model_swings['neutral_logit'] = (model_swings['base_logit'] - home_coef * model_swings['home_pitcher']
                                     - model_swings['shape_logit'])
    model_swings['neutral_p'] = sigmoid(model_swings['neutral_logit'])


def load_park_adjustments(path, model_swings, season):
    # Direct, indirect and total park adjustments (log-odds), one row per pitch type and park, recentered
    # so the swing-weighted average park in `season` is 0 for each pitch type
    adj = pd.read_csv(path)[['pitchname', 'venue_id', 'venue_label'] + PARK_COLS]
    n = model_swings[model_swings['season'] == season].groupby(['pitchname', 'venue_id']).size().rename('n')
    adj = adj.join(n, on=['pitchname', 'venue_id']).fillna({'n': 0})
    for col in PARK_COLS:
        center = (adj[col] * adj['n']).groupby(adj['pitchname']).sum() / adj.groupby('pitchname')['n'].sum()
        adj[col] -= adj['pitchname'].map(center)
    return adj.drop(columns='n')


# 6. Venue features
def add_depth_features(model_swings):
    # Adds two columns in place. Average OF depth: the mean of the five outfield depths
    model_swings['Avg OF Depth (ft)'] = model_swings[DEPTHS].mean(axis=1)

    # Pull-side depth: LF for right-handed batters, RF for left-handed batters
    # (bat_side from the data pipeline already has switch hitters batting opposite the pitcher)
    model_swings['Pull Depth (ft)'] = np.where(model_swings['bat_side'] == 'R',
                                               model_swings['LF Depth (ft)'], model_swings['RF Depth (ft)'])


# 7. Venue GLM
def fit_venue_glm(d, formula, cluster=True):
    # Binomial GLM with the baseline log-odds as a fixed offset, so venue coefficients are shifts from the baseline
    model = smf.glm(formula, data=d, family=sm.families.Binomial(), offset=d['base_logit'])
    if not cluster:
        return model.fit()

    # Cluster standard errors by park, since every swing at a park shares its venue features
    groups = d['venue_id'].astype('category').cat.codes.to_numpy()
    return model.fit(cov_type='cluster', cov_kwds={'groups': groups})


def predict_venue_glm(fit, d):
    # Whiff probability for each swing, using its own baseline offset
    return fit.predict(d, offset=d['base_logit'])


# 8. Leave-one-park-out validation
def park_folds(d):
    # Each park in turn is the test set and the other parks are the training set
    for vid in d['venue_id'].unique():
        yield d[d['venue_id'] != vid], d[d['venue_id'] == vid]


def park_result(test, venue_pred):
    # One row per held-out park: its observed whiff rate, the baseline's and the venue model's
    return {'venue_id': test['venue_id'].iloc[0], 'venue_label': test['venue_label'].iloc[0], 'n': len(test),
            'observed': test['whiff_strict'].mean(), 'baseline': test['base_p'].mean(),
            'venue_model': venue_pred.mean()}


def leave_one_park_out(d, fit, predict):
    # fit(train) returns a model and predict(model, test) returns whiff probabilities for the held-out park
    rows = []
    for train, test in park_folds(d):
        model = fit(train)
        rows.append(park_result(test, predict(model, test)))
    return pd.DataFrame(rows)


def weighted_rmse(g, col):
    # Swing-weighted RMSE of park whiff rates, in percentage points
    w = g['n'] / g['n'].sum()
    return np.sqrt((w * (g['observed'] - g[col]) ** 2).sum()) * 100


def lopo_table(df, pitch_types):
    # Baseline and venue-model error per pitch type, in the order of pitch_types
    t = df.groupby('pitchname')[['n', 'observed', 'baseline', 'venue_model']].apply(lambda g: pd.Series({
        'baseline_rmse_pts': weighted_rmse(g, 'baseline'),
        'venue_rmse_pts': weighted_rmse(g, 'venue_model'),
    })).loc[[p for p in pitch_types if p in df['pitchname'].unique()]]

    # Share of the baseline's error that the venue model removes
    t['improvement_pct'] = (1 - t['venue_rmse_pts'] / t['baseline_rmse_pts']) * 100
    return t


# 9. Feature-combination search
def run_combo_search(combos, score_combo, path):
    # Reload saved results when they cover exactly these feature sets
    combo_names = {' + '.join(c) for c in combos}
    if path.exists() and set(pd.read_csv(path)['features']) == combo_names:
        print(f"Loaded cached results from {path}")
        return pd.read_csv(path)

    # Otherwise score every feature set; score_combo(combo) returns one row per pitch type
    rows = []
    for i, combo in enumerate(combos, 1):
        rows.extend(score_combo(combo))
        print(f"{i}/{len(combos)}  {' + '.join(combo)}")

    combo_cv = pd.DataFrame(rows)
    combo_cv.to_csv(path, index=False)
    return combo_cv


def make_combo_table(combo_cv, pitch_types, full_label, full_improvement, avg_pitches):
    # One row per feature set, one column per pitch type, plus the full model for reference
    table = combo_cv.pivot(index='features', columns='pitch', values='improvement_pct')[pitch_types]
    table.loc[full_label] = full_improvement

    # Best feature sets first, by the average over avg_pitches
    avg_col = 'avg_' + '_'.join(avg_pitches)
    table[avg_col] = table[avg_pitches].mean(axis=1)
    return table.sort_values(avg_col, ascending=False)


# 10. Charts
def style_panel(ax, title, fontsize=10):
    # Presentation style for one panel: bold left-aligned title, no top or right border
    ax.set_title(title, loc='left', fontsize=fontsize, fontweight='bold', color=NAVY)
    ax.spines[['top', 'right']].set_visible(False)


def plot_gap_scatter(df, pitch_types, nrows, ncols, figsize, ylabel):
    # One panel per pitch type: observed park gap from the baseline vs. the held-out prediction
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True, layout='constrained')
    lim = df[['observed_gap_pts', 'predicted_gap_pts']].abs().max().max() * 1.1
    for ax, p in zip(axes.flat, pitch_types):
        d = df[df['pitchname'] == p]
        ax.axline((0, 0), slope=1, color=RULE, lw=1, zorder=0)
        ax.axhline(0, color=RULE, lw=0.8, zorder=0)
        ax.axvline(0, color=RULE, lw=0.8, zorder=0)
        ax.scatter(d['observed_gap_pts'], d['predicted_gap_pts'], s=30, color=GOLD if p == 'SL' else BLUE,
                   edgecolor='white', lw=0.5)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        style_panel(ax, PITCH_NAMES[p])
    fig.supxlabel('Observed gap from baseline (pts)', color=GRAY)
    fig.supylabel(ylabel, color=GRAY)
    plt.show()


def plot_learned_shapes(model_swings, shape_models, features, labels, glm_effects, figsize):
    # Park-level feature values: the grid range, the average each feature is held at, and the GLM's SD
    park_raw = model_swings.groupby('venue_id')[features].mean()
    park_mean, park_sd = park_raw.mean(), park_raw.std()

    # One row per pitch type (one XGBoost model each), one column per feature
    fig, axes = plt.subplots(len(shape_models), len(features), figsize=figsize, sharey=True, layout='constrained')
    for row, (p, model) in enumerate(shape_models.items()):
        base = model_swings.loc[model_swings['pitchname'] == p, 'whiff_strict'].mean()
        X_avg_park = park_mean[features].to_frame().T
        avg_park_margin = model.predict(xgb.DMatrix(X_avg_park), output_margin=True)[0]
        for col, f in enumerate(features):
            ax = axes[row, col]

            # XGBoost adjustment across the park range, with the other features at their averages
            grid = np.linspace(park_raw[f].min(), park_raw[f].max(), 200)
            X_grid = pd.DataFrame({feature: np.full(len(grid), park_mean[feature]) for feature in features})
            X_grid[f] = grid
            margin = model.predict(xgb.DMatrix(X_grid), output_margin=True) - avg_park_margin

            # GLM straight line (dashed), only for features the GLM used
            ax.axhline(0, color=RULE, lw=0.8, zorder=0)
            term = glm_effects[(glm_effects['pitch'] == p) & (glm_effects['term'] == f + '_z')]
            if len(term):
                glm_line = term['coef'].iloc[0] * (grid - park_mean[f]) / park_sd[f]
                ax.plot(grid, to_pts(base, glm_line), color=GRAY, lw=1.5, ls='--')
            ax.plot(grid, to_pts(base, margin), color=BLUE, lw=2)

            # Ticks along the bottom mark the parks
            ax.plot(park_raw[f], np.zeros(len(park_raw)), '|', color=NAVY, ms=8, transform=ax.get_xaxis_transform())
            style_panel(ax, f"{PITCH_NAMES[p]}: {labels[f]}", fontsize=9)
    fig.supylabel('Change in whiff rate (pts)', color=GRAY)
    plt.show()


def plot_park_bars(adj, pitch_types, figsize, xlabel):
    # One horizontal bar chart per pitch type, parks sorted by adjustment (blue = more whiffs, gold = fewer)
    fig, axes = plt.subplots(1, len(pitch_types), figsize=figsize, layout='constrained')
    for ax, p in zip(axes, pitch_types):
        s = adj[p].dropna().sort_values()
        ax.barh(s.index, s.values, color=[BLUE if v > 0 else GOLD for v in s.values], height=0.7)
        ax.axvline(0, color=GRAY, lw=1)
        ax.tick_params(axis='y', labelsize=7)
        style_panel(ax, PITCH_NAMES[p])
    fig.supxlabel(xlabel, color=GRAY)
    plt.show()


# Shorter labels for the longest park names, for slide figures
SHORT_PARK = {'George M. Steinbrenner Field': 'Steinbrenner Field', 'Oriole Park at Camden Yards': 'Camden Yards',
              'Great American Ball Park': 'Great American', 'American Family Field': 'American Family'}


def short_park(park):
    return SHORT_PARK.get(park, park)


def style_axes(ax):
    # Slide-figure style: no top or right border, light axis lines, gray tick labels
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(RULE)
    ax.tick_params(colors=GRAY, labelsize=8)


def save_fig(fig, path):
    # Saved at the figure's own size (slide size) and 200 dpi, then shown
    fig.savefig(path, dpi=200)
    plt.show()
