"""
============================================================
BME.70034: Empirical Asset Pricing — Assignment 1
============================================================
Description
-----------
Full pipeline for the seven-factor empirical asset pricing study.
  Part A  – Data construction (CRSP filter, CAT factor, rolling-window betas)
  Part B  – Four cross-sectional panel regression specifications
  Part C  – GRS test on 25 CAT × HML double-sorted portfolios
             (seven-factor model vs. six-factor model)

Required input files (place in the same directory as this script):
  Factors.csv  – Monthly Fama-French 5 factors + MOM + RF
  crsp.csv     – CRSP + Compustat monthly stock data, 2017-2025

Outputs
-------
  (1) Regression table       – four specifications side by side (console)
  (2) CAT summary statistics – mean, std, correlations (console)
  (3) GRS results            – F-statistic, p-value, avg |α|, 5×5 heatmap
                               heatmap_7factor.png  (seven-factor model)
                               heatmap_6factor.png  (six-factor model)
"""

# ============================================================
# 0.  Imports
# ============================================================
import pandas as pd
from pandas.tseries.offsets import MonthEnd

import numpy as np
from numpy.linalg import lstsq

import statsmodels.api as sm

from linearmodels import FamaMacBeth
from linearmodels import PanelOLS

from scipy import stats

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1.  Load Raw Data
# ============================================================
# Read the pre-downloaded factor file and CRSP equity panel.
factors = pd.read_csv("Factors.csv")
crsp    = pd.read_csv("crsp.csv")


# ============================================================
# 2.  CRSP Universe Filter
# ============================================================
# Keep NYSE (EXCHCD=1), NYSE American/AMEX (2), NASDAQ (3).
# Retain ordinary common shares only (SHRCD 10 & 11) to exclude
# ADRs, REITs, ETFs, closed-end funds, and foreign-incorporated issues.
crsp = crsp[
    crsp['EXCHCD'].isin([1, 2, 3]) &
    crsp['SHRCD'].isin([10, 11])
].copy()

# Standardise all dates to the last calendar day of their month
# so that merges on (year, month) work consistently across datasets.
crsp['date']  = pd.to_datetime(crsp['date'], format='%Y-%m-%d') + MonthEnd(0)
crsp['year']  = crsp['date'].dt.year
crsp['month'] = crsp['date'].dt.month

# CRSP sometimes records price as a negative number when it is a bid/ask
# midpoint rather than a closing transaction price; take absolute value.
crsp['PRC'] = crsp['PRC'].abs()

# Market equity in thousands of dollars (SHROUT is in thousands of shares).
crsp['ME'] = crsp['PRC'] * crsp['SHROUT']

# Convert return columns from mixed-type (string codes for missing) to float.
# Non-numeric entries such as "C" or "B" become NaN.
crsp['RET']   = pd.to_numeric(crsp['RET'],   errors='coerce')
crsp['DLRET'] = pd.to_numeric(crsp['DLRET'], errors='coerce')

# Incorporate delisting return to correct for delisting bias
# (Shumway 1997; Shumway & Warther 1999).  When a delisting return is
# available in the same month, compound it with the regular return.
crsp['RET_adj'] = np.where(
    crsp['DLRET'].notna(),
    (1 + crsp['RET'].fillna(0)) * (1 + crsp['DLRET']) - 1,
    crsp['RET']
)

# Exclude penny stocks: drop observations whose prior-month closing price
# was below $5 to reduce microstructure noise and illiquidity bias
# (standard in, e.g., Fama & French 2008).
crsp = crsp.sort_values(['PERMNO', 'date'])
crsp['PRC_lag'] = crsp.groupby('PERMNO')['PRC'].shift(1)
crsp = crsp[crsp['PRC_lag'] >= 5].copy()


# ============================================================
# 3.  Factor Data Preprocessing
# ============================================================
# Parse the compact YYYYMM integer in the factor file into
# separate year and month columns for easier merging.
factors['year']  = factors['yearmonth'].astype(str).str[:4].astype(int)
factors['month'] = factors['yearmonth'].astype(str).str[4:].astype(int)
factors = factors.drop(columns='yearmonth')

cols    = ['year', 'month'] + [c for c in factors.columns if c not in ['year', 'month']]
factors = factors[cols]


# ============================================================
# 4.  Excess Return Calculation and Monthly Winsorisation
# ============================================================
# Merge the risk-free rate (RF) from the factor file into the CRSP panel,
# then subtract it to obtain monthly excess returns.
rf   = factors[['year', 'month', 'RF']]
crsp = crsp.merge(rf, on=['year', 'month'], how='left')
crsp['excess_ret'] = crsp['RET_adj'] - crsp['RF']

# Winsorise excess returns at the 1st and 99th percentiles each month to
# mitigate the influence of extreme outliers on regression estimates
# (Hou, Xue & Zhang 2020 use the same cross-sectional winsorisation).
def winsorize_cross_section(series, lo=0.01, hi=0.99):
    """Clip a cross-sectional return series to its [lo, hi] quantile range."""
    return series.clip(series.quantile(lo), series.quantile(hi))

crsp['excess_ret'] = (
    crsp.groupby(['year', 'month'])['excess_ret']
    .transform(winsorize_cross_section)
)

# Retain only the columns used in subsequent steps.
main = crsp[['PERMNO', 'date', 'year', 'month', 'TICKER', 'ME', 'excess_ret']].copy()


# ============================================================
# Part A-2.  Construct the CAT Factor
# ============================================================
# CAT is a long-short zero-investment factor:
#   Long  – equal-weighted return of stocks whose ticker began with 'C'
#            as of the *prior* month (t-1).
#   Short – equal-weighted return of stocks whose ticker began with 'T'
#            as of the prior month (t-1).
# Using the lagged ticker avoids look-ahead bias in portfolio assignment.
# Portfolios are rebalanced monthly.

main_sorted = main.sort_values(['PERMNO', 'year', 'month'])

# Shift each stock's ticker by one month to obtain the prior-month ticker.
main_sorted['ticker_lag']       = main_sorted.groupby('PERMNO')['TICKER'].shift(1)
main_sorted['ticker_first_lag'] = main_sorted['ticker_lag'].str.upper().str[0]

# Compute equal-weighted returns for the long and short legs separately.
long_ret  = (main_sorted[main_sorted['ticker_first_lag'] == 'C']
             .groupby(['year', 'month'])['excess_ret'].mean())

short_ret = (main_sorted[main_sorted['ticker_first_lag'] == 'T']
             .groupby(['year', 'month'])['excess_ret'].mean())

# CAT return = long leg minus short leg.
cat         = (long_ret - short_ret).reset_index()
cat.columns = ['year', 'month', 'CAT']

# Merge CAT into the factor DataFrame; drop months where any factor is NaN.
factors = factors.merge(cat, on=['year', 'month'], how='left')
factors = factors.dropna().reset_index(drop=True)


# ============================================================
# Output 2.  CAT Factor Summary Statistics
# ============================================================
# Report mean, standard deviation, and pairwise correlations of CAT
# with the other six factors (Rm-Rf, SMB, HML, RMW, CMA, MOM).

OTHER_FACTORS = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']

# Mean and standard deviation for all seven factors.
summary         = factors[['CAT'] + OTHER_FACTORS].agg(['mean', 'std']).T
summary.columns = ['Mean', 'Std']

# Full pairwise correlation matrix; extract the CAT column for reporting.
corr     = factors[['CAT'] + OTHER_FACTORS].corr()
cat_corr = corr[['CAT']].rename(columns={'CAT': 'Corr w/ CAT'}).drop('CAT')

print("\n[CAT Factor — Mean & Std Dev]")
print(summary.to_string(float_format='{:.4f}'.format))
print("\n[CAT Factor — Correlation with Other Six Factors]")
print(cat_corr.to_string(float_format='{:.4f}'.format))


# ============================================================
# Part A-3 & A-4.  Rolling Window Factor Loading Estimation
# ============================================================
# For each stock-month t, estimate seven factor loadings via OLS using
# returns from the strictly prior 24-month window [t-24, t-1].
# Observations with fewer than MIN_OBS valid returns in the window are
# dropped to avoid unreliable estimates.
# The resulting panel of betas spans 2019-01 through 2025-12.

FACTORS    = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM', 'CAT']
MIN_OBS    = 10    # minimum valid monthly observations per estimation window
WINDOW     = 24    # rolling window length in months
DATA_START = pd.Period('2017-01', freq='M')  # earliest month in CRSP sample

# Merge the factor panel into the stock-level data so every row contains
# both the stock's excess return and the contemporaneous factor realizations.
df           = main.merge(factors, on=['year', 'month'], how='inner')
df['period'] = pd.PeriodIndex(year=df['year'], month=df['month'], freq='M')
df           = df.sort_values(['PERMNO', 'period']).reset_index(drop=True)

results = []

for permno, grp in df.groupby('PERMNO'):
    # Process each stock's time series in chronological order.
    grp = grp.sort_values('period').reset_index(drop=True)

    for _, row in grp.iterrows():
        t       = row['period']
        t_start = t - WINDOW  # first month of the 24-month look-back window

        # Skip months where the full 24-month window would pre-date our sample.
        if t_start < DATA_START:
            continue

        # Estimation window is strictly [t-24, t-1] — month t is excluded
        # to ensure the loadings are predetermined at time t.
        window = grp[(grp['period'] >= t_start) & (grp['period'] < t)]
        valid  = window.dropna(subset=['excess_ret'] + FACTORS)

        if len(valid) < MIN_OBS:
            continue  # insufficient data; skip this stock-month

        # OLS: excess_ret = alpha + beta' * factors + epsilon
        y                = valid['excess_ret'].values
        X                = np.column_stack([np.ones(len(valid)), valid[FACTORS].values])
        betas, _, _, _   = lstsq(X, y, rcond=None)

        results.append({
            'PERMNO' : permno,
            'year'   : row['year'],
            'month'  : row['month'],
            'alpha'  : betas[0],
            **{f'b_{f}': betas[j + 1] for j, f in enumerate(FACTORS)}
        })

loadings = pd.DataFrame(results)


# ============================================================
# Part B.  Panel Cross-Sectional Regressions
# ============================================================
# Merge the pre-determined factor loadings (estimated from [t-24, t-1])
# with the contemporaneous month-t excess return.
#
#   Dependent variable   : month-t excess stock return
#   Independent variables: seven rolling-window betas (strictly pre-t)

BETAS = ['b_Mkt-RF', 'b_SMB', 'b_HML', 'b_RMW', 'b_CMA', 'b_MOM', 'b_CAT']

panel = loadings.merge(
    main[['PERMNO', 'year', 'month', 'date', 'excess_ret']],
    on=['PERMNO', 'year', 'month'],
    how='inner'
)

# Drop any observation that is missing a beta or the dependent return.
panel_reg = panel.dropna(subset=BETAS + ['excess_ret']).copy()


# ── (a) Pooled OLS ────────────────────────────────────────────
# Baseline OLS that stacks all stock-month observations.
# HC3 heteroskedasticity-robust standard errors are used; residual
# clustering is not imposed in this specification.
X_ols = sm.add_constant(panel_reg[BETAS])
y_ols = panel_reg['excess_ret']

ols_result = sm.OLS(y_ols, X_ols).fit(cov_type='HC3')


# ── (b) Fama–MacBeth with Newey–West standard errors ─────────
# Runs a separate cross-sectional OLS each month; the time series of
# monthly slope coefficients is used for inference.
# Newey–West kernel (bandwidth=6) corrects for autocorrelation in the
# monthly slope estimates (Fama & MacBeth 1973; Newey & West 1987).
# linearmodels requires a (entity, time) MultiIndex.
fm_data = panel_reg.set_index(['PERMNO', 'date'])
X_fm    = sm.add_constant(fm_data[BETAS])
y_fm    = fm_data['excess_ret']

fm_result = FamaMacBeth(y_fm, X_fm).fit(cov_type='kernel', bandwidth=6)


# ── (c) Pooled OLS with two-way fixed effects ─────────────────
# Stock fixed effects absorb all time-invariant firm characteristics;
# date fixed effects absorb common monthly shocks to all stocks.
# Standard errors are clustered on the entity (stock) dimension to
# account for within-stock serial correlation of residuals.
fe_data = panel_reg.set_index(['PERMNO', 'date'])
X_fe    = fe_data[BETAS]
y_fe    = fe_data['excess_ret']

fe_result = PanelOLS(
    y_fe, X_fe,
    entity_effects=True,
    time_effects=True
).fit(cov_type='clustered', cluster_entity=True)


# ── (d) Two-way FE + two-way clustered standard errors ────────
# Same model as (c).  Additionally clusters on the time dimension to
# correct for cross-sectional correlation of residuals within a given
# calendar month, yielding the most conservative standard errors.
fe_result_2way = PanelOLS(
    y_fe, X_fe,
    entity_effects=True,
    time_effects=True
).fit(cov_type='clustered',
      cluster_entity=True,
      cluster_time=True)


# ── Format and print regression table ─────────────────────────
def significance_stars(p):
    """Return significance-level markers at 10 %, 5 %, and 1 % thresholds."""
    if p < 0.01:   return '***'
    elif p < 0.05: return '**'
    elif p < 0.10: return '*'
    return ''


# Map internal variable names to human-readable row labels.
VAR_LABELS = {
    'const':    'Intercept',
    'b_Mkt-RF': 'Mkt-RF β',
    'b_SMB':    'SMB β',
    'b_HML':    'HML β',
    'b_RMW':    'RMW β',
    'b_CMA':    'CMA β',
    'b_MOM':    'MOM β',
    'b_CAT':    'CAT β',
}


def extract_coefs(params, se, pvals):
    """
    Return a flat dict with formatted coefficient strings and SE strings.
    Each variable gets two entries: the coefficient (with stars) and its SE
    in parentheses, keyed by the human-readable label from VAR_LABELS.
    """
    out = {}
    for v in params.index:
        lbl              = VAR_LABELS.get(v, v)
        out[lbl]         = f"{params[v]:.4f}{significance_stars(pvals[v])}"
        out[f'{lbl}_se'] = f"({se[v]:.4f})"
    return out


# Extract formatted values from each model.
ols_d  = extract_coefs(ols_result.params,         ols_result.bse,             ols_result.pvalues)
fm_d   = extract_coefs(fm_result.params,          fm_result.std_errors,       fm_result.pvalues)
fe_d   = extract_coefs(fe_result.params,          fe_result.std_errors,       fe_result.pvalues)
fe2_d  = extract_coefs(fe_result_2way.params,     fe_result_2way.std_errors,  fe_result_2way.pvalues)

# Append observation count and R² to each model's column dict.
for d, res, r2 in [
    (ols_d,  ols_result,        ols_result.rsquared),
    (fm_d,   fm_result,         fm_result.rsquared),
    (fe_d,   fe_result,         fe_result.rsquared),
    (fe2_d,  fe_result_2way,    fe_result_2way.rsquared),
]:
    d['N']  = f"{int(res.nobs):,}"
    d['R²'] = f"{r2:.4f}"

# Define the row ordering for the published table.
ROW_VARS = ['Intercept', 'Mkt-RF β', 'SMB β', 'HML β',
            'RMW β', 'CMA β', 'MOM β', 'CAT β']

COLS = {
    '(1) Pooled OLS':    ols_d,
    '(2) FM–NW':         fm_d,
    '(3) FE':            fe_d,
    '(4) FE 2-way Clus': fe2_d,
}

# Build a list of row dicts: for each variable, one row for the coefficient
# and an immediately following row for the standard error in parentheses.
rows = []
for v in ROW_VARS:
    coef_row = {'Variable': v}
    se_row   = {'Variable': ''}
    for col, d in COLS.items():
        coef_row[col] = d.get(v, '')           # blank for FE models (no intercept)
        se_row[col]   = d.get(f'{v}_se', '')
    rows.append(coef_row)
    rows.append(se_row)

# Footer rows: observation count, R², and specification indicators.
for label in ['N', 'R²']:
    row = {'Variable': label}
    for col, d in COLS.items():
        row[col] = d.get(label, '')
    rows.append(row)

for label, vals in [
    ('Stock FE', ['No',  'No',            'Yes',           'Yes']),
    ('Date FE',  ['No',  'No',            'Yes',           'Yes']),
    ('SE type',  ['HC3', 'Newey-West(6)', 'Entity clus.', '2-way clus.']),
]:
    row = {'Variable': label}
    for col, v in zip(COLS.keys(), vals):
        row[col] = v
    rows.append(row)

reg_table = pd.DataFrame(rows).set_index('Variable')

print("\n[Panel Cross-Sectional Regression — Dep. var.: month-t excess return]")
print(reg_table.to_string())
print("  *, **, *** : 10 %, 5 %, 1 %   |   SE in parentheses   |   FE models: intercept absorbed")


# ============================================================
# Part C-1.  Double-Sort: 5 × 5 CAT β × HML β Portfolios
# ============================================================
# Each month, sort stocks into five quintiles based on their estimated
# CAT β and independently into five quintiles based on their estimated
# HML β, using the full cross-sectional distribution as breakpoints.
# The intersection of the two sorts yields 25 portfolios.

panel_sorted = panel.dropna(subset=BETAS).copy()

# Assign CAT quintile (1 = lowest loading, 5 = highest) within each month.
panel_sorted['q_CAT'] = (
    panel_sorted.groupby(['year', 'month'])['b_CAT']
    .transform(lambda x: pd.qcut(x, 5, labels=False, duplicates='drop') + 1)
)

# Assign HML quintile within each month.
panel_sorted['q_HML'] = (
    panel_sorted.groupby(['year', 'month'])['b_HML']
    .transform(lambda x: pd.qcut(x, 5, labels=False, duplicates='drop') + 1)
)

panel_sorted = panel_sorted.dropna(subset=['q_CAT', 'q_HML'])
panel_sorted['q_CAT'] = panel_sorted['q_CAT'].astype(int)
panel_sorted['q_HML'] = panel_sorted['q_HML'].astype(int)

# Concatenate quintile labels to form a unique portfolio identifier string.
panel_sorted['portfolio'] = (
    'CAT' + panel_sorted['q_CAT'].astype(str) +
    '_HML' + panel_sorted['q_HML'].astype(str)
)


# ============================================================
# Part C-2.  Equal-Weighted Monthly Excess Returns per Portfolio
# ============================================================
# Average the contemporaneous excess returns of all stocks assigned to
# the same portfolio-month cell.

portfolio_return = (
    panel_sorted
    .groupby(['date', 'year', 'month', 'portfolio'])['excess_ret']
    .mean()
    .reset_index()
    .sort_values(['portfolio', 'date'])
    .reset_index(drop=True)
)


# ============================================================
# Part C-3 to C-5.  GRS Test (Gibbons, Ross & Shanken 1989)
# ============================================================
# For each of the 25 portfolios, run a time-series OLS of portfolio
# excess returns on the factor set. The GRS statistic jointly tests
# that all 25 intercepts (alphas) are equal to zero.
#
# GRS = [(T - N - K) / N] * [α' Σ^{-1} α / (1 + μ_f' Ω^{-1} μ_f)]
# where T = time periods, N = portfolios, K = factors,
#       Σ = N×N residual covariance, Ω = K×K factor covariance.

def run_grs_test(port_ret_df, factor_list):
    """
    Perform the GRS (1989) test on a set of 25 double-sorted portfolios.

    Parameters
    ----------
    port_ret_df : DataFrame
        Must contain columns: date, year, month, portfolio, excess_ret.
    factor_list : list of str
        Names of the factor columns to use as regressors.

    Returns
    -------
    grs_stat     : float    – GRS F-statistic
    grs_pval     : float    – p-value from the F(N, T-N-K) distribution
    avg_abs_alpha: float    – mean absolute alpha across the 25 portfolios
    alpha_vec    : ndarray  – alpha estimate for each portfolio (length N)
    portfolios   : list     – portfolio labels in the same order as alpha_vec
    """
    # Merge portfolio returns with the chosen factor realizations.
    port_reg   = port_ret_df.merge(
        factors[['year', 'month'] + factor_list],
        on=['year', 'month'], how='inner'
    )
    portfolios = sorted(port_reg['portfolio'].unique())
    N = len(portfolios)
    K = len(factor_list)

    # Use a balanced sub-panel: retain only months where all N portfolios
    # have a valid return so the residual covariance matrix is well-defined.
    common_idx = (
        port_reg.groupby(['year', 'month'])['portfolio']
        .nunique()
        .pipe(lambda s: s[s == N])
        .index
    )
    bal = port_reg.set_index(['year', 'month']).loc[common_idx].reset_index()
    T   = bal[['year', 'month']].drop_duplicates().shape[0]

    alpha_list = []
    resid_list = []

    # Estimate OLS alpha and time-series residuals for each portfolio.
    for pf in portfolios:
        sub  = bal[bal['portfolio'] == pf].sort_values(['year', 'month'])
        y_ts = sub['excess_ret'].values
        X_ts = sm.add_constant(sub[factor_list].values)
        res  = sm.OLS(y_ts, X_ts).fit()
        alpha_list.append(res.params[0])
        resid_list.append(res.resid)

    alpha_vec = np.array(alpha_list)
    E         = np.column_stack(resid_list)   # (T, N) residual matrix

    # Unbiased estimate of the N×N residual covariance matrix.
    Sigma_hat  = (E.T @ E) / (T - K - 1)

    # Sample means and K×K covariance of the factor realizations.
    f_data = bal[bal['portfolio'] == portfolios[0]][factor_list].values
    mu_f   = f_data.mean(axis=0)
    Omega  = np.cov(f_data, rowvar=False)

    # GRS F-statistic — equation (10) in Gibbons, Ross & Shanken (1989).
    sh2_alpha  = alpha_vec @ np.linalg.inv(Sigma_hat) @ alpha_vec
    sh2_factor = mu_f      @ np.linalg.inv(Omega)      @ mu_f
    grs_stat   = ((T - N - K) / N) * sh2_alpha / (1 + sh2_factor)
    grs_pval   = 1 - stats.f.cdf(grs_stat, dfn=N, dfd=T - N - K)
    avg_abs_a  = float(np.mean(np.abs(alpha_vec)))

    return grs_stat, grs_pval, avg_abs_a, alpha_vec, portfolios


def print_grs_summary(label, stat, pval, avg_abs):
    """Print the GRS F-statistic, p-value, and average absolute alpha."""
    print(f"\n[GRS Test — {label}]")
    print(f"  GRS F-statistic  : {stat:.4f}")
    print(f"  p-value          : {pval:.4f}")
    print(f"  Avg |alpha|      : {avg_abs:.6f}")


def plot_alpha_heatmap(alpha_vec, portfolios, title, filepath):
    """
    Pivot the 25 alpha estimates into a 5×5 grid
    (rows = CAT quintile, columns = HML quintile) and save as a PNG heatmap.
    """
    df_a          = pd.DataFrame({'portfolio': portfolios, 'alpha': alpha_vec})
    df_a['q_CAT'] = df_a['portfolio'].str.extract(r'CAT(\d)').astype(int)
    df_a['q_HML'] = df_a['portfolio'].str.extract(r'HML(\d)').astype(int)

    hmap              = df_a.pivot(index='q_CAT', columns='q_HML', values='alpha')
    hmap.index.name   = 'CAT quintile'
    hmap.columns.name = 'HML quintile'

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(hmap, annot=True, fmt='.4f', cmap='RdBu_r',
                linewidths=0.5, ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.show()


# ============================================================
# Output 3a.  GRS Results — Seven-Factor Model
# ============================================================
FACTORS_6 = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'MOM']

grs7, p7, avg7, avec7, pf7 = run_grs_test(portfolio_return, FACTORS)

print_grs_summary(
    "7-Factor Model  (Mkt-RF, SMB, HML, RMW, CMA, MOM, CAT)",
    grs7, p7, avg7
)

plot_alpha_heatmap(
    avec7, pf7,
    title=(f"Intercepts (α) — 7-Factor Model\n"
           f"GRS F = {grs7:.4f}   p = {p7:.4f}   Avg|α| = {avg7:.4f}"),
    filepath="heatmap_7factor.png"
)


# ============================================================
# Output 3b.  GRS Results — Six-Factor Model (without CAT)
# ============================================================
grs6, p6, avg6, avec6, pf6 = run_grs_test(portfolio_return, FACTORS_6)

print_grs_summary(
    "6-Factor Model  (Mkt-RF, SMB, HML, RMW, CMA, MOM)",
    grs6, p6, avg6
)

plot_alpha_heatmap(
    avec6, pf6,
    title=(f"Intercepts (α) — 6-Factor Model (without CAT)\n"
           f"GRS F = {grs6:.4f}   p = {p6:.4f}   Avg|α| = {avg6:.4f}"),
    filepath="heatmap_6factor.png"
)


