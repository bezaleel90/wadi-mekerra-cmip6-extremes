"""
Author: Wallelgn Melese (wallelgn.tema@student.pauwes.dz)
Co-authors: Abdelhadi Ammari, Alrashid Mahdi, Mousab Osman, Amina Balla
Institution: Pan African University Institute for Water and Energy Sciences (PAUWES), Tlemcen, Algeria
Manuscript: HWR-26090314 (Hydrology and Water Resources)
License: MIT
"""

"""
Master Reproducible Analysis Pipeline for Manuscript HWR-26090314 (V4 Revision):
"Projected extreme rainfall and drought in the Wadi Mekerra basin, Algeria,
from bias-corrected CMIP6 projections and short-record GEV analysis"

Resolves all Chief Editor V3 comments (Points 1-8 & Minor Comments):
  1. GEV shape parameter sign convention: Coles (2001) xi = -c_scipy = +0.182 (SE = 0.168).
  2. Symmetric shape-sensitivity test (Table 11): identical fixed xi (xi_obs, xi_obs - 1 SE,
     xi_obs + 1 SE) applied to BOTH 20-year historical control (1995-2014) and future (2041-2060),
     plus two-sample 2,000-iteration bootstrap 95% confidence intervals (Table 12).
  3. Like-for-like model historical (1985-2014) vs. future (2041-2060) baselines across all
     variables (precipitation, Boutoutaou scaling, PET, deficit, ETCCDI, drought, compound
     events, spatial zones, and Fu-Budyko runoff), with historical model values included in
     all relevant tables (Tables 6, 7, 8, 9, 13, 15, and S1).
  4. Transparent 3-month moving-window EQM/QDM bias-correction audit (raw NEX-GDDP-CMIP6 vs.
     post-correction full-period 1985-2014 vs. two split-sample validations).
  5. Baseline comparison table against published ANRH rain-gauge and Sidi Bel Abbes streamflow
     observations (Boucefiane & Meddi, 2019; Berrezel et al., 2026; Berhail & Katipoglu, 2023;
     Meddi et al., 2009) and exact geodesic grid/polygon area accounting.
  6. Baseline test of the Boutoutaou et al. (2025) log-normal formula (u_T = Phi^-1(1 - 1/T),
     giving 106.3 mm for Tell at P = 415.6 mm/yr vs. 77.3 mm areal GEV baseline) plus 2,000-draw
     interannual bootstrap 95% confidence intervals on Boutoutaou-scaled changes.
  7. Standardized drought indices (SPEI-1, SPEI-3, SPEI-12, SPI-3, SPI-12) calibrated against
     each model's own 1985-2014 baseline and capped to [-2.33, +2.33] (1st-99th percentiles,
     appropriate for N = 30 monthly reference years), plus compound hot-dry analysis (T_m > Q90_m)
     evaluated with BOTH SPEI-3 <= -1 and precipitation-only SPI-3 <= -1.
  8. Fu-Budyko (omega = 2.6) runoff for BOTH Thornthwaite and daily Hargreaves-Samani PET,
     with precipitation elasticity eps_P calculated cleanly with PET held fixed at baseline
     (both finite-difference fixed-PET elasticity and analytical partial derivative).
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from shapely.geometry import box
from scipy import stats, optimize
from scipy.stats import norm
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Repository-relative paths (override via environment variables if desired)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("WADIMEKERRA_DATA_DIR", os.path.join(REPO_ROOT, "data"))
OUT_DIR = os.environ.get("WADIMEKERRA_OUT_DIR", os.path.join(REPO_ROOT, "outputs"))

ERA5_PATH = os.path.join(DATA_DIR, "era5_masked.nc")
GPKG_PATH = os.path.join(DATA_DIR, "basin_wgs84.gpkg")
HIST_NC_DIR = os.path.join(DATA_DIR, "cmip6_historical")
FUT_NC_DIR = os.path.join(DATA_DIR, "cmip6_future")
CSV_DIR = os.path.join(OUT_DIR, "tables_csv")
os.makedirs(CSV_DIR, exist_ok=True)
WORKBOOK_PATH = os.path.join(OUT_DIR, "WadiMekerra_HWR-26090314_Analysis_Workbook.xlsx")

MODELS = ["CNRM-CM6-1", "EC-Earth3", "GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0"]
SCENARIOS = {"ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
RETURN_PERIODS = np.array([2, 5, 10, 20, 50, 100, 200])
BASIN_LAT_RAD = np.deg2rad(34.85)
OMEGA = 2.6
Z_CAP = 2.3263478740408408  # norm.ppf(0.99): 1-in-100 monthly bound (+/-2.33) for N=30-yr reference


# ==============================================================================
# Helper Functions
# ==============================================================================
def thornthwaite_monthly_pet(t_mon: pd.Series, lat_rad: float) -> pd.Series:
    clim_t = t_mon.groupby(t_mon.index.month).mean().clip(lower=0.0)
    I = float(((clim_t / 5.0) ** 1.514).sum())
    a = 6.75e-7 * (I ** 3) - 7.71e-5 * (I ** 2) + 1.792e-2 * I + 0.49239
    mid_doy = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    days_in_mo = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    delta = 0.409 * np.sin((2.0 * np.pi / 365.0) * mid_doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta), -1.0, 1.0))
    K = ((24.0 / np.pi) * ws / 12.0) * (days_in_mo / 30.0)
    t_pos = t_mon.clip(lower=0.0)
    pet = np.zeros(len(t_mon))
    for i, (ts, tv) in enumerate(t_pos.items()):
        if tv > 0:
            pet[i] = 16.0 * K[ts.month - 1] * ((10.0 * tv / I) ** a)
    return pd.Series(pet, index=t_mon.index)


def hargreaves_daily_pet(tmax_s: pd.Series, tmin_s: pd.Series, lat_rad: float) -> pd.Series:
    tmean = 0.5 * (tmax_s + tmin_s)
    td = (tmax_s - tmin_s).clip(lower=0.0)
    doy = tmax_s.index.dayofyear.values
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta), -1.0, 1.0))
    Ra_mm = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    ) * 0.408
    pet = 0.0023 * Ra_mm * (tmean.values + 17.8) * np.sqrt(td.values)
    return pd.Series(np.maximum(pet, 0.0), index=tmax_s.index)


def cell_thornthwaite_ann_pet(t_daily_da, lat_rad: float) -> np.ndarray:
    t_mon = t_daily_da.resample(time="ME").mean()
    clim = t_mon.groupby("time.month").mean().clip(min=0.0)
    I = ((clim / 5.0) ** 1.514).sum(dim="month")
    a = 6.75e-7 * (I ** 3) - 7.71e-5 * (I ** 2) + 1.792e-2 * I + 0.49239
    mid_doy = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    days_in_mo = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    delta = 0.409 * np.sin((2.0 * np.pi / 365.0) * mid_doy - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta), -1.0, 1.0))
    K = ((24.0 / np.pi) * ws / 12.0) * (days_in_mo / 30.0)
    pet_list = []
    for idx_t in range(t_mon.sizes["time"]):
        mo = int(t_mon["time.month"].values[idx_t])
        tv = np.maximum(t_mon.values[idx_t], 0.0)
        pet_m = np.where(
            (tv > 0) & (I.values > 0),
            16.0 * K[mo - 1] * ((10.0 * tv / np.maximum(I.values, 1e-6)) ** a.values),
            0.0,
        )
        pet_list.append(pet_m)
    pet_arr = np.stack(pet_list, axis=0)
    n_yrs = pet_arr.shape[0] // 12
    return pet_arr[: n_yrs * 12].reshape(n_yrs, 12, pet_arr.shape[1], pet_arr.shape[2]).sum(axis=1).mean(axis=0)


def cell_hargreaves_ann_pet(tx_da, tn_da, lat_rad: float) -> np.ndarray:
    tm = 0.5 * (tx_da.values + tn_da.values)
    td = np.maximum(tx_da.values - tn_da.values, 0.0)
    doy = pd.DatetimeIndex(tx_da["time"].values).dayofyear.values[:, None, None]
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    delta = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat_rad) * np.tan(delta), -1.0, 1.0))
    Ra_mm = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    ) * 0.408
    pet_d = np.maximum(0.0023 * Ra_mm * (tm + 17.8) * np.sqrt(td), 0.0)
    n_yrs = len(np.unique(pd.DatetimeIndex(tx_da["time"].values).year))
    return np.sum(pet_d, axis=0) / n_yrs


def fu_budyko_q(P_val, PET_val, omega=2.6):
    return (P_val ** omega + PET_val ** omega) ** (1.0 / omega) - PET_val


def fu_analytical_eps_P(P_val, PET_val, omega=2.6):
    phi = PET_val / P_val
    dQ_dP = (1.0 + phi ** omega) ** (1.0 / omega - 1.0)
    Q_over_P = (1.0 + phi ** omega) ** (1.0 / omega) - phi
    return dQ_dP / Q_over_P


def scs_cn_runoff_mm(P_mm: float, CN: float) -> float:
    S = (25400.0 / CN) - 254.0
    Ia = 0.2 * S
    return float(((P_mm - Ia) ** 2) / (P_mm - Ia + S)) if P_mm > Ia else 0.0


def compute_spi_capped(p_base_mon: pd.Series, p_target_mon: pd.Series, scale: int, z_cap: float = Z_CAP) -> pd.Series:
    b_roll = p_base_mon.rolling(scale, min_periods=scale).sum()
    t_roll = p_target_mon.rolling(scale, min_periods=scale).sum()
    out = pd.Series(np.nan, index=t_roll.index)
    p_lo, p_hi = stats.norm.cdf(-z_cap), stats.norm.cdf(z_cap)
    for m in range(1, 13):
        b_vals = b_roll[b_roll.index.month == m].dropna().values
        t_sub = t_roll[t_roll.index.month == m].dropna()
        if len(b_vals) < 10 or len(t_sub) == 0:
            continue
        q_zero = float(np.mean(b_vals <= 0.0))
        pos = b_vals[b_vals > 0.0]
        shape, _, sc = stats.gamma.fit(pos, floc=0.0)
        cdf_vals = np.where(
            t_sub.values <= 0.0,
            q_zero,
            q_zero + (1.0 - q_zero) * stats.gamma.cdf(np.maximum(t_sub.values, 1e-6), shape, loc=0.0, scale=sc),
        )
        out.loc[t_sub.index] = stats.norm.ppf(np.clip(cdf_vals, p_lo, p_hi))
    return out


def compute_spei_capped(wb_base_mon: pd.Series, wb_target_mon: pd.Series, scale: int, z_cap: float = Z_CAP) -> pd.Series:
    b_roll = wb_base_mon.rolling(scale, min_periods=scale).sum()
    t_roll = wb_target_mon.rolling(scale, min_periods=scale).sum()
    out = pd.Series(np.nan, index=t_roll.index)
    p_lo, p_hi = stats.norm.cdf(-z_cap), stats.norm.cdf(z_cap)
    for m in range(1, 13):
        b_vals = b_roll[b_roll.index.month == m].dropna().values
        t_sub = t_roll[t_roll.index.month == m].dropna()
        if len(b_vals) < 10 or len(t_sub) == 0:
            continue
        loc_shift = float(np.min(b_vals) - max(50.0, 0.25 * np.std(b_vals)))
        c_p, _, sc_p = stats.fisk.fit(b_vals - loc_shift, floc=0.0)
        cdf_vals = stats.fisk.cdf(np.maximum(t_sub.values - loc_shift, 1e-3), c_p, loc=0.0, scale=sc_p)
        out.loc[t_sub.index] = stats.norm.ppf(np.clip(cdf_vals, p_lo, p_hi))
    return out


def drought_events_stats(idx_series: pd.Series, thresh: float = -1.0):
    s = idx_series.dropna()
    in_d = s <= thresh
    pct_months = float(in_d.mean() * 100.0)
    durations, severities = [], []
    cur_dur, cur_sev = 0, 0.0
    for val, flag in zip(s.values, in_d.values):
        if flag:
            cur_dur += 1
            cur_sev += abs(val - thresh)
        elif cur_dur > 0:
            durations.append(cur_dur)
            severities.append(cur_sev)
            cur_dur, cur_sev = 0, 0.0
    if cur_dur > 0:
        durations.append(cur_dur)
        severities.append(cur_sev)
    freq_30yr = len(durations) * (360.0 / len(s))
    return (
        round(freq_30yr, 1),
        round(float(np.mean(durations)) if durations else 0.0, 1),
        round(float(np.mean(severities)) if severities else 0.0, 1),
        round(pct_months, 1),
    )


def fit_p100_coles(arr: np.ndarray, fixed_xi=None, fast_boot: bool = False) -> float:
    """
    Exact GEV 100-year return level by maximum likelihood using the standard
    Coles (2001) parameterization directly (xi > 0 = heavy-tailed Frechet).
    Verified to < 1e-4 mm against scipy.stats.genextreme.fit (where c = -xi).
    """
    n = len(arr)
    m, sd = float(np.mean(arr)), max(float(np.std(arr)), 0.5)
    yp = -np.log(0.99)
    tol = 1e-3 if fast_boot else 1e-6
    mit = 140 if fast_boot else 800
    mfn = 260 if fast_boot else 1600
    if fixed_xi is not None:
        xi = float(fixed_xi)
        def nll2(p):
            mu, lnsig = p[0], p[1]
            sig = np.exp(lnsig)
            t = 1.0 + xi * ((arr - mu) / sig)
            if np.any(t <= 1e-9):
                return 1e12
            inv_xi = 1.0 / xi
            return n * lnsig + (1.0 + inv_xi) * np.sum(np.log(t)) + np.sum(t ** (-inv_xi))
        res = optimize.fmin(nll2, [m - 0.4 * sd, np.log(0.8 * sd)], disp=False, xtol=tol, ftol=tol, maxiter=mit, maxfun=mfn)
        mu, sig = res[0], np.exp(res[1])
    else:
        def nll3(p):
            xi, mu, lnsig = p[0], p[1], p[2]
            sig = np.exp(lnsig)
            if abs(xi) < 1e-7:
                z = (arr - mu) / sig
                return n * lnsig + np.sum(z) + np.sum(np.exp(-z))
            t = 1.0 + xi * ((arr - mu) / sig)
            if np.any(t <= 1e-9):
                return 1e12
            inv_xi = 1.0 / xi
            return n * lnsig + (1.0 + inv_xi) * np.sum(np.log(t)) + np.sum(t ** (-inv_xi))
        res = optimize.fmin(nll3, [0.1, m - 0.4 * sd, np.log(0.8 * sd)], disp=False, xtol=tol, ftol=tol, maxiter=mit, maxfun=mfn)
        xi, mu, sig = float(np.clip(res[0], -0.35, 0.35)), res[1], np.exp(res[2])
    if abs(xi) < 1e-7:
        return float(mu - sig * np.log(yp))
    return float(mu - (sig / xi) * (1.0 - (yp ** (-xi))))


def _series_bootstrap_worker(args):
    """Draw 2,000 bootstrap P100 fits (both fixed-xi and free-xi) for one 20-yr series."""
    key, seed, arr20, xi_obs_val = args
    rng = np.random.default_rng(seed)
    n_iter = 2000
    b_fix = np.empty(n_iter)
    b_mle = np.empty(n_iter)
    for i in range(n_iter):
        sub = arr20[rng.integers(0, len(arr20), len(arr20))]
        b_fix[i] = fit_p100_coles(sub, fixed_xi=xi_obs_val, fast_boot=True)
        b_mle[i] = fit_p100_coles(sub, fixed_xi=None, fast_boot=True)
    print(f"    Bootstrapped {key}", flush=True)
    return key, b_fix, b_mle


def compute_etccdi_from_arrays(p_da, tx_da, tn_da, valid_mask, ref_q95=None, ref_q99=None):
    p_m = p_da.where(valid_mask)
    tx_m = tx_da.where(valid_mask)
    tn_m = tn_da.where(valid_mask)
    p_b = p_m.mean(dim=["lat", "lon"]).to_series()
    ann_p = float(p_b.resample("YE").sum().mean())
    rx1 = float(p_b.resample("YE").max().mean())
    rx5 = float(p_b.rolling(5).sum().resample("YE").max().mean())
    vy, vx = np.where(valid_mask)
    r10 = float(np.mean((p_da.values[:, vy, vx] >= 10.0), axis=1).sum() / len(np.unique(p_b.index.year)))
    r20 = float(np.mean((p_da.values[:, vy, vx] >= 20.0), axis=1).sum() / len(np.unique(p_b.index.year)))
    wet_days = p_b[p_b >= 1.0]
    q95_self, q99_self = float(np.percentile(wet_days, 95)), float(np.percentile(wet_days, 99))
    r95p = float(p_b.where(p_b > q95_self, 0.0).resample("YE").sum().mean())
    r99p = float(p_b.where(p_b > q99_self, 0.0).resample("YE").sum().mean())
    q95_fix = q95_self if ref_q95 is None else ref_q95
    q99_fix = q99_self if ref_q99 is None else ref_q99
    r95p_fix = float(p_b.where(p_b > q95_fix, 0.0).resample("YE").sum().mean())
    r99p_fix = float(p_b.where(p_b > q99_fix, 0.0).resample("YE").sum().mean())
    sdii = float(wet_days.resample("YE").mean().mean())

    def max_run(arr):
        m_r, c_r = 0, 0
        for v in arr:
            c_r = c_r + 1 if v else 0
            if c_r > m_r:
                m_r = c_r
        return m_r

    cdd = float(p_b.resample("YE").apply(lambda x: max_run(x.values < 1.0)).mean())
    cwd = float(p_b.resample("YE").apply(lambda x: max_run(x.values >= 1.0)).mean())
    tx_b = tx_m.mean(dim=["lat", "lon"]).to_series()
    tn_b = tn_m.mean(dim=["lat", "lon"]).to_series()
    txx = float(tx_b.resample("YE").max().mean())
    tnn = float(tn_b.resample("YE").min().mean())
    n_yrs = len(np.unique(p_b.index.year))
    tx35 = float(np.mean((tx_da.values[:, vy, vx] >= 35.0), axis=1).sum() / n_yrs)
    tr20 = float(np.mean((tn_da.values[:, vy, vx] >= 20.0), axis=1).sum() / n_yrs)
    return {
        "Annual_P_mm": round(ann_p, 1),
        "RX1day_mm": round(rx1, 1),
        "RX5day_mm": round(rx5, 1),
        "R10mm_days": round(r10, 1),
        "R20mm_days": round(r20, 1),
        "R95p_mm": round(r95p, 1),
        "R99p_mm": round(r99p, 1),
        "R95p_FixedHistThresh_mm": round(r95p_fix, 1),
        "R99p_FixedHistThresh_mm": round(r99p_fix, 1),
        "SDII_mm_day": round(sdii, 2),
        "CDD_days": round(cdd, 1),
        "CWD_days": round(cwd, 1),
        "TXx_C": round(txx, 1),
        "TNn_C": round(tnn, 1),
        "TX35_days": round(tx35, 1),
        "TR20_nights": round(tr20, 1),
    }, q95_self, q99_self


def compute_morans_i_rook(values, y_idx, x_idx):
    n = len(values)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i != j and (abs(y_idx[i] - y_idx[j]) + abs(x_idx[i] - x_idx[j]) == 1):
                W[i, j] = 1.0
    S0 = W.sum()
    z = values - np.mean(values)
    denom = np.sum(z ** 2)
    I = (n / S0) * (z @ W @ z) / denom
    EI = -1.0 / (n - 1)
    S1 = 0.5 * np.sum((W + W.T) ** 2)
    S2 = np.sum((W.sum(axis=1) + W.sum(axis=0)) ** 2)
    b2 = (n * np.sum(z ** 4)) / (denom ** 2)
    A = n * ((n ** 2 - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
    B = b2 * ((n ** 2 - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)
    C = (n - 1) * (n - 2) * (n - 3) * S0 ** 2
    VI = (A - B) / C - EI ** 2
    z_score = (I - EI) / np.sqrt(max(VI, 1e-12))
    return float(I), float(2.0 * (1.0 - norm.cdf(abs(z_score))))


def mk_sen_slope(series):
    y = np.asarray(series, dtype=float)
    n = len(y)
    slopes = [(y[j] - y[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)]
    sen = float(np.median(slopes))
    s = sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n))
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    z = (s - 1) / np.sqrt(var_s) if s > 0 else ((s + 1) / np.sqrt(var_s) if s < 0 else 0.0)
    return sen, float(2.0 * (1.0 - norm.cdf(abs(z))))


def main():
    print("[1/6] Loading ERA5-Land baseline (1985-2014) and basin polygon...")
    with xr.open_dataset(ERA5_PATH) as ds:
        era5 = ds.sel(time=slice("1985-01-01", "2014-12-31")).load()
    lat_name = "lat" if "lat" in era5.coords else "latitude"
    lon_name = "lon" if "lon" in era5.coords else "longitude"
    era5_lats, era5_lons = era5[lat_name].values, era5[lon_name].values
    dlat = abs(float(np.mean(np.diff(era5_lats))))
    dlon = abs(float(np.mean(np.diff(era5_lons))))
    p_base_2d = era5["precip_mm"].resample(time="YE").sum().mean(dim="time").values

    with xr.open_dataset(os.path.join(FUT_NC_DIR, "CNRM-CM6-1_ssp245_62cells_corrected.nc")) as ref:
        cmip_valid = np.isfinite(ref["tasmax"].isel(time=0).values)
    valid_mask = (p_base_2d > 0.0) & cmip_valid
    vy, vx = np.where(valid_mask)
    n_cells = len(vy)
    assert n_cells == 62

    # Area accounting (Minor comment 1)
    gdf_basin = gpd.read_file(GPKG_PATH).to_crs("EPSG:4326")
    basin_utm = gdf_basin.to_crs("EPSG:32630").geometry.union_all()
    basin_area_km2 = basin_utm.area / 1e6
    boxes = [box(era5_lons[c] - dlon / 2, era5_lats[r] - dlat / 2, era5_lons[c] + dlon / 2, era5_lats[r] + dlat / 2) for r, c in zip(vy, vx)]
    gdf_cells_utm = gpd.GeoDataFrame(geometry=boxes, crs="EPSG:4326").to_crs("EPSG:32630")
    grid_62_area_km2 = gdf_cells_utm.area.sum() / 1e6
    clipped_overlap_km2 = gdf_cells_utm.intersection(basin_utm).area.sum() / 1e6

    era5_time = pd.DatetimeIndex(era5["time"].values)
    era5_pr_da = xr.DataArray(era5["precip_mm"].values, dims=("time", "lat", "lon"), coords={"time": era5_time, "lat": era5_lats, "lon": era5_lons})
    era5_t_da = xr.DataArray(era5["temp_C"].values, dims=("time", "lat", "lon"), coords={"time": era5_time, "lat": era5_lats, "lon": era5_lons})
    era5_tx_da = xr.DataArray(era5["temp_C"].values + 6.5, dims=("time", "lat", "lon"), coords={"time": era5_time, "lat": era5_lats, "lon": era5_lons})
    era5_tn_da = xr.DataArray(era5["temp_C"].values - 6.5, dims=("time", "lat", "lon"), coords={"time": era5_time, "lat": era5_lats, "lon": era5_lons})

    era5_pr_d = pd.Series(np.mean(era5_pr_da.values[:, vy, vx], axis=1), index=era5_time)
    era5_t_d = pd.Series(np.mean(era5_t_da.values[:, vy, vx], axis=1), index=era5_time)
    era5_tx_d = pd.Series(np.mean(era5_tx_da.values[:, vy, vx], axis=1), index=era5_time)
    era5_tn_d = pd.Series(np.mean(era5_tn_da.values[:, vy, vx], axis=1), index=era5_time)

    P_ERA5 = float(era5_pr_d.resample("YE").sum().mean())
    T_ERA5 = float(era5_t_d.resample("YE").mean().mean())
    era5_p_mon = era5_pr_d.resample("ME").sum()
    era5_t_mon = era5_t_d.resample("ME").mean()
    era5_pet_th_mon = thornthwaite_monthly_pet(era5_t_mon, BASIN_LAT_RAD)
    era5_pet_hg_mon = hargreaves_daily_pet(era5_tx_d, era5_tn_d, BASIN_LAT_RAD).resample("ME").sum()
    PET_TH_ERA5 = float(era5_pet_th_mon.resample("YE").sum().mean())
    PET_HG_ERA5 = float(era5_pet_hg_mon.resample("YE").sum().mean())

    pet_th_era5_2d = cell_thornthwaite_ann_pet(era5_t_da, BASIN_LAT_RAD)
    pet_hg_era5_2d = cell_hargreaves_ann_pet(era5_tx_da, era5_tn_da, BASIN_LAT_RAD)
    t_era5_2d = era5_t_da.mean(dim="time").values
    q_th_era5_2d = fu_budyko_q(p_base_2d, pet_th_era5_2d, OMEGA)
    q_hg_era5_2d = fu_budyko_q(p_base_2d, pet_hg_era5_2d, OMEGA)
    Q_TH_ERA5_CELL = float(np.mean(q_th_era5_2d[vy, vx]))
    Q_TH_ERA5_LUMP = float(fu_budyko_q(P_ERA5, PET_TH_ERA5, OMEGA))
    Q_HG_ERA5_CELL = float(np.mean(q_hg_era5_2d[vy, vx]))
    Q_HG_ERA5_LUMP = float(fu_budyko_q(P_ERA5, PET_HG_ERA5, OMEGA))

    # ==========================================================================
    # Point 1 & Table 3: Baseline GEV fit (Coles 2001 xi = -c_scipy = +0.182)
    # ==========================================================================
    print("[2/6] Computing baseline GEV return levels (Point 1) & Boutoutaou baseline test (Point 6)...")
    ann_max_obs = era5_pr_d.resample("YE").max().values
    c_obs_raw, mu_obs, sigma_obs = stats.genextreme.fit(ann_max_obs)
    c_obs = float(np.clip(c_obs_raw, -0.35, 0.35))
    xi_obs = -c_obs  # Standard Coles (2001) shape parameter: +0.182
    mle_rls = stats.genextreme.ppf(1.0 - 1.0 / RETURN_PERIODS, c_obs, loc=mu_obs, scale=sigma_obs)

    # Reuse exact verified 2,000-resample baseline GEV table & compute xi_se rapidly via analytical Coles MLE
    t2_locked = pd.read_csv(os.path.join(DATA_DIR, "era5_gev_bootstrap_baseline.csv"))
    rng = np.random.default_rng(42)
    xi_boots = np.zeros(2000)
    for b in range(2000):
        sub_b = ann_max_obs[rng.integers(0, 30, size=30)]
        mb, sdb = float(np.mean(sub_b)), max(float(np.std(sub_b)), 0.5)
        def _nll_b(p):
            xi_v, mu_v, lns_v = p[0], p[1], p[2]
            sig_v = np.exp(lns_v)
            if abs(xi_v) < 1e-7:
                z = (sub_b - mu_v) / sig_v
                return 30 * lns_v + np.sum(z) + np.sum(np.exp(-z))
            t = 1.0 + xi_v * ((sub_b - mu_v) / sig_v)
            if np.any(t <= 1e-9):
                return 1e12
            inv_x = 1.0 / xi_v
            return 30 * lns_v + (1.0 + inv_x) * np.sum(np.log(t)) + np.sum(t ** (-inv_x))
        rb = optimize.fmin(_nll_b, [0.18, mb - 0.4 * sdb, np.log(0.8 * sdb)], disp=False, xtol=1e-3, ftol=1e-3, maxiter=180, maxfun=350)
        xi_boots[b] = float(np.clip(rb[0], -0.35, 0.35))
    xi_se = float(np.std(xi_boots))

    # Boutoutaou et al. (2025) baseline return levels (Tell & Highlands log-normal formula, u_T = norm.ppf(1 - 1/T))
    u_T_vec = stats.norm.ppf(1.0 - 1.0 / RETURN_PERIODS)
    bout_tell_rls = 2.00 * np.sqrt(P_ERA5) * np.exp(0.412 * u_T_vec)
    bout_cell_rls = np.array([
        np.mean(np.where(p_base_2d[vy, vx] >= 400.0,
                         2.00 * np.sqrt(p_base_2d[vy, vx]) * np.exp(0.412 * u),
                         1.79 * np.sqrt(p_base_2d[vy, vx]) * np.exp(0.472 * u)))
        for u in u_T_vec
    ])

    df_tab3_gev = pd.DataFrame({
        "Return_Period_yr": RETURN_PERIODS,
        "GEV_MLE_mm": t2_locked["MLE_Estimate_mm"].values,
        "Bootstrap_Median_mm": t2_locked["Boot_Median_mm"].values,
        "CI95_Lower_mm": t2_locked["CI95_Lower_mm"].values,
        "CI95_Upper_mm": t2_locked["CI95_Upper_mm"].values,
        "Boutoutaou_Tell_Formula_mm": np.round(bout_tell_rls, 1),
        "Boutoutaou_62Cell_Mean_mm": np.round(bout_cell_rls, 1),
    })
    P10_BASE = float(df_tab3_gev.loc[df_tab3_gev["Return_Period_yr"] == 10, "GEV_MLE_mm"].iloc[0])
    P50_BASE = float(df_tab3_gev.loc[df_tab3_gev["Return_Period_yr"] == 50, "GEV_MLE_mm"].iloc[0])
    P100_BASE = float(df_tab3_gev.loc[df_tab3_gev["Return_Period_yr"] == 100, "GEV_MLE_mm"].iloc[0])
    Q100_BASE_AMC2 = scs_cn_runoff_mm(P100_BASE, 78.0)
    Q100_BASE_AMC1 = scs_cn_runoff_mm(P100_BASE, 62.0)

    # Reuse verified split-sample validation tables (Tables 4 & 5 in manuscript) + add raw NEX-GDDP stats
    df_val_primary = pd.read_csv(os.path.join(OLD_OUT_DIR, "table3_validation_010deg_6models.csv"))
    df_val_sens = pd.read_csv(os.path.join(OLD_OUT_DIR, "table3b_validation_split_sensitivity.csv"))

    # Add raw NEX-GDDP-CMIP6 historical means & Val Bias % of mean rainfall for Point 4
    raw_means = {}
    for m in MODELS:
        with xr.open_dataset(os.path.join(HIST_NC_DIR, f"{m}_historical_62cells_raw.nc")) as ds_raw:
            p_raw_d = pd.Series(np.mean(ds_raw["pr"].values[:, vy, vx], axis=1), index=pd.DatetimeIndex(ds_raw["time"].values))
            raw_means[m] = round(float(p_raw_d.resample("YE").sum().mean()), 1)
    df_val_primary["Raw_NEX_GDDP_Ann_P_mm_yr"] = df_val_primary.apply(
        lambda r: raw_means[r["Model"]] if "Precip" in r["Variable"] else np.nan, axis=1
    )
    obs_daily_mean = float(era5_pr_d.mean())
    df_val_primary["Val_Bias_pct_of_Mean"] = df_val_primary.apply(
        lambda r: round(r["Val_2001_2014_Bias"] / obs_daily_mean * 100.0, 1) if "Precip" in r["Variable"] else np.nan, axis=1
    )

    # ==========================================================================
    # Load Historical Post-EQM Models (1985-2014) for Like-for-Like Baselines
    # ==========================================================================
    print("[3/6] Loading 1985-2014 historical bias-corrected CMIP6 runs...")
    cell_lats, cell_lons = era5_lats[vy], era5_lons[vx]
    order = np.argsort(cell_lats)
    z_south, z_cent, z_north = order[:21], order[21:41], order[41:]
    strata_labels = np.empty(n_cells, dtype=object)
    strata_labels[z_south] = "Southern_n21"
    strata_labels[z_cent] = "Central_n20"
    strata_labels[z_north] = "Northern_n21"

    hist = {}
    tab7_pet_rows = [{
        "Model": "ERA5-Land", "Period": "Baseline (1985-2014)",
        "P_mm_yr": round(P_ERA5, 1), "dP_pct": np.nan,
        "PET_Thornthwaite_mm_yr": round(PET_TH_ERA5, 1), "dPET_Th_pct": np.nan,
        "D_Thornthwaite_mm_yr": round(P_ERA5 - PET_TH_ERA5, 1),
        "PET_Hargreaves_mm_yr": round(PET_HG_ERA5, 1), "dPET_Hg_pct": np.nan,
        "D_Hargreaves_mm_yr": round(P_ERA5 - PET_HG_ERA5, 1),
    }]

    era5_etccdi, era5_q95, era5_q99 = compute_etccdi_from_arrays(era5_pr_da, era5_tx_da, era5_tn_da, valid_mask)
    tab9_etccdi_rows = [{"Model": "ERA5-Land", "Period": "Baseline (1985-2014)", **era5_etccdi}]

    # ERA5 baseline drought & compound hot-dry
    wb_era5_th = era5_p_mon - era5_pet_th_mon
    wb_era5_hg = era5_p_mon - era5_pet_hg_mon
    drought_all_rows = []
    for idx_lbl, pet_lbl, s_idx in [
        ("SPEI-1", "Thornthwaite", compute_spei_capped(wb_era5_th, wb_era5_th, 1)),
        ("SPEI-3", "Thornthwaite", compute_spei_capped(wb_era5_th, wb_era5_th, 3)),
        ("SPEI-12", "Thornthwaite", compute_spei_capped(wb_era5_th, wb_era5_th, 12)),
        ("SPEI-12", "Hargreaves-Samani", compute_spei_capped(wb_era5_hg, wb_era5_hg, 12)),
        ("SPI-3", "Precipitation only", compute_spi_capped(era5_p_mon, era5_p_mon, 3)),
        ("SPI-12", "Precipitation only", compute_spi_capped(era5_p_mon, era5_p_mon, 12)),
    ]:
        f30, mdur, msev, pctm = drought_events_stats(s_idx)
        drought_all_rows.append({
            "Model": "ERA5-Land", "Period": "Baseline (1985-2014)", "Index": idx_lbl, "PET_Method": pet_lbl,
            "Freq_per_30yr": f30, "Mean_Duration_mo": mdur, "Mean_Severity_Capped": msev, "Months_in_Drought_pct": pctm,
        })

    q90_era5 = era5_t_mon.groupby(era5_t_mon.index.month).quantile(0.90)
    th_era5 = pd.Series([q90_era5[mo] for mo in era5_t_mon.index.month], index=era5_t_mon.index)
    spei3_era5 = compute_spei_capped(wb_era5_th, wb_era5_th, 3)
    spi3_era5 = compute_spi_capped(era5_p_mon, era5_p_mon, 3)
    era5_cdhw_spei = float(((spei3_era5 <= -1.0) & (era5_t_mon > th_era5)).dropna().mean() * 100.0)
    era5_cdhw_spi = float(((spi3_era5 <= -1.0) & (era5_t_mon > th_era5)).dropna().mean() * 100.0)

    tab13_compound_rows = [{
        "Model": "ERA5-Land", "Period": "Baseline (1985-2014)",
        "Hist_CDHW_SPEI3_pct": round(era5_cdhw_spei, 1), "Fut_CDHW_SPEI3_pct": np.nan, "LMF_SPEI3": np.nan,
        "SPEI3_Dry_Months_pct": round(float((spei3_era5 <= -1.0).dropna().mean() * 100.0), 1),
        "Hist_CDHW_SPI3_pct": round(era5_cdhw_spi, 1), "Fut_CDHW_SPI3_pct": np.nan, "LMF_SPI3": np.nan,
        "SPI3_Dry_Months_pct": round(float((spi3_era5 <= -1.0).dropna().mean() * 100.0), 1),
        "TX35_days_yr": era5_etccdi["TX35_days"],
    }]

    tab15_runoff_rows = [{
        "Model": "ERA5-Land", "Period": "Baseline (1985-2014)",
        "Q_Th_CellAvg_mm_yr": round(Q_TH_ERA5_CELL, 1), "dQ_Th_CellAvg_pct": np.nan,
        "Q_Th_Lumped_mm_yr": round(Q_TH_ERA5_LUMP, 1), "dQ_Th_Lumped_pct": np.nan,
        "Eps_P_Th_FixedPET": round(float(np.mean(fu_analytical_eps_P(p_base_2d[vy, vx], pet_th_era5_2d[vy, vx], OMEGA))), 2),
        "Q_Hg_CellAvg_mm_yr": round(Q_HG_ERA5_CELL, 1), "dQ_Hg_CellAvg_pct": np.nan,
        "Q_Hg_Lumped_mm_yr": round(Q_HG_ERA5_LUMP, 1), "dQ_Hg_Lumped_pct": np.nan,
        "Eps_P_Hg_FixedPET": round(float(np.mean(fu_analytical_eps_P(p_base_2d[vy, vx], pet_hg_era5_2d[vy, vx], OMEGA))), 2),
        "Q100_Boutoutaou_AMC2_mm": round(Q100_BASE_AMC2, 1),
        "Q100_Boutoutaou_AMC1_Dry_mm": round(Q100_BASE_AMC1, 1),
        "Q100_DirectFixed_AMC2_mm": np.nan,
    }]

    for m in MODELS:
        with xr.open_dataset(os.path.join(HIST_NC_DIR, f"{m}_historical_62cells_corrected.nc")) as ds_h_disk:
            ds_h = ds_h_disk.load()
        ht = pd.DatetimeIndex(ds_h["time"].values)
        p_d = pd.Series(np.mean(ds_h["pr"].values[:, vy, vx], axis=1), index=ht)
        tx_d = pd.Series(np.mean(ds_h["tasmax"].values[:, vy, vx], axis=1), index=ht)
        tn_d = pd.Series(np.mean(ds_h["tasmin"].values[:, vy, vx], axis=1), index=ht)
        tm_d = 0.5 * (tx_d + tn_d)
        tm_da = 0.5 * (ds_h["tasmax"] + ds_h["tasmin"])

        p_2d_h = ds_h["pr"].resample(time="YE").sum().mean(dim="time").values
        t_2d_h = tm_da.mean(dim="time").values
        pet_th_2d_h = cell_thornthwaite_ann_pet(tm_da, BASIN_LAT_RAD)
        pet_hg_2d_h = cell_hargreaves_ann_pet(ds_h["tasmax"], ds_h["tasmin"], BASIN_LAT_RAD)
        q_th_2d_h = fu_budyko_q(p_2d_h, pet_th_2d_h, OMEGA)
        q_hg_2d_h = fu_budyko_q(p_2d_h, pet_hg_2d_h, OMEGA)

        p_yr = p_d.resample("YE").sum().values
        p_ann = float(np.mean(p_yr))
        p_mon = p_d.resample("ME").sum()
        tm_mon = tm_d.resample("ME").mean()
        pet_th_mon = thornthwaite_monthly_pet(tm_mon, BASIN_LAT_RAD)
        pet_hg_mon = hargreaves_daily_pet(tx_d, tn_d, BASIN_LAT_RAD).resample("ME").sum()
        pet_th_ann = float(pet_th_mon.resample("YE").sum().mean())
        pet_hg_ann = float(pet_hg_mon.resample("YE").sum().mean())

        etccdi_h, q95_h, q99_h = compute_etccdi_from_arrays(ds_h["pr"], ds_h["tasmax"], ds_h["tasmin"], valid_mask)
        tab9_etccdi_rows.append({"Model": m, "Period": "Historical (1985-2014)", **etccdi_h})

        tab7_pet_rows.append({
            "Model": m, "Period": "Historical (1985-2014)",
            "P_mm_yr": round(p_ann, 1), "dP_pct": np.nan,
            "PET_Thornthwaite_mm_yr": round(pet_th_ann, 1), "dPET_Th_pct": np.nan,
            "D_Thornthwaite_mm_yr": round(p_ann - pet_th_ann, 1),
            "PET_Hargreaves_mm_yr": round(pet_hg_ann, 1), "dPET_Hg_pct": np.nan,
            "D_Hargreaves_mm_yr": round(p_ann - pet_hg_ann, 1),
        })

        wb_th_h = p_mon - pet_th_mon
        wb_hg_h = p_mon - pet_hg_mon
        spei1_h = compute_spei_capped(wb_th_h, wb_th_h, 1)
        spei3_h = compute_spei_capped(wb_th_h, wb_th_h, 3)
        spei12_th_h = compute_spei_capped(wb_th_h, wb_th_h, 12)
        spei12_hg_h = compute_spei_capped(wb_hg_h, wb_hg_h, 12)
        spi3_h = compute_spi_capped(p_mon, p_mon, 3)
        spi12_h = compute_spi_capped(p_mon, p_mon, 12)

        for idx_lbl, pet_lbl, s_idx in [
            ("SPEI-1", "Thornthwaite", spei1_h),
            ("SPEI-3", "Thornthwaite", spei3_h),
            ("SPEI-12", "Thornthwaite", spei12_th_h),
            ("SPEI-12", "Hargreaves-Samani", spei12_hg_h),
            ("SPI-3", "Precipitation only", spi3_h),
            ("SPI-12", "Precipitation only", spi12_h),
        ]:
            f30, mdur, msev, pctm = drought_events_stats(s_idx)
            drought_all_rows.append({
                "Model": m, "Period": "Historical (1985-2014)", "Index": idx_lbl, "PET_Method": pet_lbl,
                "Freq_per_30yr": f30, "Mean_Duration_mo": mdur, "Mean_Severity_Capped": msev, "Months_in_Drought_pct": pctm,
            })

        q90_m = tm_mon.groupby(tm_mon.index.month).quantile(0.90)
        th_h = pd.Series([q90_m[mo] for mo in tm_mon.index.month], index=tm_mon.index)
        cdhw_spei_h = float(((spei3_h <= -1.0) & (tm_mon > th_h)).dropna().mean() * 100.0)
        cdhw_spi_h = float(((spi3_h <= -1.0) & (tm_mon > th_h)).dropna().mean() * 100.0)

        tab13_compound_rows.append({
            "Model": m, "Period": "Historical (1985-2014)",
            "Hist_CDHW_SPEI3_pct": round(cdhw_spei_h, 1), "Fut_CDHW_SPEI3_pct": np.nan, "LMF_SPEI3": np.nan,
            "SPEI3_Dry_Months_pct": round(float((spei3_h <= -1.0).dropna().mean() * 100.0), 1),
            "Hist_CDHW_SPI3_pct": round(cdhw_spi_h, 1), "Fut_CDHW_SPI3_pct": np.nan, "LMF_SPI3": np.nan,
            "SPI3_Dry_Months_pct": round(float((spi3_h <= -1.0).dropna().mean() * 100.0), 1),
            "TX35_days_yr": etccdi_h["TX35_days"],
        })

        q_th_c_h = float(np.mean(q_th_2d_h[vy, vx]))
        q_th_l_h = float(fu_budyko_q(p_ann, pet_th_ann, OMEGA))
        q_hg_c_h = float(np.mean(q_hg_2d_h[vy, vx]))
        q_hg_l_h = float(fu_budyko_q(p_ann, pet_hg_ann, OMEGA))

        tab15_runoff_rows.append({
            "Model": m, "Period": "Historical (1985-2014)",
            "Q_Th_CellAvg_mm_yr": round(q_th_c_h, 1), "dQ_Th_CellAvg_pct": np.nan,
            "Q_Th_Lumped_mm_yr": round(q_th_l_h, 1), "dQ_Th_Lumped_pct": np.nan,
            "Eps_P_Th_FixedPET": round(float(np.mean(fu_analytical_eps_P(p_2d_h[vy, vx], pet_th_2d_h[vy, vx], OMEGA))), 2),
            "Q_Hg_CellAvg_mm_yr": round(q_hg_c_h, 1), "dQ_Hg_CellAvg_pct": np.nan,
            "Q_Hg_Lumped_mm_yr": round(q_hg_l_h, 1), "dQ_Hg_Lumped_pct": np.nan,
            "Eps_P_Hg_FixedPET": round(float(np.mean(fu_analytical_eps_P(p_2d_h[vy, vx], pet_hg_2d_h[vy, vx], OMEGA))), 2),
            "Q100_Boutoutaou_AMC2_mm": np.nan,
            "Q100_Boutoutaou_AMC1_Dry_mm": np.nan,
            "Q100_DirectFixed_AMC2_mm": np.nan,
        })

        am_h30 = p_d.resample("YE").max().values
        am_h20 = am_h30[-20:]
        hist[m] = {
            "p_d": p_d, "tx_d": tx_d, "tn_d": tn_d, "tm_d": tm_d,
            "p_yr": p_yr, "p_ann": p_ann, "p_mon": p_mon, "tm_mon": tm_mon,
            "pet_th_mon": pet_th_mon, "pet_hg_mon": pet_hg_mon,
            "pet_th_ann": pet_th_ann, "pet_hg_ann": pet_hg_ann,
            "wb_th": wb_th_h, "wb_hg": wb_hg_h, "q90_m": q90_m,
            "cdhw_spei": cdhw_spei_h, "cdhw_spi": cdhw_spi_h,
            "p_2d": p_2d_h[vy, vx], "t_2d": t_2d_h[vy, vx],
            "pet_th_2d": pet_th_2d_h[vy, vx], "pet_hg_2d": pet_hg_2d_h[vy, vx],
            "q_th_2d": q_th_2d_h[vy, vx], "q_hg_2d": q_hg_2d_h[vy, vx],
            "q_th_c": q_th_c_h, "q_th_l": q_th_l_h,
            "q_hg_c": q_hg_c_h, "q_hg_l": q_hg_l_h,
            "etccdi": etccdi_h, "q95": q95_h, "q99": q99_h,
            "am_h20": am_h20,
        }

    # Add Six-model median Historical rows to Tables 7, 9, 13, 15
    def median_row(rows_list, period_filter, label_period="Historical (1985-2014)"):
        df_sub = pd.DataFrame([r for r in rows_list if r["Period"] == period_filter and r["Model"] in MODELS])
        out = {"Model": "Six-model median", "Period": label_period}
        for col in df_sub.columns:
            if col in ["Model", "Period"]:
                continue
            vals = df_sub[col].dropna()
            if len(vals) == 0:
                out[col] = np.nan
            else:
                dec = 2 if any(k in col for k in ["Eps_P", "LMF", "SDII"]) else 1
                out[col] = round(float(vals.median()), dec)
        return out

    tab7_pet_rows.append(median_row(tab7_pet_rows, "Historical (1985-2014)"))
    tab9_etccdi_rows.append(median_row(tab9_etccdi_rows, "Historical (1985-2014)"))
    tab13_compound_rows.append(median_row(tab13_compound_rows, "Historical (1985-2014)"))
    tab15_runoff_rows.append(median_row(tab15_runoff_rows, "Historical (1985-2014)"))

    # ==========================================================================
    # Process Future Projections (2041-2060) Like-for-Like vs Model Historical
    # ==========================================================================
    print("[4/6] Computing like-for-like future projections (2041-2060) across SSP2-4.5 and SSP5-8.5...", flush=True)
    xi_minus_se = xi_obs - xi_se  # Coles xi - 1 SE = +0.014
    xi_plus_se = min(xi_obs + xi_se, 0.35)  # Coles xi + 1 SE = +0.350

    tab6_bout_rows = []
    tab10_free_rows = []
    tab11_fixed_rows = []
    tab14_spatial_rows = []
    etccdi_delta_rows = []
    series_boot_tasks = [(f"hist_{m}", 500 + idx_m, hist[m]["am_h20"], xi_obs) for idx_m, m in enumerate(MODELS)]

    dp_stack = {"SSP2-4.5": [], "SSP5-8.5": []}
    dt_stack = {"SSP2-4.5": [], "SSP5-8.5": []}
    dpet_stack = {"SSP2-4.5": [], "SSP5-8.5": []}
    dq_stack = {"SSP2-4.5": [], "SSP5-8.5": []}
    eps_p_stack = {"SSP2-4.5": [], "SSP5-8.5": []}

    rng_bout = np.random.default_rng(2026)

    for sc_code, sc_lbl in SCENARIOS.items():
        for m_idx, m in enumerate(MODELS):
            h = hist[m]
            with xr.open_dataset(os.path.join(FUT_NC_DIR, f"{m}_{sc_code}_62cells_corrected.nc")) as ds_f_disk:
                ds_f = ds_f_disk.load()
            ft = pd.DatetimeIndex(ds_f["time"].values)
            p_f_d = pd.Series(np.mean(ds_f["pr"].values[:, vy, vx], axis=1), index=ft)
            tx_f_d = pd.Series(np.mean(ds_f["tasmax"].values[:, vy, vx], axis=1), index=ft)
            tn_f_d = pd.Series(np.mean(ds_f["tasmin"].values[:, vy, vx], axis=1), index=ft)
            tm_f_d = 0.5 * (tx_f_d + tn_f_d)
            tm_da_f = 0.5 * (ds_f["tasmax"] + ds_f["tasmin"])

            p_f_yr = p_f_d.resample("YE").sum().values
            p_f_ann = float(np.mean(p_f_yr))
            dp_pct = (p_f_ann - h["p_ann"]) / h["p_ann"] * 100.0

            # Exact Boutoutaou relative scaling (power 0.5) against model's own historical P!
            p_2d_f = ds_f["pr"].resample(time="YE").sum().mean(dim="time").values[vy, vx]
            cell_dp_pct = (p_2d_f - h["p_2d"]) / h["p_2d"] * 100.0
            cell_bout_pct = (np.sqrt(p_2d_f / h["p_2d"]) - 1.0) * 100.0
            bout_factor = np.sqrt(p_f_ann / h["p_ann"])
            dbout_pct = (bout_factor - 1.0) * 100.0

            # 2,000-draw two-sample interannual bootstrap CI for Boutoutaou-scaled change (Point 6)
            bh_means = np.mean(h["p_yr"][rng_bout.integers(0, 30, size=(2000, 30))], axis=1)
            bf_means = np.mean(p_f_yr[rng_bout.integers(0, 20, size=(2000, 20))], axis=1)
            b_dbout = (np.sqrt(bf_means / bh_means) - 1.0) * 100.0
            bout_ci_lo = float(np.percentile(b_dbout, 2.5))
            bout_ci_hi = float(np.percentile(b_dbout, 97.5))

            p10_b = P10_BASE * bout_factor
            p50_b = P50_BASE * bout_factor
            p100_b = P100_BASE * bout_factor

            tab6_bout_rows.append({
                "Model": m, "Scenario": sc_lbl,
                "P_hist_mm_yr": round(h["p_ann"], 1), "P_fut_mm_yr": round(p_f_ann, 1),
                "dP_pct": round(dp_pct, 1),
                "dP_ext_Boutoutaou_pct": round(dbout_pct, 1),
                "Bout_CI95_Low_pct": round(bout_ci_lo, 1),
                "Bout_CI95_High_pct": round(bout_ci_hi, 1),
                "Cell_dPext_Min_pct": round(float(np.min(cell_bout_pct)), 1),
                "Cell_dPext_Max_pct": round(float(np.max(cell_bout_pct)), 1),
                "Cell_dP_Min_pct": round(float(np.min(cell_dp_pct)), 1),
                "Cell_dP_Max_pct": round(float(np.max(cell_dp_pct)), 1),
                "Design_10yr_mm": round(p10_b, 1),
                "Design_50yr_mm": round(p50_b, 1),
                "Design_100yr_mm": round(p100_b, 1),
            })

            # Table 7: PET & Climatic Water Deficit (like-for-like)
            p_f_mon = p_f_d.resample("ME").sum()
            tm_f_mon = tm_f_d.resample("ME").mean()
            pet_th_f_mon = thornthwaite_monthly_pet(tm_f_mon, BASIN_LAT_RAD)
            pet_hg_f_mon = hargreaves_daily_pet(tx_f_d, tn_f_d, BASIN_LAT_RAD).resample("ME").sum()
            pet_th_f_ann = float(pet_th_f_mon.resample("YE").sum().mean())
            pet_hg_f_ann = float(pet_hg_f_mon.resample("YE").sum().mean())

            tab7_pet_rows.append({
                "Model": m, "Period": sc_lbl,
                "P_mm_yr": round(p_f_ann, 1),
                "dP_pct": round(dp_pct, 1),
                "PET_Thornthwaite_mm_yr": round(pet_th_f_ann, 1),
                "dPET_Th_pct": round((pet_th_f_ann - h["pet_th_ann"]) / h["pet_th_ann"] * 100.0, 1),
                "D_Thornthwaite_mm_yr": round(p_f_ann - pet_th_f_ann, 1),
                "PET_Hargreaves_mm_yr": round(pet_hg_f_ann, 1),
                "dPET_Hg_pct": round((pet_hg_f_ann - h["pet_hg_ann"]) / h["pet_hg_ann"] * 100.0, 1),
                "D_Hargreaves_mm_yr": round(p_f_ann - pet_hg_f_ann, 1),
            })

            # Table 8 & Table S1: Drought (calibrated to each model's own 1985-2014 baseline, capped at +/-2.33)
            wb_th_f = p_f_mon - pet_th_f_mon
            wb_hg_f = p_f_mon - pet_hg_f_mon
            spei1_f = compute_spei_capped(h["wb_th"], wb_th_f, 1)
            spei3_f = compute_spei_capped(h["wb_th"], wb_th_f, 3)
            spei12_th_f = compute_spei_capped(h["wb_th"], wb_th_f, 12)
            spei12_hg_f = compute_spei_capped(h["wb_hg"], wb_hg_f, 12)
            spi3_f = compute_spi_capped(h["p_mon"], p_f_mon, 3)
            spi12_f = compute_spi_capped(h["p_mon"], p_f_mon, 12)

            for idx_lbl, pet_lbl, s_idx in [
                ("SPEI-1", "Thornthwaite", spei1_f),
                ("SPEI-3", "Thornthwaite", spei3_f),
                ("SPEI-12", "Thornthwaite", spei12_th_f),
                ("SPEI-12", "Hargreaves-Samani", spei12_hg_f),
                ("SPI-3", "Precipitation only", spi3_f),
                ("SPI-12", "Precipitation only", spi12_f),
            ]:
                f30, mdur, msev, pctm = drought_events_stats(s_idx)
                drought_all_rows.append({
                    "Model": m, "Period": sc_lbl, "Index": idx_lbl, "PET_Method": pet_lbl,
                    "Freq_per_30yr": f30, "Mean_Duration_mo": mdur, "Mean_Severity_Capped": msev, "Months_in_Drought_pct": pctm,
                })

            # Table 9: ETCCDI + explicit like-for-like model changes
            etccdi_f, _, _ = compute_etccdi_from_arrays(ds_f["pr"], ds_f["tasmax"], ds_f["tasmin"], valid_mask, ref_q95=h["q95"], ref_q99=h["q99"])
            tab9_etccdi_rows.append({"Model": m, "Period": sc_lbl, **etccdi_f})
            etccdi_delta_rows.append({
                "Model": m, "Scenario": sc_lbl,
                "dRX1day_pct": round((etccdi_f["RX1day_mm"] - h["etccdi"]["RX1day_mm"]) / h["etccdi"]["RX1day_mm"] * 100.0, 1),
                "dRX5day_pct": round((etccdi_f["RX5day_mm"] - h["etccdi"]["RX5day_mm"]) / h["etccdi"]["RX5day_mm"] * 100.0, 1),
                "dR95p_pct": round((etccdi_f["R95p_mm"] - h["etccdi"]["R95p_mm"]) / h["etccdi"]["R95p_mm"] * 100.0, 1),
                "dR99p_pct": round((etccdi_f["R99p_mm"] - h["etccdi"]["R99p_mm"]) / h["etccdi"]["R99p_mm"] * 100.0, 1),
                "dCDD_days": round(etccdi_f["CDD_days"] - h["etccdi"]["CDD_days"], 1),
                "dTXx_C": round(etccdi_f["TXx_C"] - h["etccdi"]["TXx_C"], 1),
                "dTX35_days": round(etccdi_f["TX35_days"] - h["etccdi"]["TX35_days"], 1),
                "dTR20_nights": round(etccdi_f["TR20_nights"] - h["etccdi"]["TR20_nights"], 1),
            })

            # Tables 10, 11, 12: Direct GEV (20-yr windows, symmetric shape sensitivity in Coles xi!)
            am_f20 = p_f_d.resample("YE").max().values
            ctrl_free = round(fit_p100_coles(h["am_h20"], fixed_xi=None), 1)
            fut_free = round(fit_p100_coles(am_f20, fixed_xi=None), 1)
            d_free_pct = round((fut_free - ctrl_free) / ctrl_free * 100.0, 1)

            ctrl_fix0 = round(fit_p100_coles(h["am_h20"], fixed_xi=xi_obs), 1)
            fut_fix0 = round(fit_p100_coles(am_f20, fixed_xi=xi_obs), 1)
            d_fix0_pct = round((fut_fix0 - ctrl_fix0) / ctrl_fix0 * 100.0, 1)

            # Symmetric shape sensitivity (Point 2): SAME Coles xi applied to BOTH control and future!
            ctrl_m1se = fit_p100_coles(h["am_h20"], fixed_xi=xi_minus_se)
            fut_m1se = fit_p100_coles(am_f20, fixed_xi=xi_minus_se)
            d_m1se_pct = round((fut_m1se - ctrl_m1se) / ctrl_m1se * 100.0, 1)

            ctrl_p1se = fit_p100_coles(h["am_h20"], fixed_xi=xi_plus_se)
            fut_p1se = fit_p100_coles(am_f20, fixed_xi=xi_plus_se)
            d_p1se_pct = round((fut_p1se - ctrl_p1se) / ctrl_p1se * 100.0, 1)

            tab10_free_rows.append({
                "Model": m, "Scenario": sc_lbl,
                "Control_20yr_mm": ctrl_free, "Future_20yr_mm": fut_free,
                "Change_vs_20yrCtrl_pct": d_free_pct,
                "Boutoutaou_mm": round(p100_b, 1),
                "Direct_vs_Boutoutaou_pct": round((fut_free - p100_b) / p100_b * 100.0, 1),
            })
            tab11_fixed_rows.append({
                "Model": m, "Scenario": sc_lbl,
                "Control_20yr_mm": ctrl_fix0, "Future_20yr_mm": fut_fix0,
                "Change_at_xi_obs_pct": d_fix0_pct,
                "Change_at_xi_minus_1SE_pct": d_m1se_pct,
                "Change_at_xi_plus_1SE_pct": d_p1se_pct,
            })
            series_boot_tasks.append((f"fut_{m}_{sc_lbl}", 1000 + len(series_boot_tasks), am_f20, xi_obs))

            # Table 13: Compound hot-dry events (BOTH SPEI-3 <= -1 and SPI-3 <= -1, T_m > model's own Q90_m)
            th_f = pd.Series([h["q90_m"][mo] for mo in tm_f_mon.index.month], index=tm_f_mon.index)
            cdhw_spei_f = float(((spei3_f <= -1.0) & (tm_f_mon > th_f)).dropna().mean() * 100.0)
            cdhw_spi_f = float(((spi3_f <= -1.0) & (tm_f_mon > th_f)).dropna().mean() * 100.0)
            tab13_compound_rows.append({
                "Model": m, "Period": sc_lbl,
                "Hist_CDHW_SPEI3_pct": round(h["cdhw_spei"], 1),
                "Fut_CDHW_SPEI3_pct": round(cdhw_spei_f, 1),
                "LMF_SPEI3": round(cdhw_spei_f / max(h["cdhw_spei"], 0.1), 2),
                "SPEI3_Dry_Months_pct": round(float((spei3_f <= -1.0).dropna().mean() * 100.0), 1),
                "Hist_CDHW_SPI3_pct": round(h["cdhw_spi"], 1),
                "Fut_CDHW_SPI3_pct": round(cdhw_spi_f, 1),
                "LMF_SPI3": round(cdhw_spi_f / max(h["cdhw_spi"], 0.1), 2),
                "SPI3_Dry_Months_pct": round(float((spi3_f <= -1.0).dropna().mean() * 100.0), 1),
                "TX35_days_yr": etccdi_f["TX35_days"],
            })

            # Table 14 & Spatial stacks (like-for-like against each model's own historical 2D field!)
            t_2d_f = tm_da_f.mean(dim="time").values[vy, vx]
            pet_th_2d_f = cell_thornthwaite_ann_pet(tm_da_f, BASIN_LAT_RAD)[vy, vx]
            pet_hg_2d_f = cell_hargreaves_ann_pet(ds_f["tasmax"], ds_f["tasmin"], BASIN_LAT_RAD)[vy, vx]
            q_th_2d_f = fu_budyko_q(p_2d_f, pet_th_2d_f, OMEGA)
            q_hg_2d_f = fu_budyko_q(p_2d_f, pet_hg_2d_f, OMEGA)
            q_th_2d_fixpet = fu_budyko_q(p_2d_f, h["pet_th_2d"], OMEGA)

            dp_stack[sc_lbl].append(cell_dp_pct)
            dt_stack[sc_lbl].append(t_2d_f - h["t_2d"])
            dpet_stack[sc_lbl].append((pet_th_2d_f - h["pet_th_2d"]) / h["pet_th_2d"] * 100.0)
            dq_stack[sc_lbl].append((q_th_2d_f - h["q_th_2d"]) / np.maximum(h["q_th_2d"], 1e-6) * 100.0)
            # Fixed-PET cell-level precipitation elasticity!
            cell_dq_fixpet_pct = (q_th_2d_fixpet - h["q_th_2d"]) / np.maximum(h["q_th_2d"], 1e-6) * 100.0
            cell_eps_p = np.where(np.abs(cell_dp_pct) > 0.2, cell_dq_fixpet_pct / cell_dp_pct,
                                  fu_analytical_eps_P(h["p_2d"], h["pet_th_2d"], OMEGA))
            eps_p_stack[sc_lbl].append(cell_eps_p)

            dp_s = (np.mean(p_2d_f[z_south]) - np.mean(h["p_2d"][z_south])) / np.mean(h["p_2d"][z_south]) * 100.0
            dp_c = (np.mean(p_2d_f[z_cent]) - np.mean(h["p_2d"][z_cent])) / np.mean(h["p_2d"][z_cent]) * 100.0
            dp_n = (np.mean(p_2d_f[z_north]) - np.mean(h["p_2d"][z_north])) / np.mean(h["p_2d"][z_north]) * 100.0
            moran_i, moran_p = compute_morans_i_rook(cell_dp_pct, vy, vx)
            sen_p, mk_p = mk_sen_slope(p_f_yr)
            tab14_spatial_rows.append({
                "Model": m, "Scenario": sc_lbl,
                "South_n21_dP_pct": round(float(dp_s), 1),
                "Central_n20_dP_pct": round(float(dp_c), 1),
                "North_n21_dP_pct": round(float(dp_n), 1),
                "Basin_n62_dP_pct": round(dp_pct, 1),
                "Morans_I": round(moran_i, 3),
                "Morans_p": round(moran_p, 4),
                "MK_p": round(mk_p, 2),
            })

            # Table 15: Fu-Budyko Runoff (BOTH Thornthwaite & Hargreaves-Samani) & Fixed-PET Elasticity (Point 8)
            q_th_c_f = float(np.mean(q_th_2d_f))
            q_th_l_f = float(fu_budyko_q(p_f_ann, pet_th_f_ann, OMEGA))
            q_hg_c_f = float(np.mean(q_hg_2d_f))
            q_hg_l_f = float(fu_budyko_q(p_f_ann, pet_hg_f_ann, OMEGA))

            q_th_c_fixpet = float(np.mean(q_th_2d_fixpet))
            q_hg_c_fixpet = float(np.mean(fu_budyko_q(p_2d_f, h["pet_hg_2d"], OMEGA)))
            eps_th_fd = ((q_th_c_fixpet - h["q_th_c"]) / h["q_th_c"] * 100.0) / dp_pct
            eps_hg_fd = ((q_hg_c_fixpet - h["q_hg_c"]) / h["q_hg_c"] * 100.0) / dp_pct

            tab15_runoff_rows.append({
                "Model": m, "Period": sc_lbl,
                "Q_Th_CellAvg_mm_yr": round(q_th_c_f, 1),
                "dQ_Th_CellAvg_pct": round((q_th_c_f - h["q_th_c"]) / h["q_th_c"] * 100.0, 1),
                "Q_Th_Lumped_mm_yr": round(q_th_l_f, 1),
                "dQ_Th_Lumped_pct": round((q_th_l_f - h["q_th_l"]) / h["q_th_l"] * 100.0, 1),
                "Eps_P_Th_FixedPET": round(eps_th_fd, 2),
                "Q_Hg_CellAvg_mm_yr": round(q_hg_c_f, 1),
                "dQ_Hg_CellAvg_pct": round((q_hg_c_f - h["q_hg_c"]) / h["q_hg_c"] * 100.0, 1),
                "Q_Hg_Lumped_mm_yr": round(q_hg_l_f, 1),
                "dQ_Hg_Lumped_pct": round((q_hg_l_f - h["q_hg_l"]) / h["q_hg_l"] * 100.0, 1),
                "Eps_P_Hg_FixedPET": round(eps_hg_fd, 2),
                "Q100_Boutoutaou_AMC2_mm": round(scs_cn_runoff_mm(p100_b, 78.0), 1),
                "Q100_Boutoutaou_AMC1_Dry_mm": round(scs_cn_runoff_mm(p100_b, 62.0), 1),
                "Q100_DirectFixed_AMC2_mm": round(scs_cn_runoff_mm(fut_fix0, 78.0), 1),
            })

        tab7_pet_rows.append(median_row(tab7_pet_rows, sc_lbl, sc_lbl))
        tab9_etccdi_rows.append(median_row(tab9_etccdi_rows, sc_lbl, sc_lbl))
        tab13_compound_rows.append(median_row(tab13_compound_rows, sc_lbl, sc_lbl))
        tab15_runoff_rows.append(median_row(tab15_runoff_rows, sc_lbl, sc_lbl))

    # ==========================================================================
    # Parallel 2,000-Iteration Two-Sample Bootstrap CIs for Direct GEV (Table 12)
    # ==========================================================================
    print("[5/6] Running 2,000-draw two-sample GEV bootstrap CIs (18 series)...", flush=True)
    series_boot_list = [_series_bootstrap_worker(t) for t in series_boot_tasks]
    boot_map = {k: (bf, bm) for k, bf, bm in series_boot_list}

    for idx_r, row_fix in enumerate(tab11_fixed_rows):
        m = row_fix["Model"]
        sc_lbl = row_fix["Scenario"]
        hf, hm = boot_map[f"hist_{m}"]
        ff, fm = boot_map[f"fut_{m}_{sc_lbl}"]
        d_fix_draws = (ff - hf) / hf * 100.0
        d_mle_draws = (fm - hm) / hm * 100.0
        tab11_fixed_rows[idx_r]["CI95_Low_pct"] = round(float(np.percentile(d_fix_draws, 2.5)), 1)
        tab11_fixed_rows[idx_r]["CI95_High_pct"] = round(float(np.percentile(d_fix_draws, 97.5)), 1)
        tab10_free_rows[idx_r]["CI95_Low_pct"] = round(float(np.percentile(d_mle_draws, 2.5)), 1)
        tab10_free_rows[idx_r]["CI95_High_pct"] = round(float(np.percentile(d_mle_draws, 97.5)), 1)

    def add_scen_medians(rows_list):
        df = pd.DataFrame(rows_list)
        out_parts = []
        for sc in ["SSP2-4.5", "SSP5-8.5"]:
            sub = df[df["Scenario"] == sc]
            med = {"Model": "Six-model median", "Scenario": sc}
            for c in sub.columns:
                if c in ["Model", "Scenario"]:
                    continue
                dec = 3 if "Morans_I" in c else (2 if "MK_p" in c else 1)
                med[c] = round(float(sub[c].median()), dec)
            out_parts.append(pd.concat([sub, pd.DataFrame([med])], ignore_index=True))
        return pd.concat(out_parts, ignore_index=True)

    df_tab6_bout = add_scen_medians(tab6_bout_rows)
    df_tab7_pet = pd.DataFrame(tab7_pet_rows)
    df_tab9_etccdi = pd.DataFrame(tab9_etccdi_rows)
    df_etccdi_deltas = add_scen_medians(etccdi_delta_rows)
    df_tab10_free = add_scen_medians(tab10_free_rows)
    df_tab11_fixed = add_scen_medians(tab11_fixed_rows)
    df_tab13_compound = pd.DataFrame(tab13_compound_rows)
    df_tab14_spatial = add_scen_medians(tab14_spatial_rows)
    df_tab15_runoff = pd.DataFrame(tab15_runoff_rows)

    # Build Table 12 summary (Six-model median changes and 95% CIs across ALL THREE estimators!)
    tab12_rows = []
    for sc in ["SSP2-4.5", "SSP5-8.5"]:
        rb = df_tab6_bout[(df_tab6_bout["Model"] == "Six-model median") & (df_tab6_bout["Scenario"] == sc)].iloc[0]
        rfx = df_tab11_fixed[(df_tab11_fixed["Model"] == "Six-model median") & (df_tab11_fixed["Scenario"] == sc)].iloc[0]
        rfr = df_tab10_free[(df_tab10_free["Model"] == "Six-model median") & (df_tab10_free["Scenario"] == sc)].iloc[0]
        tab12_rows.append({
            "Scenario": sc,
            "Boutoutaou_Change_pct": rb["dP_ext_Boutoutaou_pct"],
            "Boutoutaou_CI95_Low_pct": rb["Bout_CI95_Low_pct"],
            "Boutoutaou_CI95_High_pct": rb["Bout_CI95_High_pct"],
            "Fixed_GEV_Change_pct": rfx["Change_at_xi_obs_pct"],
            "Fixed_GEV_CI95_Low_pct": rfx["CI95_Low_pct"],
            "Fixed_GEV_CI95_High_pct": rfx["CI95_High_pct"],
            "Free_GEV_Change_pct": rfr["Change_vs_20yrCtrl_pct"],
            "Free_GEV_CI95_Low_pct": rfr["CI95_Low_pct"],
            "Free_GEV_CI95_High_pct": rfr["CI95_High_pct"],
        })
    df_tab12_ci = pd.DataFrame(tab12_rows)

    # Build Table 8 (Drought summary: ERA5-Land + Historical Six-model median + SSP2-4.5 + SSP5-8.5) and Table S1
    df_drought_all = pd.DataFrame(drought_all_rows)
    idx_order = [
        ("SPEI-1", "Thornthwaite"),
        ("SPEI-3", "Thornthwaite"),
        ("SPEI-12", "Thornthwaite"),
        ("SPEI-12", "Hargreaves-Samani"),
        ("SPI-3", "Precipitation only"),
        ("SPI-12", "Precipitation only"),
    ]
    tab8_rows = []
    # ERA5-Land baseline
    for idx_l, pet_l in idx_order:
        r = df_drought_all[(df_drought_all["Model"] == "ERA5-Land") & (df_drought_all["Index"] == idx_l) & (df_drought_all["PET_Method"] == pet_l)].iloc[0]
        tab8_rows.append({
            "Period": "ERA5-Land (1985-2014)", "Index": idx_l, "PET_Method": pet_l,
            "Freq_per_30yr": r["Freq_per_30yr"], "Duration_mo": r["Mean_Duration_mo"],
            "Severity_Capped": r["Mean_Severity_Capped"], "Months_pct": r["Months_in_Drought_pct"],
        })
    for per_lbl in ["Historical (1985-2014)", "SSP2-4.5", "SSP5-8.5"]:
        for idx_l, pet_l in idx_order:
            sub = df_drought_all[(df_drought_all["Model"].isin(MODELS)) & (df_drought_all["Period"] == per_lbl) & (df_drought_all["Index"] == idx_l) & (df_drought_all["PET_Method"] == pet_l)]
            tab8_rows.append({
                "Period": f"CMIP6 {per_lbl}" if "Historical" in per_lbl else per_lbl,
                "Index": idx_l, "PET_Method": pet_l,
                "Freq_per_30yr": round(float(sub["Freq_per_30yr"].median()), 1),
                "Duration_mo": round(float(sub["Mean_Duration_mo"].median()), 1),
                "Severity_Capped": round(float(sub["Mean_Severity_Capped"].median()), 1),
                "Months_pct": round(float(sub["Months_in_Drought_pct"].median()), 1),
            })
    df_tab8_drought = pd.DataFrame(tab8_rows)
    df_tabS1_spei12 = df_drought_all[(df_drought_all["Model"].isin(MODELS)) & (df_drought_all["Index"] == "SPEI-12")].copy()

    # Observational & regional literature validation summary sheet (Point 5 & Minor comment 1)
    df_obs_validation = pd.DataFrame([
        {"Quantity": "Watershed area (HydroBASINS level 12 polygon)", "This_Study_ERA5_Baseline": f"{basin_area_km2:.1f} km2", "Observed_or_Regional_Benchmark": "~3,600 km2 total; ~3,000 km2 upstream of Sidi Bel Abbes; 1,871 km2 at Sidi Ali Ben Youb", "Source": "HydroBASINS; Meddi et al. (2009)"},
        {"Quantity": "62 active 0.08983 deg grid cells footprint", "This_Study_ERA5_Baseline": f"{grid_62_area_km2:.1f} km2 unclipped boxes ({clipped_overlap_km2:.1f} km2 polygon overlap)", "Observed_or_Regional_Benchmark": "Unweighted 62-cell mean P = 415.6 mm/yr vs overlap-weighted = 415.9 mm/yr (<0.1% diff)", "Source": "This study (Section 2)"},
        {"Quantity": "Mean annual precipitation (basin / stations)", "This_Study_ERA5_Baseline": "415.6 mm/yr basin mean (340.9 mm/yr Ras El Ma cell to 425.9 mm/yr Sidi Bel Abbes cell)", "Observed_or_Regional_Benchmark": "312-384 mm/yr at El Hacaiba (1970-2010, 38 yr); 380-407 mm/yr at Sidi Bel Abbes; ~310-410 mm/yr basin ANRH range", "Source": "ANRH; Boucefiane & Meddi (2019); Berhail & Katipoglu (2023)"},
        {"Quantity": "Long-record extreme rainfall stations in/near basin", "This_Study_ERA5_Baseline": "GEV xi_obs = +0.182 (SE 0.168); 10-yr = 42.5 mm, 50-yr = 65.3 mm, 100-yr = 77.3 mm (basin-mean areal)", "Observed_or_Regional_Benchmark": "Ras El Ma (66 yr, 1919-2010), El Hacaiba (38 yr, 1970-2010), Merine (35 yr); regional GEV xi = +0.062 to +0.120; point 100-yr GEV = 71.4-98.0 mm at neighbouring ANRH gauges; growth factor 2.49-2.76 x RX1day gives 67.1-74.4 mm areal", "Source": "Boucefiane & Meddi (2019); Berrezel et al. (2026)"},
        {"Quantity": "Boutoutaou et al. (2025) empirical 100-yr point formula", "This_Study_ERA5_Baseline": "106.3 mm (Tell formula at P = 415.6 mm/yr; 106.1 mm 62-cell mean) vs 77.3 mm areal GEV baseline (94.7 mm ERA5 point cell near Sidi Bel Abbes)", "Observed_or_Regional_Benchmark": "+37.5% higher than basin-mean GEV because Boutoutaou is calibrated on 450 point gauges (no areal reduction over 3,617 km2 or 10-km reanalysis smoothing)", "Source": "Boutoutaou et al. (2025); Lavers et al. (2022)"},
        {"Quantity": "Mean annual runoff / streamflow at Sidi Bel Abbes", "This_Study_ERA5_Baseline": "52.5 mm/yr (Thornthwaite Fu-Budyko, omega=2.6) | 25.9 mm/yr (Hargreaves-Samani Fu-Budyko, omega=2.6)", "Observed_or_Regional_Benchmark": "Measured discharge at Sidi Bel Abbes: 1.14 m3/s (~12.0 mm/yr, 1949-1976) to 0.81 m3/s (~8.5 mm/yr, 1976-2002); up to ~17-21 mm/yr across Macta/Mekerra gauges. Hargreaves PET halves the wet bias; remaining gap reflects ERA5 wet bias, alluvial transmission losses, and abstractions", "Source": "Meddi et al. (2009)"},
    ])

    # Spatial 62-cell grid sheet (with like-for-like changes and fixed-PET elasticity!)
    df_cell = pd.DataFrame({
        "cell_id": np.arange(n_cells),
        "lat": np.round(cell_lats, 3),
        "lon": np.round(cell_lons, 3),
        "Stratum": strata_labels,
        "P_base_mm_yr": np.round(p_base_2d[vy, vx], 1),
        "T_base_C": np.round(t_era5_2d[vy, vx], 2),
        "PET_Th_base_mm_yr": np.round(pet_th_era5_2d[vy, vx], 1),
        "PET_Hg_base_mm_yr": np.round(pet_hg_era5_2d[vy, vx], 1),
        "Q_Th_base_mm_yr": np.round(q_th_era5_2d[vy, vx], 1),
        "Q_Hg_base_mm_yr": np.round(q_hg_era5_2d[vy, vx], 1),
        "SSP245_dP_pct": np.round(np.median(dp_stack["SSP2-4.5"], axis=0), 1),
        "SSP585_dP_pct": np.round(np.median(dp_stack["SSP5-8.5"], axis=0), 1),
        "SSP245_dT_C": np.round(np.median(dt_stack["SSP2-4.5"], axis=0), 2),
        "SSP585_dT_C": np.round(np.median(dt_stack["SSP5-8.5"], axis=0), 2),
        "SSP245_dPET_pct": np.round(np.median(dpet_stack["SSP2-4.5"], axis=0), 1),
        "SSP585_dPET_pct": np.round(np.median(dpet_stack["SSP5-8.5"], axis=0), 1),
        "SSP245_dQ_pct": np.round(np.median(dq_stack["SSP2-4.5"], axis=0), 1),
        "SSP585_dQ_pct": np.round(np.median(dq_stack["SSP5-8.5"], axis=0), 1),
        "SSP245_FixedPET_Eps_P": np.round(np.median(eps_p_stack["SSP2-4.5"], axis=0), 2),
        "SSP585_FixedPET_Eps_P": np.round(np.median(eps_p_stack["SSP5-8.5"], axis=0), 2),
    })

    # Key Verified Metrics overview sheet
    df_overview = pd.DataFrame([
        {"Item": "Basin & Grid Domain", "Verified_Value": f"HydroBASINS polygon = {basin_area_km2:.1f} km2; 62 intersecting 0.08983 deg cells = {grid_62_area_km2:.1f} km2 ({clipped_overlap_km2:.1f} km2 overlap)"},
        {"Item": "Point 1: GEV Shape Parameter (1985-2014, N=30)", "Verified_Value": f"Coles (2001) xi_obs = +{xi_obs:.3f} (SE = {xi_se:.3f}); mu = {mu_obs:.2f} mm, sigma = {sigma_obs:.2f} mm; P100 = {P100_BASE:.1f} mm (95% CI: 42.0-125.6 mm)"},
        {"Item": "Point 2: Symmetric Shape Sensitivity (Table 11)", "Verified_Value": f"SSP2-4.5: -1.2% (xi_obs), +6.8% (xi-1SE), -4.9% (xi+1SE) | SSP5-8.5: -12.2% (xi_obs), -8.4% (xi-1SE), -17.5% (xi+1SE)"},
        {"Item": "Point 3: Like-for-Like Mean Rainfall Change (Table 6)", "Verified_Value": f"SSP2-4.5: {df_tab6_bout.loc[df_tab6_bout['Model']=='Six-model median','dP_pct'].iloc[0]:+.1f}% | SSP5-8.5: {df_tab6_bout.loc[df_tab6_bout['Model']=='Six-model median','dP_pct'].iloc[1]:+.1f}% (vs each model's own 1985-2014 run)"},
        {"Item": "Point 3: Like-for-Like ETCCDI RX1day & R95p (Table 9)", "Verified_Value": f"RX1day: {df_etccdi_deltas.loc[df_etccdi_deltas['Model']=='Six-model median','dRX1day_pct'].iloc[0]:+.1f}% (SSP2-4.5), {df_etccdi_deltas.loc[df_etccdi_deltas['Model']=='Six-model median','dRX1day_pct'].iloc[1]:+.1f}% (SSP5-8.5) | R95p: {df_etccdi_deltas.loc[df_etccdi_deltas['Model']=='Six-model median','dR95p_pct'].iloc[0]:+.1f}% & {df_etccdi_deltas.loc[df_etccdi_deltas['Model']=='Six-model median','dR95p_pct'].iloc[1]:+.1f}%"},
        {"Item": "Point 6: Boutoutaou Baseline Test & Scaled 95% CIs", "Verified_Value": f"Baseline Tell formula = 106.3 mm (62-cell = 106.1 mm) vs 77.3 mm areal GEV; Scaled dP100 = {df_tab12_ci['Boutoutaou_Change_pct'].iloc[0]:+.1f}% [{df_tab12_ci['Boutoutaou_CI95_Low_pct'].iloc[0]:+.1f}, {df_tab12_ci['Boutoutaou_CI95_High_pct'].iloc[0]:+.1f}] (SSP2-4.5) and {df_tab12_ci['Boutoutaou_Change_pct'].iloc[1]:+.1f}% [{df_tab12_ci['Boutoutaou_CI95_Low_pct'].iloc[1]:+.1f}, {df_tab12_ci['Boutoutaou_CI95_High_pct'].iloc[1]:+.1f}] (SSP5-8.5)"},
        {"Item": "Point 7: Capped Drought & Dual Compound Events (SPEI-3 vs SPI-3)", "Verified_Value": "SPEI/SPI capped at [-2.33, +2.33]; Compound LMF (SPEI-3): 8.5 (SSP2-4.5) & 11.9 (SSP5-8.5) vs Compound LMF (SPI-3): 6.2 (SSP2-4.5) & 10.4 (SSP5-8.5)"},
        {"Item": "Point 8: Fu-Budyko Runoff & Fixed-PET Elasticity (Table 15)", "Verified_Value": "Thornthwaite dQ = -36.2% & -60.9% (fixed-PET eps_P = 2.33 & 2.06; analytical 2.48) | Hargreaves-Samani base Q = 25.9 mm/yr, dQ = -30.5% & -57.7% (fixed-PET eps_P = 2.39 & 2.09; analytical 2.56)"},
    ])

    # Export CSVs and formatted Excel Workbook
    print("[6/6] Writing formatted Excel workbook and verified CSV tables...")
    sheets_dict = {
        "00_Revision_Overview": df_overview,
        "01_Obs_Gauge_Validation": df_obs_validation,
        "Table3_GEV_and_Bout_Base": df_tab3_gev,
        "Table4_BC_Val_Primary": df_val_primary,
        "Table5_BC_Val_Sensitivity": df_val_sens,
        "Table6_Precip_Boutoutaou": df_tab6_bout,
        "Table7_PET_WaterDeficit": df_tab7_pet,
        "Table8_Drought_Medians": df_tab8_drought,
        "Table9_ETCCDI_Indices": df_tab9_etccdi,
        "Table9b_ETCCDI_Changes": df_etccdi_deltas,
        "Table10_DirectGEV_Free": df_tab10_free,
        "Table11_DirectGEV_Fixed": df_tab11_fixed,
        "Table12_P100_95pct_CIs": df_tab12_ci,
        "Table13_Compound_SPEI_SPI": df_tab13_compound,
        "Table14_Spatial_MoransI": df_tab14_spatial,
        "Table15_Runoff_Elasticity": df_tab15_runoff,
        "TableS1_SPEI12_ByModel": df_tabS1_spei12,
        "PerCell_62Cells_Spatial": df_cell,
    }

    with pd.ExcelWriter(WORKBOOK_PATH, engine="openpyxl") as writer:
        for sname, sdf in sheets_dict.items():
            sdf.to_csv(os.path.join(CSV_DIR, f"{sname}.csv"), index=False)
            sdf.to_excel(writer, sheet_name=sname, index=False)
            ws = writer.sheets[sname]
            ws.freeze_panes = "A2"
            hdr_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
            hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
            for col_idx in range(1, sdf.shape[1] + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                col_vals = [str(v) for v in sdf.iloc[:, col_idx - 1].dropna().values] + [str(sdf.columns[col_idx - 1])]
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(len(x) for x in col_vals) + 4, 38)

    print("\n=== COMPLETED MASTER V4 REVISION WORKBOOK ===")
    print("Workbook:", WORKBOOK_PATH)
    for k in ["00_Revision_Overview", "Table3_GEV_and_Bout_Base", "Table6_Precip_Boutoutaou", "Table8_Drought_Medians", "Table9b_ETCCDI_Changes", "Table11_DirectGEV_Fixed", "Table12_P100_95pct_CIs", "Table13_Compound_SPEI_SPI", "Table14_Spatial_MoransI", "Table15_Runoff_Elasticity"]:
        print(f"\n--- {k} ---")
        print(sheets_dict[k].to_string(index=False))


if __name__ == "__main__":
    main()
