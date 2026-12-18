"""
Fit ethylene uptake traces using smoothed blank subtraction in RATE space.

Supports two uptake-rate conventions:
  1) HTE pressure-rate data: signal in psi min^-1 with metadata cf_mg_psi.
     The correction factor is mg polymer per psi.
  2) Mesoscale mass-rate data: signal in mg s^-1 with metadata cf_g_g or cf.
     The correction factor is dimensionless g/g = polymer/yield mass divided by
     total uptake mass, so corrected polymer rate = uptake rate * cf_g_g.

Expected filenames, where p is in the pressure unit selected by --pressure-unit:
  T40p030blank.csv
  T60p060c050.csv

Expected metadata columns:
  T,p,c,C2_mol_L,cat_mg,Ti_wt_percent plus either:
    cf_mg_psi   for --signal-unit psi_min
    cf_g_g      for --signal-unit mg_s  (column name cf is also accepted)

Time is seconds by default.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

MW_ETHYLENE_G_MOL = 28.0532
ATOMIC_MASS_TI_G_MOL = 47.867
FILENAME_RE = re.compile(r"^T(?P<T>\d+(?:\.\d+)?)p(?P<p>\d+(?:\.\d+)?)(?:(?:c(?P<c>\d+(?:\.\d+)?))|(?P<blank>blank))\.csv$", re.I)

SIGNAL_LABELS = {
    'psi_min': {
        'axis': r'Uptake / psi min$^{-1}$',
        'plain': 'psi_min^-1',
        'raw_col': 'raw_experiment_psi_min^-1',
        'smooth_col': 'smoothed_experiment_psi_min^-1',
        'blank_col': 'blank_fit_psi_min^-1',
        'corr_col': 'blank_corrected_psi_min^-1',
        'fit_col': 'kinetic_fit_psi_min^-1',
        'resid_col': 'residual_psi_min^-1',
        'K_col': 'K_signal_psi_min^-1',
        'K_mg_col': 'K_mg_min^-1',
        'K_mol_col': 'K_mol_min^-1',
        'cf_col': 'cf_mg_psi',
        'cf_label': 'cf_mg_psi',
    },
    'mg_s': {
        'axis': r'Uptake / mg s$^{-1}$',
        'plain': 'mg_s^-1',
        'raw_col': 'raw_experiment_mg_s^-1',
        'smooth_col': 'smoothed_experiment_mg_s^-1',
        'blank_col': 'blank_fit_mg_s^-1',
        'corr_col': 'blank_corrected_mg_s^-1',
        'fit_col': 'kinetic_fit_mg_s^-1',
        'resid_col': 'residual_mg_s^-1',
        'K_col': 'K_signal_mg_s^-1',
        'K_mg_col': 'K_mg_s^-1',
        'K_mol_col': 'K_mol_s^-1',
        'cf_col': 'cf_g_g',
        'cf_label': 'cf_g_g',
    },
}

@dataclass(frozen=True)
class ParsedFile:
    path: Path
    T: float
    p: float
    c: float | None
    is_blank: bool

def parse_filename(path: Path) -> ParsedFile | None:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    return ParsedFile(path, float(m.group('T')), float(m.group('p')), float(m.group('c')) if m.group('c') is not None else None, m.group('blank') is not None)

def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).replace('\ufeff','').strip() for c in out.columns]
    return out

def choose_columns(df: pd.DataFrame) -> tuple[str,str]:
    lower = {c.lower().strip(): c for c in df.columns}
    time_names = ['time (s)','time_s','time','t','seconds','sec','time (min)','time_min','minutes']
    signal_names = [
        'uptake (mg/s)','uptake / mg/s','uptake / mg s-1','uptake / mg s^-1','uptake mg/s','mg/s',
        'uptake (psi min-1)','uptake / psi min-1','uptake / psi min^-1',
        'uptake','rate','flow','mfc','signal','value'
    ]
    tcol = next((lower[x] for x in time_names if x in lower), None)
    ycol = next((lower[x] for x in signal_names if x in lower), None)
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if tcol is None:
        if len(numeric) < 2:
            raise ValueError('Could not identify time column')
        tcol = numeric[0]
    if ycol is None:
        candidates = [c for c in numeric if c != tcol]
        if not candidates:
            raise ValueError('Could not identify uptake column')
        ycol = candidates[0]
    return tcol, ycol

def load_trace(path: Path, time_unit: str) -> tuple[np.ndarray,np.ndarray]:
    df = normalise_columns(pd.read_csv(path))
    tcol, ycol = choose_columns(df)
    t = pd.to_numeric(df[tcol], errors='coerce').to_numpy(float)
    y = pd.to_numeric(df[ycol], errors='coerce').to_numpy(float)
    mask = np.isfinite(t) & np.isfinite(y)
    t, y = t[mask], y[mask]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if time_unit == 'min':
        t = t * 60.0
    elif time_unit != 's':
        raise ValueError('time-unit must be s or min')
    return t - np.min(t), y

def detect_valve_opening_time(t: np.ndarray, y: np.ndarray, threshold: float, consecutive_points: int) -> float:
    """Return the time of the first sustained uptake above threshold.

    The trace is assumed to contain an initial pre-valve region with zero or
    near-zero uptake. Requiring multiple consecutive points helps avoid shifting
    to a single noisy spike. If no above-threshold point is found, the first
    time point is returned, leaving the trace unchanged apart from the usual
    zeroing to the first time.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    if not np.any(valid):
        return 0.0
    t_valid = t[valid]
    y_valid = y[valid]
    above = y_valid > float(threshold)
    n_consec = max(1, int(consecutive_points))
    if len(above) >= n_consec:
        for i in range(0, len(above) - n_consec + 1):
            if np.all(above[i:i+n_consec]):
                return float(t_valid[i])
    idx = np.flatnonzero(above)
    if len(idx):
        return float(t_valid[idx[0]])
    return float(np.min(t_valid))

def shift_trace_to_valve_opening(t: np.ndarray, y: np.ndarray, threshold: float, consecutive_points: int) -> tuple[np.ndarray, float]:
    valve_opening_s = detect_valve_opening_time(t, y, threshold, consecutive_points)
    return t - valve_opening_s, valve_opening_s

def smooth_rate(y: np.ndarray, window: int, polyorder: int=2) -> np.ndarray:
    n = len(y)
    if n < 5:
        return np.maximum(y, 0.0)
    window = int(window)
    if window < 5:
        window = 5
    if window % 2 == 0:
        window += 1
    if window >= n:
        window = n - 1 if (n-1) % 2 == 1 else n - 2
    if window < 5:
        return np.maximum(y, 0.0)
    return np.maximum(savgol_filter(y, window_length=window, polyorder=min(polyorder, window-2), mode='interp'), 0.0)


def blank_monoexp(t: np.ndarray, A: float, k: float, B: float) -> np.ndarray:
    return np.maximum(A, 0.0) * np.exp(-k * t) + B

def blank_biexp(t: np.ndarray, A1: float, k1: float, A2: float, k2: float, B: float) -> np.ndarray:
    return np.maximum(A1, 0.0) * np.exp(-k1 * t) + np.maximum(A2, 0.0) * np.exp(-k2 * t) + B

def fit_blank_rate(t_blank: np.ndarray, y_blank_raw: np.ndarray, blank_model: str, blank_smoothing_window: int) -> tuple[np.ndarray, float, dict]:
    """Fit the blank trace or smooth it for baseline subtraction.

    If the trace has been shifted to valve opening, negative times are retained
    for plotting/output but excluded from the blank fit. The returned fitted
    blank has the same length/order as the input trace and is set to zero before
    valve opening.
    """
    t_all = np.asarray(t_blank, dtype=float)
    y_all = np.asarray(y_blank_raw, dtype=float)
    valid_all = np.isfinite(t_all) & np.isfinite(y_all)
    post_mask_all = valid_all & (t_all >= 0.0)
    if np.count_nonzero(post_mask_all) >= 3:
        fit_mask_all = post_mask_all
    else:
        fit_mask_all = valid_all
    t = t_all[fit_mask_all]
    y = y_all[fit_mask_all]
    if len(t) < 3:
        raise ValueError('Blank trace has too few valid points')

    if blank_model == 'smooth':
        yfit_fit = smooth_rate(y, blank_smoothing_window)
        yfit_all = np.zeros_like(y_all, dtype=float)
        yfit_all[valid_all] = np.interp(t_all[valid_all], t, yfit_fit, left=0.0, right=yfit_fit[-1])
        r2 = r2_score(y, yfit_fit)
        return yfit_all, r2, {'blank_model': 'smooth'}

    y0 = float(y[0])
    yend = float(np.median(y[-max(3, len(y)//10):]))
    amp = max(y0 - yend, 1e-9)
    tspan = max(float(np.max(t) - np.min(t)), 1.0)

    if blank_model == 'monoexp':
        p0 = [amp, 3.0 / tspan, yend]
        bounds = ([0.0, 1e-12, -np.inf], [np.inf, np.inf, np.inf])
        popt, pcov = curve_fit(blank_monoexp, t, y, p0=p0, bounds=bounds, maxfev=200000)
        yfit_fit = blank_monoexp(t, *popt)
        info = {'blank_model': 'monoexp', 'blank_A': popt[0], 'blank_k_s^-1': popt[1], 'blank_B': popt[2]}
    elif blank_model == 'biexp':
        p0 = [0.7 * amp, 5.0 / tspan, 0.3 * amp, 0.5 / tspan, yend]
        bounds = ([0.0, 1e-12, 0.0, 1e-12, -np.inf], [np.inf, np.inf, np.inf, np.inf, np.inf])
        popt, pcov = curve_fit(blank_biexp, t, y, p0=p0, bounds=bounds, maxfev=200000)
        yfit_fit = blank_biexp(t, *popt)
        info = {'blank_model': 'biexp', 'blank_A1': popt[0], 'blank_k1_s^-1': popt[1], 'blank_A2': popt[2], 'blank_k2_s^-1': popt[3], 'blank_B': popt[4]}
    else:
        raise ValueError("blank-model must be smooth, monoexp, or biexp")

    yfit_fit = np.maximum(yfit_fit, 0.0)
    yfit_all = np.zeros_like(y_all, dtype=float)
    yfit_all[valid_all] = np.interp(t_all[valid_all], t, yfit_fit, left=0.0, right=yfit_fit[-1])
    r2 = r2_score(y, yfit_fit)
    return yfit_all, r2, info

def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y-yhat)**2))
    ss_tot = float(np.sum((y-np.mean(y))**2))
    return np.nan if ss_tot == 0 else 1.0 - ss_res/ss_tot

def rmse_score(y: np.ndarray, yhat: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return np.nan
    return float(np.sqrt(np.mean((y[mask] - yhat[mask]) ** 2)))

def nrmse_score(y: np.ndarray, yhat: np.ndarray, normalisation: str = 'peak') -> float:
    """Return dimensionless RMSE normalised to the signal peak or range."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(mask):
        return np.nan
    rmse = rmse_score(y[mask], yhat[mask])
    if normalisation == 'range':
        denom = float(np.nanmax(y[mask]) - np.nanmin(y[mask]))
    elif normalisation == 'peak':
        denom = float(np.nanmax(np.abs(y[mask])))
    else:
        raise ValueError("normalisation must be 'peak' or 'range'")
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return rmse / denom

def active_fraction_sequential(t: np.ndarray, ka: float, kd: float) -> np.ndarray:
    if abs(ka-kd) < 1e-10 * max(abs(ka), abs(kd), 1.0):
        return ka*t*np.exp(-ka*t)
    return (np.exp(-kd*t) - np.exp(-ka*t)) / (1.0 - kd/ka)

def rate_polymer(t: np.ndarray, K: float, ka: float, kd: float, f0: float, model: str) -> np.ndarray:
    if model == 'deactivation':
        return K*np.exp(-kd*t)
    if model == 'sequential':
        return K*active_fraction_sequential(t, ka, kd)
    if model == 'preactivated':
        f0 = np.clip(f0, 0.0, 1.0)
        return K*(f0*np.exp(-kd*t) + (1.0-f0)*active_fraction_sequential(t, ka, kd))
    raise ValueError('Unknown polymer model')

def load_metadata(path: Path, signal_unit: str) -> pd.DataFrame:
    md = normalise_columns(pd.read_csv(path))
    base_required = ['T','p','c','C2_mol_L','cat_mg','Ti_wt_percent']
    missing = [c for c in base_required if c not in md.columns]

    if signal_unit == 'psi_min':
        if 'cf_mg_psi' not in md.columns:
            missing.append('cf_mg_psi')
        numeric_cols = base_required + ['cf_mg_psi']
    elif signal_unit == 'mg_s':
        if 'cf_g_g' not in md.columns:
            if 'cf' in md.columns:
                md['cf_g_g'] = md['cf']
            else:
                missing.append('cf_g_g or cf')
        numeric_cols = base_required + ['cf_g_g']
    else:
        raise ValueError('signal-unit must be psi_min or mg_s')

    if missing:
        raise ValueError(f'Metadata missing required columns: {missing}')
    for c in numeric_cols:
        md[c] = pd.to_numeric(md[c], errors='coerce')
    return md

def find_metadata_row(md: pd.DataFrame, T: float, p: float, c: float, tolerance_c: float) -> pd.Series:
    subset = md[np.isclose(md['T'], T) & np.isclose(md['p'], p)].copy()
    if subset.empty:
        raise ValueError(f'No metadata row for T={T:g}, p={p:g}')
    subset['c_abs_error'] = np.abs(subset['c'] - c)
    best = subset.sort_values('c_abs_error').iloc[0]
    if float(best['c_abs_error']) > tolerance_c:
        raise ValueError(f'No metadata c close to filename c={c:g}; nearest is {best["c"]:g}')
    return best

def fit_corrected_rate(t: np.ndarray, ycorr: np.ndarray, polymer_model: str, fit_offset: bool, fit_start_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    mask_fit = np.isfinite(t) & np.isfinite(ycorr) & (t >= fit_start_s)
    tf, yf = t[mask_fit], ycorr[mask_fit]
    if len(tf) < 8:
        raise ValueError('Not enough points after fit-start filtering')

    t0 = tf - tf[0]
    yrange = max(float(np.nanmax(yf) - np.nanmin(yf)), 1e-9)
    ymax = max(float(np.nanmax(yf)), yrange, 1e-9)
    tspan = max(float(np.max(t0)), 1.0)
    K0 = ymax
    ka0 = 5.0 / tspan
    kd0 = 0.5 / tspan
    B0 = float(np.nanmedian(yf[-max(3, len(yf)//10):]))

    if polymer_model == 'deactivation':
        if fit_offset:
            def f(tt, K, kd, B): return K * np.exp(-kd * tt) + B
            p0 = [K0, kd0, B0]
            bounds = ([0.0, 1e-12, -np.inf], [np.inf, np.inf, np.inf])
        else:
            def f(tt, K, kd): return K * np.exp(-kd * tt)
            p0 = [K0, kd0]
            bounds = ([0.0, 1e-12], [np.inf, np.inf])
    elif polymer_model == 'sequential':
        if fit_offset:
            def f(tt, K, ka, kd, B): return rate_polymer(tt, K, ka, kd, 0.0, 'sequential') + B
            p0 = [K0, ka0, kd0, B0]
            bounds = ([0.0, 1e-12, 1e-12, -np.inf], [np.inf, np.inf, np.inf, np.inf])
        else:
            def f(tt, K, ka, kd): return rate_polymer(tt, K, ka, kd, 0.0, 'sequential')
            p0 = [K0, ka0, kd0]
            bounds = ([0.0, 1e-12, 1e-12], [np.inf, np.inf, np.inf])
    elif polymer_model == 'preactivated':
        if fit_offset:
            def f(tt, K, ka, kd, f0, B): return rate_polymer(tt, K, ka, kd, f0, 'preactivated') + B
            p0 = [K0, ka0, kd0, 0.8, B0]
            bounds = ([0.0, 1e-12, 1e-12, 0.0, -np.inf], [np.inf, np.inf, np.inf, 1.0, np.inf])
        else:
            def f(tt, K, ka, kd, f0): return rate_polymer(tt, K, ka, kd, f0, 'preactivated')
            p0 = [K0, ka0, kd0, 0.8]
            bounds = ([0.0, 1e-12, 1e-12, 0.0], [np.inf, np.inf, np.inf, 1.0])
    else:
        raise ValueError('polymer-model must be deactivation, sequential, or preactivated')

    popt, pcov = curve_fit(f, t0, yf, p0=p0, bounds=bounds, maxfev=200000)
    perr = np.sqrt(np.diag(pcov))

    t_rel_all = t - tf[0]
    yfit_all = f(t_rel_all, *popt)
    yfit_plot = yfit_all.copy()
    yfit_plot[t < tf[0]] = np.nan

    yfit_fit = f(t0, *popt)
    fit_r2 = r2_score(yf, yfit_fit)
    full_mask = np.isfinite(t) & np.isfinite(ycorr) & np.isfinite(yfit_all)
    full_r2 = r2_score(ycorr[full_mask], yfit_all[full_mask])
    fit_rmse = rmse_score(yf, yfit_fit)
    full_rmse = rmse_score(ycorr[full_mask], yfit_all[full_mask])
    fit_nrmse_peak = nrmse_score(yf, yfit_fit, normalisation='peak')
    full_nrmse_peak = nrmse_score(ycorr[full_mask], yfit_all[full_mask], normalisation='peak')
    fit_nrmse_range = nrmse_score(yf, yfit_fit, normalisation='range')
    full_nrmse_range = nrmse_score(ycorr[full_mask], yfit_all[full_mask], normalisation='range')

    diag = {
        'fit_window_r2': fit_r2,
        'full_trace_r2': full_r2,
        'fit_window_rmse': fit_rmse,
        'full_trace_rmse': full_rmse,
        'fit_window_nrmse_peak': fit_nrmse_peak,
        'full_trace_nrmse_peak': full_nrmse_peak,
        'fit_window_nrmse_range': fit_nrmse_range,
        'full_trace_nrmse_range': full_nrmse_range,
        'fit_window_n': int(len(yf)),
        'full_trace_n': int(np.count_nonzero(full_mask)),
    }
    return popt, perr, yfit_plot, diag

def unpack_params(popt, perr, model, fit_offset, signal_unit):
    labels = SIGNAL_LABELS[signal_unit]
    out = {labels['K_col']: np.nan, 'K_signal_stderr': np.nan, 'ka_s^-1': np.nan, 'ka_stderr': np.nan, 'kd_s^-1': np.nan, 'kd_stderr': np.nan, 'f0': np.nan, 'f0_stderr': np.nan, 'polymer_offset': 0.0, 'polymer_offset_stderr': np.nan}
    if model == 'deactivation':
        out[labels['K_col']], out['kd_s^-1'] = popt[0], popt[1]
        out['K_signal_stderr'], out['kd_stderr'] = perr[0], perr[1]
        out['f0'] = 1.0
        out['ka_s^-1'] = np.nan
        if fit_offset:
            out['polymer_offset'], out['polymer_offset_stderr'] = popt[2], perr[2]
    elif model == 'sequential':
        out[labels['K_col']], out['ka_s^-1'], out['kd_s^-1'] = popt[0], popt[1], popt[2]
        out['K_signal_stderr'], out['ka_stderr'], out['kd_stderr'] = perr[0], perr[1], perr[2]
        out['f0'] = 0.0
        if fit_offset:
            out['polymer_offset'], out['polymer_offset_stderr'] = popt[3], perr[3]
    else:
        out[labels['K_col']], out['ka_s^-1'], out['kd_s^-1'], out['f0'] = popt[0], popt[1], popt[2], popt[3]
        out['K_signal_stderr'], out['ka_stderr'], out['kd_stderr'], out['f0_stderr'] = perr[0], perr[1], perr[2], perr[3]
        if fit_offset:
            out['polymer_offset'], out['polymer_offset_stderr'] = popt[4], perr[4]
    return out

def signal_to_molar_rate(K_signal: float, K_err_signal: float, cf: float, signal_unit: str) -> tuple[float, float, float, float]:
    """Return K_mg_time, K_mg_err_time, K_mol_time, K_mol_err_time.

    For psi_min, time basis is minutes. For mg_s, time basis is seconds.
    """
    if signal_unit == 'psi_min':
        K_mg = K_signal * cf
        K_mg_err = K_err_signal * cf if np.isfinite(K_err_signal) else np.nan
    elif signal_unit == 'mg_s':
        K_mg = K_signal * cf
        K_mg_err = K_err_signal * cf if np.isfinite(K_err_signal) else np.nan
    else:
        raise ValueError('signal-unit must be psi_min or mg_s')
    K_mol = K_mg / (1000.0 * MW_ETHYLENE_G_MOL)
    K_mol_err = K_mg_err / (1000.0 * MW_ETHYLENE_G_MOL) if np.isfinite(K_mg_err) else np.nan
    return K_mg, K_mg_err, K_mol, K_mol_err

def make_plot(path: Path, t, yraw, yprocessed, yblank, ycorr, yfit, title, row, signal_unit):
    labels = SIGNAL_LABELS[signal_unit]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(t, yraw, '.', ms=4, label='raw experiment')
    if yprocessed is not yraw and not np.array_equal(yprocessed, yraw):
        ax.plot(t, yprocessed, '-', lw=1.3, label='smoothed experiment')
    ax.plot(t, yblank, '-', lw=1.8, label=f"blank fit ({row.get('blank_model','')})")
    ax.plot(t, ycorr, '.', ms=4, label='blank-corrected')
    ax.plot(t, yfit, '-', lw=1.8, label='kinetic fit')
    #ax.axvline(row.get('fit_start_s', np.nan), ls='--', lw=1.1, alpha=0.8, label='fit start')
    ax.set_xlabel('Time / s')
    ax.set_ylabel(labels['axis'])
    ax.set_title(f"{title} | blank={row.get('blank_model','')}")
    ax.legend(loc='best')

    def fmt(v):
        return 'nan' if not np.isfinite(v) else f'{v:.3g}'

    text = [
        f"model = {row.get('polymer_model','')}",
        f"kp = {fmt(row.get('kp_L_mol^-1_s^-1', np.nan))} ± {fmt(row.get('kp_stderr_L_mol^-1_s^-1', np.nan))} L mol$^{{-1}}$ s$^{{-1}}$",
        f"kd = {fmt(row.get('kd_s^-1', np.nan))} ± {fmt(row.get('kd_stderr', np.nan))} s$^{{-1}}$",
        f"tau = {fmt(row.get('tau_deactivation_s', np.nan))} s",
    ]
    if np.isfinite(row.get('ka_s^-1', np.nan)):
        text.insert(2, f"ka = {fmt(row.get('ka_s^-1', np.nan))} ± {fmt(row.get('ka_stderr', np.nan))} s$^{{-1}}$")
    if np.isfinite(row.get('f0', np.nan)) and row.get('polymer_model') == 'preactivated':
        text.insert(3, f"f0 = {fmt(row.get('f0', np.nan))} ± {fmt(row.get('f0_stderr', np.nan))}")
    fit_r2 = row.get('polymerisation_r2', row.get('fit_window_r2', np.nan))
    full_r2 = row.get('polymerisation_r2_full', row.get('full_trace_r2', np.nan))
    fit_nrmse = row.get('polymerisation_nrmse_peak', row.get('fit_window_nrmse_peak', np.nan))
    full_nrmse = row.get('polymerisation_nrmse_peak_full', row.get('full_trace_nrmse_peak', np.nan))
    if np.isfinite(fit_r2):
        text.append(f"R$^{{2}}$ = {fmt(fit_r2)}")
    if np.isfinite(fit_nrmse):
        text.append(f"nRMSE = {100.0 * fit_nrmse:.2g}% peak")
    #if np.isfinite(full_r2):
        #text.append(f"R$^{{2}}$ (full) = {fmt(full_r2)}")
    #if np.isfinite(full_nrmse):
        #text.append(f"nRMSE (full) = {100.0 * full_nrmse:.2g}% peak")
    ax.text(0.985, 0.965, '\n'.join(text), transform=ax.transAxes, ha='right', va='top', bbox={'boxstyle':'round', 'facecolor':'white', 'alpha':0.85})

    finite = np.isfinite(t) & np.isfinite(yraw)
    if np.any(finite):
        ylo = float(np.nanmin(np.concatenate([np.asarray(yraw)[finite], np.asarray(yblank)[np.isfinite(yblank)], np.asarray(ycorr)[np.isfinite(ycorr)], np.asarray(yfit)[np.isfinite(yfit)]])))
        yhi = float(np.nanmax(np.concatenate([np.asarray(yraw)[finite], np.asarray(yblank)[np.isfinite(yblank)], np.asarray(ycorr)[np.isfinite(ycorr)], np.asarray(yfit)[np.isfinite(yfit)]])))
        if np.isfinite(ylo) and np.isfinite(yhi):
            pad = 0.08 * max(yhi - ylo, abs(yhi), abs(ylo), 1.0)
            ax.set_ylim(ylo - pad, yhi + pad)
    ax.set_ylim(0, 20)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def make_blank_plot(path: Path, t_blank, y_blank_raw, y_blank_fit, title, blank_r2, blank_info, signal_unit):
    labels = SIGNAL_LABELS[signal_unit]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    try:
        ax.plot(t_blank, y_blank_raw, '.', ms=4, label='raw blank')
        ax.plot(t_blank, y_blank_fit, '-', lw=2.0, label=f"blank fit ({blank_info.get('blank_model', '')})")
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Time / s')
        ax.set_ylabel(labels['axis'])
        ax.set_title(f"{title} | blank={blank_info.get('blank_model','')}")
        ax.legend(loc='best')

        def fmt(v):
            return 'nan' if not np.isfinite(v) else f'{v:.3g}'

        text = [
            f"blank model = {blank_info.get('blank_model', '')}",
            f"R$^{2}$ = {fmt(blank_r2)}",
        ]
        if blank_info.get('blank_model') == 'monoexp':
            text.extend([
                f"A = {fmt(blank_info.get('blank_A', np.nan))}",
                f"k = {fmt(blank_info.get('blank_k_s^-1', np.nan))} s$^{{-1}}$",
                f"B = {fmt(blank_info.get('blank_B', np.nan))}",
            ])
        elif blank_info.get('blank_model') == 'biexp':
            text.extend([
                f"A1 = {fmt(blank_info.get('blank_A1', np.nan))}",
                f"k1 = {fmt(blank_info.get('blank_k1_s^-1', np.nan))} s$^{{-1}}$",
                f"A2 = {fmt(blank_info.get('blank_A2', np.nan))}",
                f"k2 = {fmt(blank_info.get('blank_k2_s^-1', np.nan))} s$^{{-1}}$",
                f"B = {fmt(blank_info.get('blank_B', np.nan))}",
            ])
        elif blank_info.get('blank_model') == 'smooth':
            text.append(f"window = {blank_info.get('blank_smoothing_window', '')} points")

        ax.text(0.985, 0.965, '\n'.join(text), transform=ax.transAxes, ha='right', va='top', bbox={'boxstyle':'round', 'facecolor':'white', 'alpha':0.85})
        fig.tight_layout()
        fig.savefig(path, dpi=300)
    finally:
        plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description='Fit ethylene uptake kinetics using smoothed blank subtraction')
    ap.add_argument('input_dir', type=Path)
    ap.add_argument('--metadata', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, default=Path('kinetic_results'))
    ap.add_argument('--time-unit', choices=['s','min'], default='s')
    ap.add_argument('--pressure-unit', choices=['psi','bar'], default='bar', help='Pressure unit used in filenames/metadata p column; used for labels only')
    ap.add_argument('--signal-unit', choices=['psi_min','mg_s'], default='mg_s', help='Input uptake-rate unit: psi_min for psi min^-1, or mg_s for mg s^-1')
    ap.add_argument('--blank-model', choices=['smooth','monoexp','biexp'], default='smooth')
    ap.add_argument('--blank-smoothing-window', type=int, default=15)
    ap.add_argument('--mass-flow-smoothing-window', type=int, default=0, help='Savitzky-Golay smoothing window, in points, for experimental ethylene uptake mass-flow data. Only applied when --signal-unit mg_s; use 0 to disable.')
    ap.add_argument('--no-valve-opening-shift', action='store_true', help='Disable automatic time shifting to valve opening.')
    ap.add_argument('--valve-opening-threshold', type=float, default=0.0, help='Uptake threshold used to detect valve opening. The first sustained point above this value becomes t=0.')
    ap.add_argument('--valve-opening-consecutive-points', type=int, default=3, help='Number of consecutive above-threshold points required for valve-opening detection.')
    ap.add_argument('--polymer-model', choices=['deactivation','sequential','preactivated'], default='deactivation')
    ap.add_argument('--fit-polymer-offset', action='store_true')
    ap.add_argument('--fit-start-s', type=float, default=10.0, help='Ignore data earlier than this time (seconds) when fitting the polymerisation model')
    ap.add_argument('--c-tolerance', type=float, default=1.0)
    args = ap.parse_args()

    outdir = args.output_dir
    curves_dir = outdir/'fitted_curves'
    plots_dir = outdir/'plots'
    curves_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    md = load_metadata(args.metadata, args.signal_unit)
    labels = SIGNAL_LABELS[args.signal_unit]

    parsed = [p for p in (parse_filename(x) for x in sorted(args.input_dir.glob('*.csv'))) if p is not None]
    blanks = {(p.T,p.p): p for p in parsed if p.is_blank}
    experiments = [p for p in parsed if not p.is_blank]
    rows = []
    for exp in experiments:
        blank = blanks.get((exp.T, exp.p))
        if blank is None:
            rows.append({'file': exp.path.name, 'T': exp.T, 'p': exp.p, 'p_unit': args.pressure_unit, 'c': exp.c, 'error': 'No matching blank'})
            print(f'WARNING: no matching blank for {exp.path.name}')
            continue
        try:
            mrow = find_metadata_row(md, exp.T, exp.p, float(exp.c), args.c_tolerance)
            t_exp, y_exp = load_trace(exp.path, args.time_unit)
            t_blank, y_blank_raw = load_trace(blank.path, args.time_unit)
            exp_valve_opening_s = 0.0
            blank_valve_opening_s = 0.0
            if not args.no_valve_opening_shift:
                t_exp, exp_valve_opening_s = shift_trace_to_valve_opening(t_exp, y_exp, args.valve_opening_threshold, args.valve_opening_consecutive_points)
                t_blank, blank_valve_opening_s = shift_trace_to_valve_opening(t_blank, y_blank_raw, args.valve_opening_threshold, args.valve_opening_consecutive_points)
            y_blank_fit, blank_r2, blank_info = fit_blank_rate(t_blank, y_blank_raw, args.blank_model, args.blank_smoothing_window)
            if args.blank_model == 'smooth':
                blank_info['blank_smoothing_window'] = args.blank_smoothing_window
            if args.mass_flow_smoothing_window > 0:
                if args.signal_unit != 'mg_s':
                    raise ValueError('--mass-flow-smoothing-window is only valid with --signal-unit mg_s')
                y_exp_processed = smooth_rate(y_exp, args.mass_flow_smoothing_window)
            else:
                y_exp_processed = y_exp
            y_blank_interp = np.interp(t_exp, t_blank, y_blank_fit, left=y_blank_fit[0], right=y_blank_fit[-1])
            y_corr = y_exp_processed - y_blank_interp
            popt, perr, y_fit, fit_diag = fit_corrected_rate(t_exp, y_corr, args.polymer_model, args.fit_polymer_offset, args.fit_start_s)
            params = unpack_params(popt, perr, args.polymer_model, args.fit_polymer_offset, args.signal_unit)

            cf = float(mrow[labels['cf_col']])
            c2 = float(mrow['C2_mol_L'])
            cat_mg = float(mrow['cat_mg'])
            ti_wt = float(mrow['Ti_wt_percent'])
            n_ti = cat_mg * (ti_wt/100.0) / (1000.0 * ATOMIC_MASS_TI_G_MOL)
            K = params[labels['K_col']]
            K_err = params['K_signal_stderr']
            K_mg, K_mg_err, K_mol, K_mol_err = signal_to_molar_rate(K, K_err, cf, args.signal_unit)

            if c2 > 0 and n_ti > 0:
                kp_native = K_mol / (c2 * n_ti)
                kp_native_err = K_mol_err / (c2 * n_ti) if np.isfinite(K_mol_err) else np.nan
            else:
                kp_native = np.nan
                kp_native_err = np.nan

            if args.signal_unit == 'psi_min':
                kp_min = kp_native
                kp_min_err = kp_native_err
                kp_s = kp_native / 60.0 if np.isfinite(kp_native) else np.nan
                kp_s_err = kp_native_err / 60.0 if np.isfinite(kp_native_err) else np.nan
            else:
                kp_s = kp_native
                kp_s_err = kp_native_err
                kp_min = kp_native * 60.0 if np.isfinite(kp_native) else np.nan
                kp_min_err = kp_native_err * 60.0 if np.isfinite(kp_native_err) else np.nan

            row = {
                'file': exp.path.name, 'blank_file': blank.path.name, 'T': exp.T, 'p': exp.p, 'p_unit': args.pressure_unit, 'c_filename': exp.c, 'c_metadata': float(mrow['c']),
                'C2_mol_L': c2, labels['cf_label']: cf, 'cat_mg': cat_mg, 'Ti_wt_percent': ti_wt, 'n_Ti_mol': n_ti,
                'signal_unit': args.signal_unit, 'polymer_model': args.polymer_model, **params,
                labels['K_mg_col']: K_mg, f'{labels["K_mg_col"]}_stderr': K_mg_err,
                labels['K_mol_col']: K_mol, f'{labels["K_mol_col"]}_stderr': K_mol_err,
                'kp_L_mol^-1_s^-1': kp_s, 'kp_stderr_L_mol^-1_s^-1': kp_s_err,
                'kp_L_mol^-1_min^-1': kp_min, 'kp_stderr_L_mol^-1_min^-1': kp_min_err,
                'tau_deactivation_s': 1.0/params['kd_s^-1'] if params['kd_s^-1'] > 0 else np.nan,
                'polymerisation_r2': fit_diag['fit_window_r2'],
                'polymerisation_r2_full': fit_diag['full_trace_r2'],
                'polymerisation_rmse': fit_diag['fit_window_rmse'],
                'polymerisation_rmse_full': fit_diag['full_trace_rmse'],
                'polymerisation_nrmse_peak': fit_diag['fit_window_nrmse_peak'],
                'polymerisation_nrmse_peak_full': fit_diag['full_trace_nrmse_peak'],
                'polymerisation_nrmse_range': fit_diag['fit_window_nrmse_range'],
                'polymerisation_nrmse_range_full': fit_diag['full_trace_nrmse_range'],
                'polymerisation_n_fit': fit_diag['fit_window_n'],
                'polymerisation_n_full': fit_diag['full_trace_n'],
                'blank_r2': blank_r2,
                **blank_info,
                'fit_start_s': args.fit_start_s,
                'valve_opening_shift_enabled': not args.no_valve_opening_shift,
                'valve_opening_threshold': args.valve_opening_threshold,
                'valve_opening_consecutive_points': args.valve_opening_consecutive_points,
                'experiment_valve_opening_s': exp_valve_opening_s,
                'blank_valve_opening_s': blank_valve_opening_s,
                'mass_flow_smoothing_window': args.mass_flow_smoothing_window if args.signal_unit == 'mg_s' else 0,
            }
            curve_path = curves_dir/f'T{exp.T:g}p{exp.p:g}c{exp.c:g}_fitted_curve.csv'
            pd.DataFrame({'time_s':t_exp, labels['raw_col']:y_exp, labels['smooth_col']:y_exp_processed, labels['blank_col']:y_blank_interp, labels['corr_col']:y_corr, labels['fit_col']:y_fit, labels['resid_col']:y_corr-y_fit}).to_csv(curve_path, index=False)
            plot_path = plots_dir/f'T{exp.T:g}p{exp.p:g}c{exp.c:g}_fit.png'
            make_plot(plot_path, t_exp, y_exp, y_exp_processed, y_blank_interp, y_corr, y_fit, f'T = {exp.T:g} °C, p = {exp.p:g} {args.pressure_unit}, c = {exp.c:g} mM', row, args.signal_unit)
            blank_plot_path = plots_dir/f'T{blank.T:g}p{blank.p:g}_blank_fit.png'
            if not blank_plot_path.exists():
                make_blank_plot(blank_plot_path, t_blank, y_blank_raw, y_blank_fit, f'Blank: T = {blank.T:g} °C, p = {blank.p:g} {args.pressure_unit}', blank_r2, blank_info, args.signal_unit)
            row['curve_csv'] = str(curve_path)
            row['plot_png'] = str(plot_path)
            row['blank_plot_png'] = str(blank_plot_path)
            rows.append(row)
            print(f'Processed {exp.path.name}')
        except Exception as e:
            print(f'ERROR {exp.path.name}: {e}')
            rows.append({'file': exp.path.name, 'T': exp.T, 'p': exp.p, 'p_unit': args.pressure_unit, 'c': exp.c, 'error': str(e)})
    pd.DataFrame(rows).to_csv(outdir/'kinetic_parameters.csv', index=False)
    print(f'Done. Wrote {outdir/"kinetic_parameters.csv"}')

if __name__ == '__main__':
    main()
