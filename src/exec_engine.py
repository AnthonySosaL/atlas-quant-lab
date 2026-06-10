"""
exec_engine.py — motor de backtest EJECUTABLE (post-#27).
Modela lo que un bot real puede hacer de verdad:
  - Señales con LAG-1 (decididas ayer, aplicadas hoy) — responsabilidad del caller.
  - KILL-SWITCH intradia: si la perdida del dia toca -cap, se aplana (cap + slippage).
  - GAPS de apertura REALES (open vs cierre previo): el kill-switch NO salva del gap.
  - Trough intradia CONSERVADOR: usa la suma ponderada de los LOWS (los minimos no
    coinciden en el tiempo -> sobreestima stop-outs; preferimos pecar de pesimistas).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
import os
import glob
import numpy as np
import pandas as pd
import config
from risk import RiskManager

LONG_DIR = r"D:\ATLAS\data\basket_long"
EARLY8 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "XAUUSD"]


def load_ohlc(instruments=None, start=None, end=None):
    o, h, lo, c = {}, {}, {}, {}
    for f in glob.glob(os.path.join(LONG_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if instruments and name not in instruments:
            continue
        df = pd.read_parquet(f)
        df.index = df.index.normalize()
        df = df[~df.index.duplicated()]
        o[name], lo[name], c[name] = df["open"], df["low"], df["close"]
    O = pd.DataFrame(o).sort_index().ffill()
    L = pd.DataFrame(lo).sort_index().ffill()
    C = pd.DataFrame(c).sort_index().ffill()
    common = O.dropna().index.intersection(C.dropna().index)
    O, L, C = O.loc[common], L.loc[common], C.loc[common]
    if start:
        O, L, C = O.loc[start:end], L.loc[start:end], C.loc[start:end]
    return O, L, C


def exec_run(O, L, C, lev_series, cap=0.03, slip=0.002):
    """lev_series: leverage objetivo por dia (decidido con datos de t-1; el caller garantiza lag).
    Devuelve (equity Series, RiskManager, n_kills)."""
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap = (O / prevC - 1)
    intra = (C / O - 1)
    trough = (L / prevC - 1)          # conservador
    vol = rets_c.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    rm = RiskManager()
    curve = {}
    kills = 0
    start = config.VOL_WINDOW + 1
    lev = lev_series.reindex(C.index).fillna(0.0).to_numpy()
    for t in range(start, len(C)):
        rm.start_day()
        lv = lev[t]
        if lv <= 0:
            r = 0.0
        else:
            w = rp.iloc[t - 1]
            g = float((w * gap.iloc[t]).sum()) * lv
            tr = float((w * trough.iloc[t]).sum()) * lv
            full = float((w * rets_c.iloc[t]).sum()) * lv
            if g <= -cap:                # el gap se lleva el cap por delante
                r = g - slip
                kills += 1
            elif tr <= -cap:             # trough toca el cap -> aplanado intradia
                r = -cap - slip
                kills += 1
            else:
                r = full
        rm.update(r)
        curve[C.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm, kills


def stats(eq):
    ret = (eq.iloc[-1] / config.INITIAL_BALANCE - 1) * 100
    d = eq.pct_change()
    sh = d.mean() / d.std() * np.sqrt(252) if d.std() else np.nan
    mdd = (eq / eq.cummax() - 1).min() * 100
    yr = eq.groupby(eq.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
    return ret, sh, mdd, yr
