"""Filtro de REGIMEN con datos macro (VIX + credito) — para salir del precio-solo.
Devuelve un booleano risk_off por dia. Reglas A PRIORI (no optimizadas):
  - VIX alto (miedo), o
  - spike de VIX (panico repentino), o
  - credito deteriorandose (HYG/LQD bajo su media movil).
Cuando risk_off -> el bot se pone FLAT (de-riesga antes/durante el crash).
"""
import pandas as pd

MACRO = r"D:\ATLAS\data\macro\macro.parquet"


def risk_off_series(vix_level=28.0, vix_spike=0.50, spike_win=5, credit_win=60):
    m = pd.read_parquet(MACRO).sort_index()
    vix = m["VIX"]
    credit = m["HYG"] / m["LQD"]
    cond = (vix > vix_level) | (vix.pct_change(spike_win) > vix_spike) | \
           (credit < credit.rolling(credit_win).mean())
    ro = cond.fillna(False)
    ro.index = ro.index.normalize()
    ro.name = "risk_off"
    return ro
