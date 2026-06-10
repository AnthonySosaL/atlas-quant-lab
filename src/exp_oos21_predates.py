"""
EXPERIMENTO #21 — OUT-OF-SAMPLE TEMPORAL PURO: 2007-2013 (fechas JAMAS vistas).
Las reglas del filtro macro (VIX>28 / spike / credito<MA60) y el risk-parity x3 se
fijaron mirando 2014-2024. Aqui se aplican SIN TOCAR NADA a 2007-2013, que incluye
la crisis financiera 2008-09 y la crisis del euro 2011. Si la estrategia tambien
sobrevive/funciona ahi -> evidencia fuerte de que NO esta sobreentrenada.
Basket reducido (lo que existia con historia desde 2006): 7 FX majors + oro.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from regime import risk_off_series
from exp_variants18 import engine, evaluate
from experiment_logger import log_experiment_equity

LONG_DIR = r"D:\ATLAS\data\basket_long"
EARLY = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "XAUUSD"]


def load_early():
    closes = {}
    for f in glob.glob(os.path.join(LONG_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if name in EARLY:
            closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel.index = panel.index.normalize()
    panel = panel[~panel.index.duplicated()].ffill().dropna()
    return panel.loc["2007-01-01":"2013-12-31"]


def main():
    panel = load_early()
    rets = panel.pct_change()
    ro = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    vix = pd.read_parquet(r"D:\ATLAS\data\macro\macro.parquet")["VIX"]
    vix.index = vix.index.normalize()
    vix = vix.reindex(panel.index, method="ffill").to_numpy()
    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    print(f"OOS temporal: {panel.index.min().date()} -> {panel.index.max().date()} "
          f"({panel.shape[1]} instrumentos: FX+oro) | dias risk-off: {int(ro.sum())}/{len(ro)}", flush=True)

    variants = {
        "SIN filtro x3": (lambda t: rp.iloc[t - 1], lambda t: 3.0),
        "CON filtro x3 (baseline)": (lambda t: rp.iloc[t - 1], lambda t: 0.0 if ro[t] else 3.0),
        "#19 estricto (VIX<14: x5)": (lambda t: rp.iloc[t - 1],
                                      lambda t: 0.0 if ro[t] else (5.0 if vix[t] < 14 else 3.0)),
    }
    rows = []
    eq_keep = None
    for name, (wf, lf) in variants.items():
        eq, rm = engine(panel, rets, wf, lf)
        ret, sh, mdd, yr = evaluate(eq, rm)
        rows.append((name, rm.alive, ret, sh, mdd))
        print(f"{name:28s} | vivo={str(rm.alive):5s} ret={ret:+6.0f}% Sharpe={sh:5.2f} MaxDD={mdd:6.1f}%", flush=True)
        print("    por año: " + " ".join(f"{y}:{v:+.0f}%" for y, v in yr.items()), flush=True)
        if "baseline" in name:
            eq_keep, rm_keep, yr_keep, stats_keep = eq, rm, yr, (ret, sh, mdd)

    ret, sh, mdd = stats_keep
    pos_years = (yr_keep > 0).mean() * 100
    verdict = ("sirvió" if rm_keep.alive and sh > 0.5
               else "parcial" if rm_keep.alive else "no sirvió")
    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr_keep.index], y=yr_keep.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr_keep.values]))
    ef.update_layout(title="OOS puro 2007-2013 (incluye crisis 2008) — baseline filtrado x3",
                     xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="OOS temporal 2007-2013 (anti-overfit) v21", family="bot",
        description=("Out-of-sample temporal PURO: reglas fijadas en 2014-2024 aplicadas sin cambios a "
                     "2007-2013 (crisis 2008-09, euro 2011). Basket reducido a lo existente (7 FX + oro). "
                     "Test definitivo de sobreentrenamiento pedido por el usuario."),
        params={"periodo": "2007-2013", "instrumentos": EARLY, "lev": 3,
                "reglas": "identicas a #16 (VIX>28/spike/credito<MA60)"},
        equity=eq_keep,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Anos positivos (%)": round(pos_years, 0), "Sobrevivio": rm_keep.alive,
                 "Total Trades": int(len(eq_keep))},
        extra_fig=ef, verdict=verdict,
        notes=("Comparativa en el mismo periodo: " +
               " | ".join(f"{n}: vivo={a}, ret={r:+.0f}%, Sharpe={s:.2f}, MaxDD={m:.1f}%"
                          for n, a, r, s, m in rows)))
    print("experimento #21 registrado", flush=True)


if __name__ == "__main__":
    main()
