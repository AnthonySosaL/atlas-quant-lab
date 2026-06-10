"""
EXPERIMENTO #16 — VALIDACION del filtro macro en MULTIPLES crisis (2014-2024).
El #15 brillo en 2019-2024 (incluye COVID). Aqui lo probamos en historia mas larga con
4 estres distintos (2015 USD/China, 2018 Q4, 2020 COVID, 2022 bear) y desglosamos el
retorno AÑO POR AÑO. Si es consistente -> edge real. Si solo brillo en 2020 -> overfit.
Mismas reglas A PRIORI (no se toca nada).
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
import strategy
from risk import RiskManager
from regime import risk_off_series
from experiment_logger import log_experiment_equity

LONG_DIR = r"D:\ATLAS\data\basket_long"


def load_long():
    closes = {}
    for f in glob.glob(os.path.join(LONG_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if name in config.INSTRUMENTS:
            closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel.index = panel.index.normalize()
    panel = panel[~panel.index.duplicated()].ffill().dropna()
    return panel


def run(leverage, use_filter, panel, rets, ro):
    rm = RiskManager(); curve = {}; flat = 0
    for t in range(config.VOL_WINDOW + 1, len(panel)):
        rm.start_day()
        risk_off = bool(ro.iloc[t]) if use_filter else False
        lev = 0.0 if risk_off else leverage
        flat += int(risk_off)
        w = strategy.target_weights(panel.iloc[:t])
        rm.update(float((w * rets.iloc[t]).sum()) * lev)
        curve[panel.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm, flat


def main():
    panel = load_long()
    rets = panel.pct_change()
    ro = risk_off_series().reindex(panel.index, method="ffill").fillna(False)
    print(f"panel: {panel.index.min().date()} -> {panel.index.max().date()} ({len(panel)} dias, "
          f"{panel.shape[1]} instrumentos)", flush=True)

    LEV = 3
    e0, rm0, _ = run(LEV, False, panel, rets, ro)
    e1, rm1, f1 = run(LEV, True, panel, rets, ro)
    print(f"x{LEV} SIN filtro: sobrevive={rm0.alive} ({rm0.reason}), "
          f"ret={(e0.iloc[-1]/config.INITIAL_BALANCE-1)*100:.1f}%", flush=True)
    print(f"x{LEV} CON filtro: sobrevive={rm1.alive} ({rm1.reason}), "
          f"ret={(e1.iloc[-1]/config.INITIAL_BALANCE-1)*100:.1f}%, flat={f1}", flush=True)

    # retorno por año del bot CON filtro
    print("Retorno por AÑO (con filtro):", flush=True)
    yr = e1.groupby(e1.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
    for y, v in yr.items():
        print(f"  {y}: {v:+6.1f}%", flush=True)
    pos_years = (yr > 0).mean() * 100

    ret = (e1.iloc[-1] / config.INITIAL_BALANCE - 1) * 100
    d = e1.pct_change(); sh = d.mean() / d.std() * np.sqrt(252) if d.std() else float("nan")
    mdd = (e1 / e1.cummax() - 1).min() * 100
    verdict = ("sirvió" if rm1.alive and sh > 0 and pos_years >= 70
               else "parcial" if rm1.alive and sh > 0 else "no sirvió")
    print(f"Años positivos: {pos_years:.0f}% | Sharpe {sh:.2f} | MaxDD {mdd:.1f}% -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
    ef.update_layout(title="Retorno por año (bot + filtro macro, x3) — test de consistencia",
                     xaxis_title="año", yaxis_title="retorno %")
    metrics = {"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
               "Anos positivos (%)": round(pos_years, 0), "Sobrevivio": rm1.alive,
               "Dias flat": f1, "Total Trades": int(len(e1))}
    log_experiment_equity(
        name="Validacion filtro macro multi-crisis v16", family="bot",
        description=("Validacion del filtro macro (#15) en 2014-2024 con 4 estres (2015,2018,2020,2022). "
                     "Mismas reglas a priori, basket completo. Desglose por año para ver si el edge es "
                     "consistente o solo dodgeo el COVID. x3 leverage."),
        params={"leverage": LEV, "periodo": "2014-2024", "vix_level": 28, "credit_win": 60},
        equity=e1, metrics=metrics, extra_fig=ef, verdict=verdict,
        notes=(f"Sharpe {sh:.2f}, ret {ret:.1f}%, años positivos {pos_years:.0f}%, flat {f1} dias. "
               "Si los años son consistentemente positivos (no solo 2020), el filtro macro es un edge real."))
    print("experimento #16 registrado", flush=True)


if __name__ == "__main__":
    main()
