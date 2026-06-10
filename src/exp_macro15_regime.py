"""
EXPERIMENTO #15 — Bot + FILTRO DE REGIMEN MACRO (datos distintos al precio).
Prueba si usar VIX/credito para de-riesgar (ir flat en risk-off) rompe la tension
fundamental: ¿podemos correr leverage suficiente para PASAR sin reventar en el crash COVID?
Compara con/sin filtro a varios leverages.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
import strategy
from risk import RiskManager
from regime import risk_off_series
from run_paper import load_panel
from experiment_logger import log_experiment_equity


def run(leverage, use_filter, panel, rets, ro):
    rm = RiskManager(); curve = {}; flat = 0
    for t in range(config.VOL_WINDOW + 1, len(panel)):
        rm.start_day()
        risk_off = bool(ro.iloc[t]) if use_filter else False
        lev = 0.0 if risk_off else leverage
        if risk_off:
            flat += 1
        w = strategy.target_weights(panel.iloc[:t])
        rm.update(float((w * rets.iloc[t]).sum()) * lev)
        curve[panel.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm, flat


def stats(eq):
    ret = (eq.iloc[-1] / config.INITIAL_BALANCE - 1) * 100
    d = eq.pct_change()
    sh = d.mean() / d.std() * np.sqrt(252) if d.std() else float("nan")
    mdd = (eq / eq.cummax() - 1).min() * 100
    return ret, sh, mdd


def main():
    panel = load_panel()
    panel.index = panel.index.normalize()
    panel = panel[~panel.index.duplicated()]
    rets = panel.pct_change()
    ro = risk_off_series().reindex(panel.index, method="ffill").fillna(False)
    print(f"dias risk-off (flat) en 2019-2024: {int(ro.sum())} de {len(ro)}", flush=True)
    print("lev |   SIN filtro            |   CON filtro macro", flush=True)

    best = None
    for lev in [2, 3, 4]:
        e0, rm0, _ = run(lev, False, panel, rets, ro); r0, s0, m0 = stats(e0)
        e1, rm1, f1 = run(lev, True, panel, rets, ro); r1, s1, m1 = stats(e1)
        print(f" x{lev} | viv={str(rm0.alive):5s} ret={r0:6.1f}% dd={m0:6.1f}% | "
              f"viv={str(rm1.alive):5s} ret={r1:6.1f}% dd={m1:6.1f}% flat={f1}", flush=True)
        if rm1.alive and (best is None or s1 > best[1]):
            best = (lev, s1, e1, rm1, f1, r1, m1)

    if best:
        lev, s1, e1, rm1, f1, r1, m1 = best
        verdict = "sirvió" if rm1.alive and s1 > 0 else "parcial"
        dd = (e1 / e1.cummax() - 1) * 100
        ef = go.Figure()
        ef.add_trace(go.Scatter(x=dd.index, y=dd.values, name="DD %", line=dict(color="#e74c3c")))
        ef.add_hline(y=-10, line_dash="dash", line_color="#888")
        ef.update_layout(title=f"Drawdown bot CON filtro macro (x{lev}) — límite −10%",
                         xaxis_title="Fecha", yaxis_title="DD %")
        metrics = {"Total Return [%]": r1, "Sharpe Ratio": s1, "Max Drawdown [%]": m1,
                   "Sobrevivio": rm1.alive, "Dias flat (risk-off)": f1, "Leverage": lev,
                   "Total Trades": int(len(e1))}
        log_experiment_equity(
            name="Bot + filtro macro regimen v15", family="bot",
            description=("Bot con FILTRO DE REGIMEN macro (VIX + credito HYG/LQD): se pone FLAT cuando "
                         "hay senal de riesgo (VIX>28, spike de VIX, o credito deteriorandose). DATOS "
                         f"DISTINTOS al precio. Leverage x{lev}, basket 2019-2024."),
            params={"leverage": lev, "vix_level": 28, "vix_spike": 0.5, "credit_win": 60, "flat_days": f1},
            equity=e1, metrics=metrics, extra_fig=ef, verdict=verdict,
            notes=("Filtro macro A PRIORI (no optimizado). El bot SIN filtro reventaba en COVID a x2+. "
                   "Datos: VIX y credito (HYG/LQD) de Yahoo. Primer intento de salir del precio-solo."))
        print(f"experimento #15 registrado (mejor con filtro: x{lev}, Sharpe {s1:.2f})", flush=True)
    else:
        print("Ningun leverage sobrevivio ni con filtro.", flush=True)


if __name__ == "__main__":
    main()
