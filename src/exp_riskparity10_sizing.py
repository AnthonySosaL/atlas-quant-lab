"""
EXPERIMENTO #10 — Sistema base RISK PARITY + optimizacion de SIZING para maximizar
la probabilidad de PASAR el challenge (objetivo: cobrar de prop firms).
Mejora sobre #9 (equal-weight): pesos inversos a la volatilidad -> cada activo aporta
el mismo riesgo -> equity mas suave -> menos bust por drawdown -> mas P(pasar).
Barremos leverage para encontrar el sizing optimo y comparamos vs equal-weight.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from prop_challenge import simulate, basket_returns
from experiment_logger import log_experiment_equity

BASKET_DIR = r"D:\ATLAS\data\basket"
FEE = 500.0          # coste de un challenge $100k (aprox)
PAYOUT = 8000.0      # primer cobro aprox: 10% de 100k x 80% split (fee reembolsado)


def risk_parity_returns():
    closes = {}
    for f in glob.glob(os.path.join(BASKET_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[~panel.index.duplicated()].ffill().dropna()
    rets = panel.pct_change()
    vol = rets.rolling(60).std()
    w = 1.0 / vol
    w = w.div(w.sum(axis=1), axis=0).shift(1)   # pesos de ayer (sin lookahead)
    return (w * rets).sum(axis=1).dropna()


def sweep(r, levs):
    out = {}
    for L in levs:
        out[L] = simulate(r, L)
    return out


def main():
    rp = risk_parity_returns()
    ew = basket_returns().reindex(rp.index).dropna()
    rp = rp.reindex(ew.index).dropna()

    sh_rp = rp.mean() / rp.std() * np.sqrt(252)
    sh_ew = ew.mean() / ew.std() * np.sqrt(252)
    print(f"Risk-parity Sharpe={sh_rp:.2f} (vol {rp.std()*np.sqrt(252)*100:.1f}%) | "
          f"Equal-weight Sharpe={sh_ew:.2f}", flush=True)

    levs = [2, 3, 4, 5, 6]
    res_rp = sweep(rp, levs)
    res_ew = sweep(ew, levs)
    print("lev |  RP P(pasar) |  EW P(pasar)", flush=True)
    for L in levs:
        print(f" x{L} |   {res_rp[L]['P_pass']*100:5.1f}%    |   {res_ew[L]['P_pass']*100:5.1f}%", flush=True)

    best_L = max(levs, key=lambda L: res_rp[L]["P_pass"])
    best_p = res_rp[best_L]["P_pass"]
    ev = best_p * PAYOUT - (1 - best_p) * FEE
    print(f"MEJOR risk-parity: x{best_L} -> P(pasar)={best_p*100:.1f}% | "
          f"EV ilustrativo/intento = ${ev:,.0f}", flush=True)

    verdict = ("sirvió" if best_p >= 0.45 else "parcial" if best_p >= 0.30 else "no sirvió")

    ef = go.Figure()
    ef.add_trace(go.Scatter(x=levs, y=[res_rp[L]["P_pass"]*100 for L in levs],
                            name="Risk parity", line=dict(color="#2ecc71")))
    ef.add_trace(go.Scatter(x=levs, y=[res_ew[L]["P_pass"]*100 for L in levs],
                            name="Equal weight", line=dict(color="#4da3ff")))
    ef.add_trace(go.Scatter(x=levs, y=[res_rp[L]["P_bust_dd"]*100 for L in levs],
                            name="RP bust por DD", line=dict(color="#e74c3c", dash="dot")))
    ef.update_layout(title="P(pasar) vs leverage: Risk parity vs Equal weight",
                     xaxis_title="leverage", yaxis_title="probabilidad (%)")

    equity = (1 + rp).cumprod() * 10000
    metrics = {"P pasar (%)": round(best_p*100, 1), "Mejor leverage": int(best_L),
               "EV ilustrativo intento ($)": round(ev, 0),
               "Sharpe Ratio": round(sh_rp, 3), "Sharpe equal-weight": round(sh_ew, 3),
               "P bust DD (%)": round(res_rp[best_L]["P_bust_dd"]*100, 1), "Total Trades": 0}
    log_experiment_equity(
        name="Risk parity + sizing optimo v10", family="risk",
        description=("Sistema base risk-parity (pesos inversos a la vol, sin lookahead) + barrido de "
                     "leverage en el simulador de challenge para maximizar P(pasar). Compara vs "
                     "equal-weight (#9). Incluye EV ilustrativo por intento. Objetivo: cobrar de prop firms."),
        params={"weighting": "risk_parity_60d", "leverages": levs, "fee": FEE, "payout": PAYOUT,
                "profit_target": 0.10, "daily_loss": 0.05, "max_dd": 0.10},
        equity=equity, metrics=metrics, extra_fig=ef, verdict=verdict,
        notes=(f"RP mejor P(pasar)={best_p*100:.1f}% a x{best_L} (Sharpe RP {sh_rp:.2f} vs EW {sh_ew:.2f}). "
               f"EV ilustrativo/intento=${ev:,.0f} (OPTIMISTA: asume cobrar un payout en la fase fondeada; "
               f"modelar esa fase es el siguiente paso). El dinero = sizing + disciplina, no alfa."))
    print("experimento #10 registrado", flush=True)


if __name__ == "__main__":
    main()
