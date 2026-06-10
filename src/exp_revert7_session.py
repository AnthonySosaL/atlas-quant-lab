"""
EXPERIMENTO #7 — SESSION MEAN-REVERSION (fade) en EUR/USD M1.
Motivado por #6: el breakout pierde significativamente (PSR=0.009) -> EUR/USD revierte
intradia (los FX majors mean-revierten, al reves que los indices). Aqui FADEAMOS:
  - Si el precio toca el high del rango asiatico -> SHORT (esperando reversion al medio).
  - Si toca el low -> LONG.
  - TP = medio del rango (0.5x), SL = 0.5x mas alla del extremo (R:R ~ 1:1). Salida por tiempo.
Parametros fijos a priori. NO es solo "voltear #6" (TP/SL son distintos: target=reversion al medio).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml_utils import probabilistic_sharpe_ratio
from experiment_logger import log_experiment_equity
from exp_orb6_session import load_m1

FEES, SLIPPAGE = 0.00007, 0.00002
ASIA_END, SESS_END = 7, 16


def main():
    df = load_m1()
    hour = df.index.hour
    asia = df[hour < ASIA_END]
    sess = df[(hour >= ASIA_END) & (hour < SESS_END)].copy()
    sess["d"] = sess.index.normalize()
    arange = asia.assign(d=asia.index.normalize()).groupby("d").agg(
        ah=("high", "max"), al=("low", "min"))

    trades = []
    cost = 2 * (FEES + SLIPPAGE)
    for d, g in sess.groupby("d"):
        if d not in arange.index:
            continue
        ah = arange.at[d, "ah"]; al = arange.at[d, "al"]; rng = ah - al
        if not (rng > 0):
            continue
        mid = (ah + al) / 2.0
        H = g["high"].to_numpy(); L = g["low"].to_numpy(); C = g["close"].to_numpy()
        n = len(g)
        in_trade = False; direction = 0; entry = sl = tp = 0.0; exit_price = None
        for i in range(n):
            if not in_trade:
                if H[i] >= ah:           # toca el techo -> FADE short
                    direction, entry, tp, sl = -1, ah, mid, ah + 0.5 * rng
                    in_trade = True; continue
                elif L[i] <= al:         # toca el piso -> FADE long
                    direction, entry, tp, sl = 1, al, mid, al - 0.5 * rng
                    in_trade = True; continue
            else:
                if direction == 1:
                    if L[i] <= sl: exit_price = sl; break
                    if H[i] >= tp: exit_price = tp; break
                else:
                    if H[i] >= sl: exit_price = sl; break
                    if L[i] <= tp: exit_price = tp; break
        if in_trade:
            if exit_price is None:
                exit_price = C[n - 1]
            ret = direction * (exit_price - entry) / entry - cost
            trades.append({"date": d, "dir": direction, "entry": entry,
                           "exit": exit_price, "ret": ret})

    tr = pd.DataFrame(trades).set_index("date")
    r = tr["ret"]
    equity = 10000 * (1 + r).cumprod()
    n_trades = len(tr)
    win = (r > 0).mean() * 100
    total_ret = (equity.iloc[-1] / 10000 - 1) * 100
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan
    maxdd = (equity / equity.cummax() - 1).min() * 100
    pf = r[r > 0].sum() / abs(r[r < 0].sum()) if r[r < 0].sum() != 0 else np.nan
    _, psr = probabilistic_sharpe_ratio(r)
    # gross (sin costes) para honestidad
    r_gross = tr["dir"] * (tr["exit"] - tr["entry"]) / tr["entry"]
    sharpe_gross = r_gross.mean() / r_gross.std() * np.sqrt(252) if r_gross.std() else np.nan

    verdict = ("sirvió" if (psr or 0) > 0.95 and sharpe > 0.245
               else "parcial" if (psr or 0) > 0.7 else "no sirvió")
    print(f"trades={n_trades} win={win:.1f}% Sharpe={sharpe:.3f} (gross {sharpe_gross:.3f}) "
          f"Ret={total_ret:.1f}% MaxDD={maxdd:.1f}% PSR={psr:.3f} -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Histogram(x=r.values, nbinsx=60, marker_color="#2ecc71"))
    ef.update_layout(title="Distribucion de retornos por trade (reversion de sesion)",
                     xaxis_title="retorno por trade", yaxis_title="frecuencia")
    metrics = {"Total Return [%]": total_ret, "Sharpe Ratio": sharpe, "Max Drawdown [%]": maxdd,
               "Win Rate [%]": win, "Profit Factor": pf, "Total Trades": n_trades,
               "PSR": psr, "Sharpe sin costes": sharpe_gross}
    log_experiment_equity(
        name="Reversion de sesion (fade) v7", family="intraday",
        description=("Mean-reversion intradia: fade del toque del rango asiatico hacia el medio. "
                     "Motivado por #6 (el breakout pierde significativo -> EUR/USD revierte). "
                     "TP=medio del rango, SL=0.5x mas alla. EUR/USD M1, costes, parametros fijos."),
        params={"asia_end": ASIA_END, "sess_end": SESS_END, "tp": "medio", "sl_mult": 0.5,
                "fees": FEES, "slippage": SLIPPAGE, "trades": n_trades},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=tr.round(5),
        verdict=verdict,
        notes=(f"Sharpe={sharpe:.3f} (sin costes {sharpe_gross:.3f}), win={win:.1f}%, PSR={psr:.3f}. "
               "Test de la hipotesis de reversion intradia en FX majors."))
    print("experimento #7 registrado", flush=True)


if __name__ == "__main__":
    main()
