"""
EXPERIMENTO #6 — OPENING RANGE BREAKOUT de sesion (Londres/NY) en EUR/USD M1.
Edge intradia clasico (volatility expansion al abrir sesion):
  - Rango asiatico = high/low entre 00:00 y 07:00 UTC.
  - En la sesion (07:00-16:00 UTC): si el precio rompe el rango -> entra en la direccion del breakout.
  - Stop = lado opuesto del rango; Take-profit = 1x rango; salida por tiempo al cierre de sesion.
  - 1 trade por dia. Parametros FIJOS a priori (no ajustados en los datos).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml_utils import probabilistic_sharpe_ratio
from experiment_logger import log_experiment_equity

RAW = r"D:\ATLAS\data\raw"
FEES, SLIPPAGE = 0.00007, 0.00002
ASIA_END = 7      # 00:00-07:00 UTC rango
SESS_END = 16     # 07:00-16:00 UTC ventana de trading
TP_MULT = 1.0     # take-profit = 1x rango


def load_m1():
    dfs = [pd.read_parquet(f) for f in sorted(glob.glob(f"{RAW}/EURUSD_M1_*.parquet"))]
    df = pd.concat(dfs).sort_index()
    df = df[~df.index.duplicated()]
    return df


def main():
    df = load_m1()
    hour = df.index.hour
    date = df.index.normalize()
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
        H = g["high"].to_numpy(); L = g["low"].to_numpy(); C = g["close"].to_numpy()
        n = len(g)
        in_trade = False; direction = 0; entry = sl = tp = 0.0; exit_price = None
        for i in range(n):
            if not in_trade:
                if H[i] >= ah:
                    direction, entry, sl, tp = 1, ah, al, ah + TP_MULT * rng
                    in_trade = True; continue
                elif L[i] <= al:
                    direction, entry, sl, tp = -1, al, ah, al - TP_MULT * rng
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
                exit_price = C[n - 1]  # salida por tiempo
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
    dd = (equity / equity.cummax() - 1)
    maxdd = dd.min() * 100
    pf = r[r > 0].sum() / abs(r[r < 0].sum()) if r[r < 0].sum() != 0 else np.nan
    _, psr = probabilistic_sharpe_ratio(r)

    # benchmark: buy&hold EUR/USD (cierre diario)
    dclose = df["close"].resample("1D").last().dropna()
    bench = 10000 * (dclose / dclose.iloc[0])
    bh_ret = np.log(dclose).diff().dropna()
    bh_sharpe = bh_ret.mean() / bh_ret.std() * np.sqrt(252)

    verdict = ("sirvió" if (psr or 0) > 0.95 and sharpe > 0.245 and sharpe > bh_sharpe
               else "parcial" if (psr or 0) > 0.7 else "no sirvió")
    print(f"trades={n_trades} win={win:.1f}% Sharpe={sharpe:.3f} (B&H {bh_sharpe:.3f}) "
          f"Ret={total_ret:.1f}% MaxDD={maxdd:.1f}% PSR={psr:.3f} -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Histogram(x=r.values, nbinsx=60, marker_color="#4da3ff"))
    ef.update_layout(title="Distribucion de retornos por trade (ORB sesion)",
                     xaxis_title="retorno por trade", yaxis_title="frecuencia")

    metrics = {"Total Return [%]": total_ret, "Sharpe Ratio": sharpe, "Max Drawdown [%]": maxdd,
               "Win Rate [%]": win, "Profit Factor": pf, "Total Trades": n_trades,
               "PSR": psr, "Benchmark Sharpe": bh_sharpe}
    log_experiment_equity(
        name="ORB sesion Londres-NY v6", family="intraday",
        description=("Opening Range Breakout: rango asiatico (00:00-07:00 UTC), breakout en la "
                     "sesion Londres/NY (07:00-16:00), SL al lado opuesto, TP=1x rango, salida por "
                     "tiempo. 1 trade/dia, EUR/USD M1, costes incluidos. Parametros fijos a priori."),
        params={"asia_end": ASIA_END, "sess_end": SESS_END, "tp_mult": TP_MULT,
                "fees": FEES, "slippage": SLIPPAGE, "trades": n_trades},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=tr.round(5), benchmark=bench,
        verdict=verdict,
        notes=(f"Sharpe={sharpe:.3f} vs Buy&Hold {bh_sharpe:.3f}. Win={win:.1f}%, PSR={psr:.3f}. "
               "Edge intradia de sesion (volatility expansion al abrir Londres/NY). "
               "Primer enfoque NO direccional-por-ML: estructura horaria del mercado."))
    print("experimento #6 registrado", flush=True)


if __name__ == "__main__":
    main()
