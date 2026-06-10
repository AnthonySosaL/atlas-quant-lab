"""
EXPERIMENTO #5 — TIME-SERIES MOMENTUM DE CARTERA + VOLATILITY SCALING.
Moskowitz, Ooi & Pedersen (2012): el edge de TSMOM aparece sobre una CARTERA
diversificada, y la critica del vol-scaling dice que dimensionar por riesgo aporta
gran parte del alpha. Aqui: 15 instrumentos (FX+metales+indices+energia),
señal = signo del retorno de LOOKBACK dias, tamaño ~ target_vol / vol_realizada.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ml_utils import probabilistic_sharpe_ratio
from experiment_logger import log_experiment_equity

BASKET_DIR = r"D:\ATLAS\data\basket"
LOOKBACK, VOLWIN = 120, 60
TARGET_VOL = 0.10 / np.sqrt(252)   # 10% anual objetivo por instrumento
CLIP, COST_RATE, PPY = 3.0, 0.0002, 252


def load_panel():
    closes = {}
    for f in glob.glob(os.path.join(BASKET_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[~panel.index.duplicated()].ffill().dropna()
    return panel


def sharpe(net):
    return np.nan if net.std() == 0 else net.mean() / net.std() * np.sqrt(PPY)


def main():
    panel = load_panel()
    rets = np.log(panel).diff()
    vol = rets.rolling(VOLWIN).std()
    signal = np.sign(np.log(panel).diff(LOOKBACK))

    start = max(LOOKBACK, VOLWIN) + 1
    rets, vol, signal, panel = rets.iloc[start:], vol.iloc[start:], signal.iloc[start:], panel.iloc[start:]

    def build_net(sign_df):
        w = (sign_df * (TARGET_VOL / vol)).clip(-CLIP, CLIP)
        pos = w.shift(1)
        gross = (pos * rets).mean(axis=1)
        cost = (pos.diff().abs() * COST_RATE).mean(axis=1)
        return (gross - cost).dropna()

    net = build_net(signal)
    equity = 10000 * (1 + net).cumprod()
    bench = 10000 * (1 + rets.mean(axis=1).reindex(net.index).fillna(0)).cumprod()

    dd = equity / equity.cummax() - 1
    maxdd = dd.min() * 100
    total_ret = (equity.iloc[-1] / equity.iloc[0] - 1) * 100
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (PPY / len(net)) - 1
    shp = sharpe(net)
    sortino = np.nan if net[net < 0].std() == 0 else net.mean() / net[net < 0].std() * np.sqrt(PPY)
    calmar = cagr / abs(maxdd / 100) if maxdd != 0 else np.nan
    pf = net[net > 0].sum() / abs(net[net < 0].sum()) if net[net < 0].sum() != 0 else np.nan
    n_flips = int((np.sign(signal).fillna(0).diff().abs() > 0).sum().sum())
    _, psr = probabilistic_sharpe_ratio(net)

    # MCPT: permutar la señal de cada instrumento en el tiempo
    rng = np.random.default_rng(42)
    sig_vals = signal.to_numpy()
    cnt, NP = 0, 300
    for _ in range(NP):
        perm = np.apply_along_axis(rng.permutation, 0, sig_vals)
        ps = build_net(pd.DataFrame(perm, index=signal.index, columns=signal.columns))
        if sharpe(ps) >= shp:
            cnt += 1
    pval = (cnt + 1) / (NP + 1)

    verdict = ("sirvió" if (pval < 0.05 and (psr or 0) > 0.95 and shp > 0.245)
               else "parcial" if ((psr or 0) > 0.7 or pval < 0.2) else "no sirvió")
    metrics = {"Total Return [%]": total_ret, "Sharpe Ratio": shp, "Sortino Ratio": sortino,
               "Calmar Ratio": calmar, "Max Drawdown [%]": maxdd, "Profit Factor": pf,
               "Total Trades": n_flips, "CAGR [%]": cagr * 100, "PSR": psr, "MCPT p": pval}
    print(f"Sharpe={shp:.3f} Ret={total_ret:.1f}% MaxDD={maxdd:.1f}% PSR={psr:.3f} MCPT_p={pval:.3f} -> {verdict}", flush=True)

    netexp = signal.sum(axis=1).reindex(net.index)
    ef = go.Figure()
    ef.add_trace(go.Scatter(x=netexp.index, y=netexp.values, name="long - short",
                            line=dict(color="#e3b341")))
    ef.update_layout(title="Exposicion neta del basket (nº long - short)",
                     xaxis_title="Fecha", yaxis_title="neto")
    weights = (signal * (TARGET_VOL / vol)).clip(-CLIP, CLIP).round(3)

    log_experiment_equity(
        name="TSMOM cartera 15 activos v5", family="trend",
        description=("Time-series momentum DE CARTERA (Moskowitz et al. 2012) sobre 15 instrumentos "
                     "(FX majors + metales + indices + energia) con VOLATILITY SCALING (risk parity). "
                     "Señal = signo del retorno de 120 dias; tamaño ~ target_vol/vol_realizada. Costes incluidos."),
        params={"instrumentos": list(panel.columns), "lookback": LOOKBACK, "vol_win": VOLWIN,
                "target_vol_anual": 0.10, "clip": CLIP, "cost_rate": COST_RATE, "bars": int(len(net))},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=weights, benchmark=bench,
        verdict=verdict,
        notes=(f"Sharpe={shp:.3f}, PSR={psr:.3f}, MCPT p={pval:.3f}, MaxDD={maxdd:.1f}%. "
               "Fuente: Moskowitz, Ooi & Pedersen (2012) + critica de volatility scaling. "
               "Diversificacion + vol scaling = lo que la literatura valida."))
    print("experimento #5 registrado", flush=True)


if __name__ == "__main__":
    main()
