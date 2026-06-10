"""Forward-test en PAPEL del bot ATLAS sobre datos historicos reales (un solo camino).
Valida que la logica desplegable (estrategia + gestion de riesgo) se comporta sana ANTES de
conectar MT5. Registra el resultado en el dashboard.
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
from experiment_logger import log_experiment_equity


def load_panel():
    closes = {}
    for f in glob.glob(os.path.join(config.DATA_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if name in config.INSTRUMENTS:
            closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    return panel[~panel.index.duplicated()].ffill().dropna()


def run():
    panel = load_panel()
    rets = panel.pct_change()
    rm = RiskManager()
    curve = {}
    levs = []
    for t in range(config.VOL_WINDOW + 1, len(panel)):
        rm.start_day()
        w = strategy.target_weights(panel.iloc[:t])              # pesos risk-parity (datos hasta t-1)
        lev = strategy.vol_target_leverage(panel.iloc[:t], w)    # leverage DINAMICO (vol targeting)
        levs.append(lev)
        day_ret = float((w * rets.iloc[t]).sum()) * lev          # aplicado al retorno de hoy
        rm.update(day_ret)
        curve[panel.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm, (float(np.mean(levs)) if levs else 0.0)


def main():
    eq, rm, avg_lev = run()
    ret_pct = (eq.iloc[-1] / config.INITIAL_BALANCE - 1) * 100
    daily = eq.pct_change()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() else float("nan")
    maxdd = (eq / eq.cummax() - 1).min() * 100
    print(f"vol-target | leverage medio=x{avg_lev:.2f} | sobrevivio={rm.alive} ({rm.reason}) | "
          f"retorno={ret_pct:.1f}% Sharpe={sharpe:.2f} MaxDD={maxdd:.1f}% "
          f"| ultimo dia: {eq.index[-1].date()}", flush=True)

    dd = (eq / eq.cummax() - 1) * 100
    ef = go.Figure()
    ef.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown %", line=dict(color="#e74c3c")))
    ef.add_hline(y=-config.MAX_DRAWDOWN * 100, line_dash="dash", line_color="#888")
    ef.update_layout(title="Drawdown del bot (paper, funded x2) — línea = límite −10%",
                     xaxis_title="Fecha", yaxis_title="DD %")

    verdict = "sirvió" if rm.alive and sharpe > 0 else "parcial" if rm.alive else "no sirvió"
    metrics = {"Total Return [%]": ret_pct, "Sharpe Ratio": sharpe, "Max Drawdown [%]": maxdd,
               "Sobrevivio": rm.alive, "Razon fin": rm.reason, "Leverage medio": round(avg_lev, 2),
               "Total Trades": int(len(eq))}
    log_experiment_equity(
        name="Bot ATLAS vol-target paper v14", family="bot",
        description=("Forward-test en papel del bot con VOLATILITY TARGETING (leverage dinamico = "
                     "vol objetivo / vol realizada -> baja exposicion en crashes) + risk-parity long + "
                     "reglas FTMO, sobre el basket 2019-2024. Un solo camino historico real."),
        params={"target_vol": config.TARGET_VOL, "max_leverage": config.MAX_LEVERAGE,
                "leverage_medio": round(avg_lev, 2), "instrumentos": config.INSTRUMENTS,
                "vol_window": config.VOL_WINDOW, "max_dd": config.MAX_DRAWDOWN},
        equity=eq, metrics=metrics, extra_fig=ef, verdict=verdict,
        notes=(f"Vol targeting: leverage medio x{avg_lev:.2f}. Sobrevivio={rm.alive} ({rm.reason}), "
               f"retorno {ret_pct:.1f}%, Sharpe {sharpe:.2f}, MaxDD {maxdd:.1f}%. Compara con v13 "
               f"(sin vol targeting, reventó en COVID). Modulo en D:\\ATLAS\\bot\\; falta adaptador MT5."))
    print("experimento #14 (bot vol-target) registrado", flush=True)


if __name__ == "__main__":
    main()
