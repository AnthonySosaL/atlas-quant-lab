"""
EXPERIMENTO #9 — SIMULADOR DE CHALLENGE DE PROP FIRM (gestion de riesgo).
Tras 8 pruebas: no hay alfa robusta en precio-solo. Reformulamos hacia el objetivo REAL:
dado un sistema modesto/robusto (aqui: cartera diversificada vol-targeted), simular las
REGLAS de un challenge (objetivo de beneficio, limite de perdida diaria, drawdown maximo
trailing, limite de tiempo) y estimar por Monte Carlo la PROBABILIDAD DE PASAR segun la
agresividad (leverage). Honesto: cuantifica la dificultad real (recordatorio: ~7% cobran).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from experiment_logger import log_experiment_equity

BASKET_DIR = r"D:\ATLAS\data\basket"

# Reglas tipo FTMO (1 fase)
PROFIT_TARGET = 0.10
DAILY_LOSS = 0.05
MAX_DD = 0.10
MAX_DAYS = 60
MIN_DAYS = 4


def basket_returns():
    closes = {}
    for f in glob.glob(os.path.join(BASKET_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[~panel.index.duplicated()].ffill().dropna()
    return panel.pct_change().mean(axis=1).dropna()   # cartera equal-weight, long-only


def simulate(r, leverage, n_sims=4000, block=5, seed=0):
    rng = np.random.default_rng(seed)
    r = np.asarray(r, dtype="float64")
    n = len(r)
    passes = bust_dd = bust_daily = timeout = 0
    days_pass = []
    for _ in range(n_sims):
        eq = peak = 1.0
        day = 0
        outcome = None
        while day < MAX_DAYS and outcome is None:
            start = rng.integers(0, n)
            blk = r[start:start + block]
            if len(blk) < block:
                blk = np.concatenate([blk, r[:block - len(blk)]])
            for ret in blk:
                day += 1
                eq0 = eq
                eq *= (1 + ret * leverage)
                if eq / eq0 - 1 <= -DAILY_LOSS:
                    outcome = "daily"; break
                peak = max(peak, eq)
                if eq / peak - 1 <= -MAX_DD:
                    outcome = "dd"; break
                if eq - 1 >= PROFIT_TARGET and day >= MIN_DAYS:
                    outcome = "pass"; days_pass.append(day); break
                if day >= MAX_DAYS:
                    break
        if outcome == "pass":
            passes += 1
        elif outcome == "dd":
            bust_dd += 1
        elif outcome == "daily":
            bust_daily += 1
        else:
            timeout += 1
    return {"P_pass": passes / n_sims, "P_bust_dd": bust_dd / n_sims,
            "P_bust_daily": bust_daily / n_sims, "P_timeout": timeout / n_sims,
            "avg_days_to_pass": float(np.mean(days_pass)) if days_pass else None}


def main():
    r = basket_returns()
    ann_vol = r.std() * np.sqrt(252) * 100
    ann_sharpe = r.mean() / r.std() * np.sqrt(252)
    print(f"Estrategia base (cartera equal-weight): vol anual={ann_vol:.1f}%, Sharpe={ann_sharpe:.2f}", flush=True)

    levs = [1, 2, 3, 4, 6, 8]
    rows = []
    for L in levs:
        res = simulate(r, L)
        res["leverage"] = L
        rows.append(res)
        print(f"  leverage x{L}: P(pasar)={res['P_pass']*100:5.1f}%  "
              f"P(bust DD)={res['P_bust_dd']*100:5.1f}%  P(bust diario)={res['P_bust_daily']*100:5.1f}%  "
              f"P(timeout)={res['P_timeout']*100:5.1f}%", flush=True)
    rt = pd.DataFrame(rows).set_index("leverage")
    best = rt["P_pass"].idxmax()
    best_p = rt.loc[best, "P_pass"] * 100

    verdict = ("sirvió" if best_p >= 40 else "parcial" if best_p >= 20 else "no sirvió")
    print(f"MEJOR: leverage x{best} -> P(pasar)={best_p:.1f}% -> {verdict}", flush=True)

    # grafico P(pasar) vs leverage
    ef = go.Figure()
    ef.add_trace(go.Scatter(x=rt.index, y=rt["P_pass"] * 100, name="P(pasar)", line=dict(color="#2ecc71")))
    ef.add_trace(go.Scatter(x=rt.index, y=rt["P_bust_dd"] * 100, name="P(bust por drawdown)", line=dict(color="#e74c3c")))
    ef.update_layout(title="Probabilidad de pasar el challenge vs agresividad (leverage)",
                     xaxis_title="leverage", yaxis_title="probabilidad (%)")

    equity = (1 + r).cumprod() * 10000  # equity historica de la cartera base
    metrics = {"P pasar (%)": round(best_p, 1), "Mejor leverage": int(best),
               "Vol anual base (%)": round(ann_vol, 1), "Sharpe base": round(ann_sharpe, 3),
               "P bust drawdown (%)": round(rt.loc[best, "P_bust_dd"] * 100, 1),
               "Total Trades": 0, "Sharpe Ratio": round(ann_sharpe, 3)}
    log_experiment_equity(
        name="Simulador prop-firm (cartera) v9", family="risk",
        description=("Monte Carlo del challenge tipo FTMO (objetivo 10%, perdida diaria 5%, "
                     "drawdown max 10%, 60 dias) sobre una cartera diversificada equal-weight, "
                     "barriendo el leverage. Reformula el proyecto hacia el objetivo real: "
                     "probabilidad de PASAR bajo reglas reales, no buscar alfa magica."),
        params={"profit_target": PROFIT_TARGET, "daily_loss": DAILY_LOSS, "max_dd": MAX_DD,
                "max_days": MAX_DAYS, "leverages": levs, "n_sims": 4000, "block": 5},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=rt.round(4), verdict=verdict,
        notes=(f"Mejor P(pasar)={best_p:.1f}% con leverage x{best}. Estrategia base Sharpe {ann_sharpe:.2f}. "
               "Honesto: sin alfa real, pasar depende de agresividad vs reglas de DD. "
               "Recordatorio: ~7% de los traders cobran (FPFX)."))
    print("experimento #9 registrado", flush=True)


if __name__ == "__main__":
    main()
