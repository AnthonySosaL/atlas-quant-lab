"""
EXPERIMENTOS #18-#20 — variantes sobre la linea ganadora (filtro macro #16).
Todas con reglas A PRIORI, periodo 2014-2024 (4 crisis), reglas FTMO, costes implicitos
en la friccion diaria del rebalanceo (igual que #16 para comparacion limpia).
  #18 ROTACION DEFENSIVA: en risk-off, en vez de flat -> 50% oro + 50% yen (lev x2).
  #19 LEVERAGE GRADUADO: risk-on con VIX<16 -> x5; si no -> x3; risk-off flat.
  #20 TREND LONG/SHORT: pesos risk-parity con el SIGNO del momentum 120d; filtro macro.
Baseline a batir (#16): long-only filtrado x3 -> Sharpe 1.23, +267%, sobrevive todo.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from risk import RiskManager
from regime import risk_off_series
from exp_macro16_validate import load_long
from experiment_logger import log_experiment_equity

MACRO = r"D:\ATLAS\data\macro\macro.parquet"


def engine(panel, rets, weight_at, lev_at):
    rm = RiskManager()
    curve = {}
    start = config.VOL_WINDOW + 1
    for t in range(start, len(panel)):
        rm.start_day()
        w = weight_at(t)
        lev = lev_at(t)
        r = 0.0 if lev == 0 else float((w * rets.iloc[t]).sum()) * lev
        rm.update(r)
        curve[panel.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm


def evaluate(eq, rm):
    ret = (eq.iloc[-1] / config.INITIAL_BALANCE - 1) * 100
    d = eq.pct_change()
    sh = d.mean() / d.std() * np.sqrt(252) if d.std() else np.nan
    mdd = (eq / eq.cummax() - 1).min() * 100
    yr = eq.groupby(eq.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
    return ret, sh, mdd, yr


def main():
    panel = load_long()
    rets = panel.pct_change()
    ro = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    vix = pd.read_parquet(MACRO)["VIX"]
    vix.index = vix.index.normalize()
    vix = vix.reindex(panel.index, method="ffill").to_numpy()

    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)          # pesos risk-parity (fila t = datos hasta t)
    sgn = np.sign(np.log(panel).diff(120)).fillna(0.0)          # signo momentum 120d
    cols = panel.columns
    defensive = pd.Series(0.0, index=cols)
    if "XAUUSD" in cols:
        defensive["XAUUSD"] = 0.5
    if "USDJPY" in cols:
        defensive["USDJPY"] = -0.5                              # short USDJPY = long yen

    variants = {
        "Rotacion defensiva oro+yen v18": dict(
            w=lambda t: defensive if ro[t] else rp.iloc[t - 1],
            lev=lambda t: 2.0 if ro[t] else 3.0,
            desc=("En risk-off rota a refugios (50% oro, 50% yen via short USDJPY) a x2 en vez de "
                  "quedar flat; en risk-on igual que #16 (risk parity x3). Flight-to-quality clasico."),
            params={"defensa": "XAU 0.5 / JPY 0.5", "lev_on": 3, "lev_off": 2}),
        "Leverage graduado por VIX v19": dict(
            w=lambda t: rp.iloc[t - 1],
            lev=lambda t: 0.0 if ro[t] else (5.0 if vix[t] < 16 else 3.0),
            desc=("Risk-on: x5 si VIX<16 (mercado muy calmo), x3 si no; risk-off flat. Acelera el "
                  "challenge solo cuando el riesgo de crash es minimo. Umbrales a priori."),
            params={"vix_calmo": 16, "lev_calmo": 5, "lev_normal": 3}),
        "Trend long-short filtrado v20": dict(
            w=lambda t: rp.iloc[t - 1] * sgn.iloc[t - 1],
            lev=lambda t: 0.0 if ro[t] else 3.0,
            desc=("Pesos risk-parity multiplicados por el SIGNO del momentum 120d (permite cortos), "
                  "con filtro macro x3. ¿Ayudan los cortos en años bajistas?"),
            params={"momentum": "signo 120d", "lev": 3}),
    }

    results = {}
    for name, v in variants.items():
        eq, rm = engine(panel, rets, v["w"], v["lev"])
        ret, sh, mdd, yr = evaluate(eq, rm)
        pos_years = (yr > 0).mean() * 100
        results[name] = (eq, rm, ret, sh, mdd, yr)
        print(f"{name}: vivo={rm.alive} ret={ret:+.0f}% Sharpe={sh:.2f} MaxDD={mdd:.1f}% "
              f"años+={pos_years:.0f}%", flush=True)
        print("   por año: " + " ".join(f"{y}:{v_:+.0f}%" for y, v_ in yr.items()), flush=True)

        verdict = ("sirvió" if rm.alive and sh > 1.23
                   else "parcial" if rm.alive and sh > 0.9 else "no sirvió")
        ef = go.Figure()
        ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                            marker_color=["#2ecc71" if x > 0 else "#e74c3c" for x in yr.values]))
        ef.update_layout(title=f"Retorno por año — {name}", xaxis_title="año", yaxis_title="%")
        log_experiment_equity(
            name=name, family="bot",
            description=v["desc"] + " Periodo 2014-2024 (4 crisis), reglas FTMO.",
            params=v["params"],
            equity=eq,
            metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                     "Anos positivos (%)": round(pos_years, 0), "Sobrevivio": rm.alive,
                     "Total Trades": int(len(eq))},
            extra_fig=ef, verdict=verdict,
            notes=(f"vs baseline #16 (Sharpe 1.23, +267%). Sobrevive={rm.alive}, Sharpe={sh:.2f}. "
                   f"Por año: " + ", ".join(f"{y}: {v_:+.1f}%" for y, v_ in yr.items())))
    print("experimentos #18-#20 registrados", flush=True)


if __name__ == "__main__":
    main()
