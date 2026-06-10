"""
EXPERIMENTO #25 — ML para SIZING con proteccion manual INTACTA.
Leccion de #23/#24: el ML no puede predecir crashes (pocos ejemplos). Nuevo rol:
el filtro manual sigue mandando (flat en risk-off, NUNCA se anula); el ML solo modula
el leverage DENTRO de los dias risk-on: lev = 2 + 2*p_good (rango 2x-4x, ~3x neutral).
p_good = P(retorno basket proximos 10d > +0.5%), walk-forward + embargo, features macro.
Aunque el modelo sea malo, el piso de proteccion queda igual -> no puede reventarnos.
Vara: manual fijo x3 (1.23/1.06) y la regla #19 VIX<14 (1.51 en 2014-24).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import glob
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from xgboost import XGBClassifier

import config
from regime import risk_off_series
from exp_macro16_validate import load_long
from exp_oos21_predates import load_early
from exp_variants18 import engine, evaluate
from ml_regime import build_features
from experiment_logger import log_experiment_equity


def get_pgood():
    closes = {}
    for f in glob.glob(r"D:\ATLAS\data\basket_long\*_D1.parquet"):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if name in ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "XAUUSD"]:
            closes[name] = pd.read_parquet(f)["close"]
    p = pd.DataFrame(closes).sort_index()
    p.index = p.index.normalize()
    p = p[~p.index.duplicated()].ffill().dropna()
    ew = p.pct_change().mean(axis=1)

    X = build_features(ew)
    fwd = ew.reindex(X.index).shift(-1).rolling(10).sum().shift(-9)
    y = (fwd > 0.005).astype(int)                     # etiqueta: 10d adelante > +0.5%
    data = X.join(y.rename("y")).dropna()
    Xd, yd = data.drop(columns=["y"]), data["y"]

    BURN, REFIT, EMB = 750, 126, 10
    n = len(Xd)
    pg = np.full(n, np.nan)
    model = None
    for t in range(BURN, n):
        if model is None or (t - BURN) % REFIT == 0:
            model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                  eval_metric="logloss", n_jobs=-1)
            model.fit(Xd.iloc[:t - EMB], yd.iloc[:t - EMB])
        pg[t] = model.predict_proba(Xd.iloc[t - 1:t])[0, 1]
    return pd.Series(pg, index=Xd.index)


def run_eval(label, panel, pgood):
    rets = panel.pct_change()
    manual = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    pg = pgood.reindex(panel.index, method="ffill").fillna(0.5).to_numpy()  # sin señal -> neutral 3x
    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    out = {}
    levs = {
        "manual x3 fijo": lambda t: 0.0 if manual[t] else 3.0,
        "ML sizing 2+2p": lambda t: 0.0 if manual[t] else (2.0 + 2.0 * pg[t]),
    }
    for name, lf in levs.items():
        eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1], lf)
        ret, sh, mdd, yr = evaluate(eq, rm)
        out[name] = (ret, sh, mdd, rm.alive, eq, yr)
        print(f"[{label}] {name:16s} | vivo={str(rm.alive):5s} ret={ret:+6.0f}% "
              f"Sharpe={sh:5.2f} MaxDD={mdd:6.1f}%", flush=True)
    return out


def main():
    pgood = get_pgood()
    modern = run_eval("2014-2024", load_long(), pgood)
    early = run_eval("2007-2013", load_early(), pgood)

    ret, sh, mdd, alive, eq, yr = modern["ML sizing 2+2p"]
    _, sh_e, _, alive_e, _, _ = early["ML sizing 2+2p"]
    base_sh = modern["manual x3 fijo"][1]
    verdict = ("sirvió" if alive and alive_e and sh > base_sh
               else "parcial" if alive and alive_e else "no sirvió")
    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
    ef.update_layout(title="ML sizing (proteccion manual intacta) — por año", xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="ML sizing con proteccion manual v25", family="ml",
        description=("El filtro manual manda (flat en risk-off, intocable); el ML modula el leverage "
                     "2x-4x SOLO en dias risk-on segun P(fwd 10d > +0.5%) walk-forward. El ML no puede "
                     "reventarnos, solo aportar o no. Vara: manual x3 fijo."),
        params={"lev": "2+2*p_good, flat si manual", "label": "fwd10d>+0.5%", "refit": 126},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe manual (vara)": base_sh, "Sharpe OOS 07-13": sh_e,
                 "Sobrevivio ambos": bool(alive and alive_e), "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=verdict,
        notes=("2014-24: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in modern.items()) +
               " /// 2007-13: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in early.items())))
    print("experimento #25 registrado", flush=True)


if __name__ == "__main__":
    main()
