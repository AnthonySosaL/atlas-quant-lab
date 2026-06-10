"""
EXPERIMENTO #24 — REGIMEN SUPERVISADO v2 ("residual learning" sobre el filtro manual).
Iteracion sobre el fallo de #23: predecir crashes desde cero es casi imposible (eventos
raros). Aqui el modelo recibe EL FILTRO MANUAL COMO FEATURE + macro, con balanceo de
clases y umbral ADAPTATIVO (percentil 75 de su propia p en ventana pasada). Solo tiene
que refinar la regla probada, no inventarla. Ademas: sin señal -> FLAT (bug de #23 fixed).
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
from ml_regime import build_features, make_labels
from experiment_logger import log_experiment_equity


def get_signal():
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
    manual = risk_off_series().reindex(X.index, method="ffill").fillna(False)
    X["manual_filter"] = manual.astype(int)          # la regla probada, como feature
    y = make_labels(ew.reindex(X.index))
    data = X.join(y.rename("y")).dropna()
    Xd, yd = data.drop(columns=["y"]), data["y"]

    BURN, REFIT, EMB = 750, 126, 10
    n = len(Xd)
    pbad = np.full(n, np.nan)
    model = None
    spw = max(1.0, (1 - yd.mean()) / max(yd.mean(), 1e-9))   # balanceo de clases
    for t in range(BURN, n):
        if model is None or (t - BURN) % REFIT == 0:
            model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                  eval_metric="logloss", scale_pos_weight=spw, n_jobs=-1)
            model.fit(Xd.iloc[:t - EMB], yd.iloc[:t - EMB])
        pbad[t] = model.predict_proba(Xd.iloc[t - 1:t])[0, 1]
    ps = pd.Series(pbad, index=Xd.index)
    thr = ps.rolling(500).quantile(0.75)             # umbral adaptativo (percentil propio)
    ro_ml = (ps > thr)
    ro_ml[ps.isna() | thr.isna()] = True             # sin señal -> CAUTO (flat)  [fix #23]
    fi = pd.Series(model.feature_importances_, index=Xd.columns).sort_values(ascending=False)
    return ro_ml, fi


def run_eval(label, panel, ro_ml):
    rets = panel.pct_change()
    manual = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    ml = ro_ml.reindex(panel.index, method="ffill").fillna(True).to_numpy()
    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    out = {}
    for name, ro in [("manual", manual), ("ML v2", ml)]:
        eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1],
                        lambda t, ro=ro: 0.0 if ro[t] else 3.0)
        ret, sh, mdd, yr = evaluate(eq, rm)
        out[name] = (ret, sh, mdd, rm.alive, eq, yr)
        print(f"[{label}] {name:8s} | vivo={str(rm.alive):5s} ret={ret:+6.0f}% "
              f"Sharpe={sh:5.2f} MaxDD={mdd:6.1f}% flat={int(ro[config.VOL_WINDOW+1:].sum())}", flush=True)
    return out


def main():
    ro_ml, fi = get_signal()
    print("importancia de features:\n" + fi.round(3).to_string(), flush=True)
    modern = run_eval("2014-2024", load_long(), ro_ml)
    early = run_eval("2007-2013", load_early(), ro_ml)

    ret, sh, mdd, alive, eq, yr = modern["ML v2"]
    _, sh_e, _, alive_e, _, _ = early["ML v2"]
    verdict = ("sirvió" if alive and alive_e and sh > 1.23
               else "parcial" if alive and sh > 0.9 else "no sirvió")
    ef = go.Figure()
    ef.add_trace(go.Bar(x=fi.index.tolist(), y=fi.values.tolist(), marker_color="#4da3ff"))
    ef.update_layout(title="Importancia de features (ultimo refit)", xaxis_title="", yaxis_title="importancia")
    log_experiment_equity(
        name="Regimen supervisado v2 residual v24", family="ml",
        description=("v2 del regimen supervisado: filtro manual como FEATURE (residual learning), "
                     "balanceo de clases, umbral adaptativo (perc.75 propio), sin-señal=flat. "
                     "Walk-forward + embargo. Vara: manual 1.23/1.06."),
        params={"modelo": "XGB d3 n200 spw", "umbral": "perc75 rolling 500", "features+": "manual_filter"},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe OOS 07-13": sh_e, "Sobrevivio ambos": bool(alive and alive_e),
                 "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=verdict,
        notes=("2014-24: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in modern.items()) +
               " /// 2007-13: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in early.items()) +
               f" /// top features: {', '.join(fi.index[:4])}"))
    print("experimento #24 registrado", flush=True)


if __name__ == "__main__":
    main()
