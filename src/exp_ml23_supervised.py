"""
EXPERIMENTO #23 — REGIMEN SUPERVISADO (XGBoost walk-forward sobre features macro).
En vez de umbrales a mano (VIX>28...), el modelo APRENDE cuando viene un periodo malo
usando los datos forward-looking que probaron tener señal (VIX, credito, curva, DXY).
Honesto: walk-forward expandiente (refit 126d) + embargo 10d + features de t-1.
Vara a batir: filtro manual (Sharpe 1.23 en 2014-24; 1.06 en OOS 2007-13).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from regime import risk_off_series
from exp_macro16_validate import load_long
from exp_oos21_predates import load_early
from exp_variants18 import engine, evaluate
from ml_regime import build_features, walk_forward_proba, make_labels
from experiment_logger import log_experiment_equity


def get_pbad():
    """Señal p_bad 2007-2024 entrenada walk-forward sobre el basket 'early' (existe desde 2007)."""
    panel_full = load_early().copy()  # 7FX+oro pero solo hasta 2013; recargar 2007-2024:
    import glob, os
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
    y = make_labels(ew.reindex(X.index))
    data = X.join(y.rename("y")).dropna()
    pbad = walk_forward_proba(data.drop(columns=["y"]), data["y"])
    return pbad.dropna()


def run_eval(label, panel, pbad, thresholds=(0.4, 0.5, 0.6)):
    rets = panel.pct_change()
    ro_manual = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    pb = pbad.reindex(panel.index, method="ffill")
    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    results = {}
    eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1],
                    lambda t: 0.0 if ro_manual[t] else 3.0)
    results["manual"] = evaluate(eq, rm)[:3] + (rm.alive, eq)
    for th in thresholds:
        rovec = (pb > th).fillna(True).to_numpy()   # sin señal -> precaucion (flat)
        eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1],
                        lambda t, rv=rovec: 0.0 if rv[t] else 3.0)
        results[f"ML p>{th}"] = evaluate(eq, rm)[:3] + (rm.alive, eq)
    # graduado: exposicion continua 3*(1-p)
    pbv = pb.fillna(1.0).to_numpy()
    eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1],
                    lambda t: max(0.0, 3.0 * (1.0 - pbv[t])))
    results["ML graduado 3(1-p)"] = evaluate(eq, rm)[:3] + (rm.alive, eq)

    for k, (ret, sh, mdd, alive, _) in results.items():
        print(f"[{label}] {k:18s} | vivo={str(alive):5s} ret={ret:+6.0f}% Sharpe={sh:5.2f} MaxDD={mdd:6.1f}%", flush=True)
    return results


def main():
    pbad = get_pbad()
    print(f"señal walk-forward: {pbad.index.min().date()} -> {pbad.index.max().date()}", flush=True)
    modern = run_eval("2014-2024", load_long(), pbad)
    early = run_eval("2007-2013", load_early(), pbad)

    best_key = max((k for k in modern if k != "manual"), key=lambda k: modern[k][1])
    ret, sh, mdd, alive, eq = modern[best_key]
    ret_e, sh_e, mdd_e, alive_e, _ = early.get(best_key, early["manual"])
    verdict = ("sirvió" if alive and sh > 1.23 and alive_e
               else "parcial" if alive and sh > 1.0 else "no sirvió")
    yr = eq.groupby(eq.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
    ef.update_layout(title=f"Regimen supervisado ({best_key}) — por año", xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="Regimen supervisado XGB walk-forward v23", family="ml",
        description=("XGBoost walk-forward (refit 126d, embargo 10d, features de t-1) aprende a "
                     "predecir periodos malos (fwd 10d < -1%) con features macro forward-looking "
                     "(VIX, credito, curva TNX-IRX, DXY, vol/mom del basket). Flat si p>umbral. "
                     "Comparado contra el filtro manual en 2014-24 y OOS 2007-13."),
        params={"modelo": "XGBClassifier d3 n200", "label": "fwd10d<-1%", "burn": 750,
                "refit": 126, "embargo": 10, "mejor_variante": best_key},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe manual (vara)": modern["manual"][1],
                 "Sharpe OOS 07-13": sh_e, "Sobrevivio ambos": bool(alive and alive_e),
                 "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=verdict,
        notes=("2014-24: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in modern.items()) +
               " /// 2007-13: " + " | ".join(f"{k}: Sharpe {v[1]:.2f} vivo {v[3]}" for k, v in early.items())))
    print("experimento #23 registrado", flush=True)


if __name__ == "__main__":
    main()
