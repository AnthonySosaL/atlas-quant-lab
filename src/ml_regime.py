"""
ml_regime.py — base comun para los experimentos de IA de regimen (#23+).
Features MACRO forward-looking (la leccion de #22: el edge esta en los datos, no el algoritmo)
+ walk-forward honesto (refit expandiente, embargo del horizonte de la etiqueta).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
import numpy as np
import pandas as pd

MACRO = r"D:\ATLAS\data\macro\macro.parquet"


def build_features(basket_ret):
    """Features en t calculadas SOLO con datos hasta t. basket_ret: Serie diaria."""
    m = pd.read_parquet(MACRO).sort_index()
    m.index = m.index.normalize()
    vix, hyg, lqd = m["VIX"], m["HYG"], m["LQD"]
    tnx, irx, dxy = m["TNX"], m["IRX"], m["DXY"]
    credit = hyg / lqd
    f = pd.DataFrame(index=m.index)
    f["vix"] = vix
    f["vix_chg5"] = vix.pct_change(5)
    f["vix_vs_ma60"] = vix / vix.rolling(60).mean() - 1
    f["credit_vs_ma60"] = credit / credit.rolling(60).mean() - 1
    f["term_spread"] = tnx - irx                      # curva de tasas (invertida = recesion)
    f["term_chg20"] = f["term_spread"].diff(20)
    f["dxy_mom20"] = dxy.pct_change(20)
    f["dxy_mom60"] = dxy.pct_change(60)
    br = basket_ret.reindex(f.index)
    f["bkt_vol20"] = br.rolling(20).std()
    f["bkt_mom20"] = br.rolling(20).sum()
    return f


def walk_forward_proba(X, y, burn=750, refit=126, embargo=10, model_factory=None):
    """p[t] = prob de 'malo' predicha con modelo entrenado SOLO con datos < t-embargo,
    aplicado a las features de t-1 (cero lookahead)."""
    from xgboost import XGBClassifier
    if model_factory is None:
        model_factory = lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", n_jobs=-1)
    Xv, yv = X.to_numpy(), y.to_numpy()
    n = len(Xv)
    p = np.full(n, np.nan)
    model = None
    for t in range(burn, n):
        if model is None or (t - burn) % refit == 0:
            end = t - embargo
            model = model_factory()
            model.fit(Xv[:end], yv[:end])
        p[t] = model.predict_proba(Xv[t - 1:t])[0, 1]
    return pd.Series(p, index=X.index)


def make_labels(basket_ret, horizon=10, thresh=-0.01):
    """Etiqueta en t: 1 si el retorno acumulado de los PROXIMOS `horizon` dias < thresh."""
    fwd = basket_ret.shift(-1).rolling(horizon).sum().shift(-(horizon - 1))
    return (fwd < thresh).astype(int)
