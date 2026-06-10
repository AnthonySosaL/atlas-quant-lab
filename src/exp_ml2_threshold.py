"""
EXPERIMENTO ML #2 — XGBoost + FILTRO DE CONVICCION.
Solo operamos cuando el modelo esta seguro (prob de la clase ganadora > 0.5);
si no, nos quedamos planos. Objetivo: operar mucho menos -> menos costes.
Umbral FIJO a priori (0.5), NO ajustado en el test (para no autoengañarnos).
Base: evidencia FX 2024 (etiquetado multi-valor reduce nº de ordenes) + meta-labeling (Lopez de Prado).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from features import add_features
from labeling import triple_barrier_labels
from ml_utils import (purged_split, signals_to_portfolio, strat_bar_returns,
                      probabilistic_sharpe_ratio, monte_carlo_permutation)
from experiment_logger import log_experiment

DATA = r"D:\ATLAS\data\processed\EURUSD_H1_2019_2024.parquet"
PT, SL, MAXH = 2.0, 2.0, 24
CONV = 0.50  # umbral de conviccion fijo a priori


def verdict_from(psr, pval, sharpe, baseline=0.245):
    if pval is not None and pval < 0.05 and psr is not None and psr > 0.95 and (sharpe or 0) > baseline:
        return "sirvió"
    if (psr or 0) > 0.7 or (pval is not None and pval < 0.2):
        return "parcial"
    return "no sirvió"


def main():
    df = pd.read_parquet(DATA)
    feats = add_features(df)
    labels = triple_barrier_labels(df["close"], df["high"], df["low"],
                                   feats["atr_norm"], PT, SL, MAXH)
    data = feats.join(labels).dropna()
    X, y = data.drop(columns=["label"]), data["label"].astype(int)

    tr, te = purged_split(len(data), 0.7, MAXH)
    ymap = {-1: 0, 0: 1, 1: 2}

    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          eval_metric="mlogloss", n_jobs=-1)
    model.fit(X.iloc[tr], y.iloc[tr].map(ymap))

    proba = model.predict_proba(X.iloc[te])  # columnas: 0=-1, 1=flat, 2=+1
    p_dn, p_up = proba[:, 0], proba[:, 2]
    sig = np.zeros(len(proba), dtype=int)
    sig[(p_up > CONV) & (p_up >= p_dn)] = 1
    sig[(p_dn > CONV) & (p_dn > p_up)] = -1
    sig = pd.Series(sig, index=X.iloc[te].index)

    close_te = df["close"].reindex(sig.index)
    pf = signals_to_portfolio(close_te, sig)
    stats = pf.stats()
    sharpe = float(stats.get("Sharpe Ratio", float("nan")))
    n_trades = int(stats.get("Total Trades", 0))

    sr, psr = probabilistic_sharpe_ratio(strat_bar_returns(close_te, sig))
    _, pval = monte_carlo_permutation(close_te, sig, n_perm=500)
    verdict = verdict_from(psr, pval, sharpe)
    print(f"trades={n_trades} Sharpe={sharpe:.3f} PSR={psr} MCPT_p={pval} -> {verdict}", flush=True)

    log_experiment(
        name="ML XGBoost + filtro conviccion v2",
        family="ml",
        description=("Igual que v1 pero solo opera cuando la prob de la clase ganadora > 0.5 "
                     "(umbral fijo a priori, no ajustado en test). Reduce drasticamente el nº de trades."),
        params={"model": "XGBoost", "conviccion": CONV, "pt_mult": PT, "sl_mult": SL,
                "max_h": MAXH, "train_frac": 0.7, "embargo": MAXH, "oos_bars": int(len(sig))},
        pf=pf, verdict=verdict,
        notes=(f"PSR={psr:.3f}, MCPT p={pval:.3f}, trades={n_trades}. "
               f"Idea: menos trades = menos costes (evidencia FX 2024 + meta-labeling Lopez de Prado). "
               f"Umbral 0.5 FIJO para no autoengañarnos ajustando parametros en el test."))
    print("experimento #2 registrado", flush=True)


if __name__ == "__main__":
    main()
