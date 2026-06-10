"""
EXPERIMENTO ML #1 — XGBoost sobre etiquetas triple-barrera.
Honesto: split cronologico purgado (embargo), backtest SOLO out-of-sample, costes reales,
y chequeo estadistico (PSR + Monte Carlo permutation test).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import pandas as pd
from xgboost import XGBClassifier

from features import add_features
from labeling import triple_barrier_labels
from ml_utils import (purged_split, signals_to_portfolio, strat_bar_returns,
                      probabilistic_sharpe_ratio, monte_carlo_permutation)
from experiment_logger import log_experiment

DATA = r"D:\ATLAS\data\processed\EURUSD_H1_2019_2024.parquet"
PT, SL, MAXH = 2.0, 2.0, 24


def main():
    df = pd.read_parquet(DATA)
    feats = add_features(df)
    labels = triple_barrier_labels(df["close"], df["high"], df["low"],
                                   feats["atr_norm"], PT, SL, MAXH)
    data = feats.join(labels).dropna()
    X = data.drop(columns=["label"])
    y = data["label"].astype(int)

    tr, te = purged_split(len(data), train_frac=0.7, embargo=MAXH)
    ymap = {-1: 0, 0: 1, 1: 2}
    inv = {0: -1, 1: 0, 2: 1}

    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          eval_metric="mlogloss", n_jobs=-1)
    model.fit(X.iloc[tr], y.iloc[tr].map(ymap))
    pred = model.predict(X.iloc[te])
    sig = pd.Series([inv[int(p)] for p in pred], index=X.iloc[te].index)

    close_te = df["close"].reindex(sig.index)
    pf = signals_to_portfolio(close_te, sig)

    sr, psr = probabilistic_sharpe_ratio(strat_bar_returns(close_te, sig))
    _, pval = monte_carlo_permutation(close_te, sig, n_perm=500)
    print(f"OOS bars={len(sig)} | PSR={psr} | MCPT p={pval}", flush=True)

    log_experiment(
        name="ML XGBoost triple-barrier v1",
        family="ml",
        description=("XGBoost multiclase sobre etiquetas triple-barrera (Lopez de Prado, AFML 2018) "
                     "con features de dominio sin lookahead. Split cronologico purgado (embargo=24). "
                     "Backtest SOLO out-of-sample con costes reales (0.7 pip + slippage)."),
        params={"model": "XGBoost", "n_estimators": 400, "max_depth": 4, "lr": 0.05,
                "pt_mult": PT, "sl_mult": SL, "max_h": MAXH, "train_frac": 0.7,
                "embargo": MAXH, "oos_bars": int(len(sig))},
        pf=pf,
        verdict="",
        notes=(f"PRIMERA prueba ML real. PSR={psr:.3f} (prob. de que el SR>0). "
               f"MCPT p={pval:.3f} (p bajo => la señal NO es suerte). "
               f"Fuentes: triple-barrera + purged CV (Lopez de Prado 2018); "
               f"features de dominio (evidencia FX 2024). Raw, sin filtro de costes aun."))
    print("experimento #1 registrado", flush=True)


if __name__ == "__main__":
    main()
