"""
EXPERIMENTO ML #3 — META-LABELING (Lopez de Prado, AFML 2018).
Modelo PRIMARIO: cruce SMA 20/50 (da la DIRECCION). Modelo SECUNDARIO (XGBoost binario):
decide si CADA señal del primario vale la pena tomarla o saltarla.
Asi el ML no predice direccion (que ya vimos que no tiene edge), sino que FILTRA
las señales de un sistema conocido -> menos trades, mejor calidad.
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

    # PRIMARIO: direccion por cruce SMA 20/50
    sma20 = df["close"].rolling(20).mean()
    sma50 = df["close"].rolling(50).mean()
    primary = np.where(sma20 > sma50, 1, -1)
    primary = pd.Series(primary, index=df.index, name="primary_dir")

    # META etiqueta: 1 si la direccion del primario coincide con la barrera tocada
    meta = (((primary == 1) & (labels == 1)) | ((primary == -1) & (labels == -1))).astype(int)
    meta.name = "meta"

    data = feats.join(primary).join(meta).dropna()
    X = data.drop(columns=["meta"])
    y = data["meta"]

    tr, te = purged_split(len(data), 0.7, MAXH)
    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          eval_metric="logloss", n_jobs=-1)
    model.fit(X.iloc[tr], y.iloc[tr])

    p_take = model.predict_proba(X.iloc[te])[:, 1]
    prim_te = X.iloc[te]["primary_dir"].to_numpy()
    sig = np.where(p_take > 0.5, prim_te, 0)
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
        name="ML Meta-labeling SMA+XGBoost v3",
        family="ml",
        description=("Meta-labeling (Lopez de Prado): primario = cruce SMA 20/50 (direccion); "
                     "secundario = XGBoost binario que decide si tomar o saltar cada señal. "
                     "Backtest OOS con costes. El ML filtra, no predice direccion."),
        params={"primario": "SMA 20/50", "secundario": "XGBoost", "pt_mult": PT, "sl_mult": SL,
                "max_h": MAXH, "train_frac": 0.7, "embargo": MAXH, "oos_bars": int(len(sig))},
        pf=pf, verdict=verdict,
        notes=(f"PSR={psr:.3f}, MCPT p={pval:.3f}, trades={n_trades}. "
               f"Enfoque canonico de meta-labeling (AFML 2018): el ML decide CUANDO operar "
               f"el sistema base, no la direccion."))
    print("experimento #3 registrado", flush=True)


if __name__ == "__main__":
    main()
