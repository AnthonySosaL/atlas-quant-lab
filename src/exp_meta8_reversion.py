"""
EXPERIMENTO #8 — META-LABELING sobre la REVERSION de sesion (#7).
La reversion tiene edge real (Sharpe gross +0.20) pero opera demasiado (1553 trades)
y los costes la entierran. Aqui un XGBoost binario aprende -con features conocidas en
el momento de entrada- a predecir que reversiones seran NET-positivas, y solo operamos
esas. Menos trades de alta conviccion -> el edge podria sobrevivir neto.
Honesto: split cronologico, OOS, umbral 0.5 fijo a priori.
Fuente: meta-labeling de Lopez de Prado (AFML 2018).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from xgboost import XGBClassifier

from ml_utils import probabilistic_sharpe_ratio
from experiment_logger import log_experiment_equity
from exp_orb6_session import load_m1

FEES, SLIPPAGE = 0.00007, 0.00002
ASIA_END, SESS_END = 7, 16
COST = 2 * (FEES + SLIPPAGE)


def build_trades(df):
    hour = df.index.hour
    asia = df[hour < ASIA_END].assign(d=df[hour < ASIA_END].index.normalize())
    sess = df[(hour >= ASIA_END) & (hour < SESS_END)].copy()
    sess["d"] = sess.index.normalize()

    arange = asia.groupby("d").agg(ah=("high", "max"), al=("low", "min"),
                                   aclose=("close", "last"))
    arange["rng"] = arange["ah"] - arange["al"]
    arange["rng_mean20"] = arange["rng"].rolling(20).mean()
    dclose = df["close"].resample("1D").last()
    prev_ret = np.log(dclose).diff().shift(1)  # retorno de AYER (conocido)

    rows = []
    for d, g in sess.groupby("d"):
        if d not in arange.index:
            continue
        ah, al, rng = arange.at[d, "ah"], arange.at[d, "al"], arange.at[d, "rng"]
        if not (rng > 0) or not np.isfinite(arange.at[d, "rng_mean20"]):
            continue
        mid = (ah + al) / 2.0
        H, L, C = g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
        hours = g.index.hour.to_numpy()
        n = len(g)
        in_t = False; dirn = 0; entry = sl = tp = 0.0; ehour = 0; exitp = None
        for i in range(n):
            if not in_t:
                if H[i] >= ah:
                    dirn, entry, tp, sl, ehour = -1, ah, mid, ah + 0.5 * rng, hours[i]
                    in_t = True; continue
                elif L[i] <= al:
                    dirn, entry, tp, sl, ehour = 1, al, mid, al - 0.5 * rng, hours[i]
                    in_t = True; continue
            else:
                if dirn == 1:
                    if L[i] <= sl: exitp = sl; break
                    if H[i] >= tp: exitp = tp; break
                else:
                    if H[i] >= sl: exitp = sl; break
                    if L[i] <= tp: exitp = tp; break
        if not in_t:
            continue
        if exitp is None:
            exitp = C[n - 1]
        gross = dirn * (exitp - entry) / entry
        rows.append({
            "date": d, "dir": dirn, "entry": entry, "exit": exitp,
            "gross": gross, "net": gross - COST,
            # features conocidas en la entrada (sin lookahead):
            "rel_range": rng / entry,
            "range_z": rng / arange.at[d, "rng_mean20"],
            "entry_hour": int(ehour),
            "dow": int(pd.Timestamp(d).dayofweek),
            "side": dirn,
            "prev_day_ret": float(prev_ret.get(d, np.nan)),
            "aclose_pos": (arange.at[d, "aclose"] - al) / rng,
        })
    return pd.DataFrame(rows).set_index("date").dropna()


def stats(r):
    eq = 10000 * (1 + r).cumprod()
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan
    mdd = (eq / eq.cummax() - 1).min() * 100
    return eq, sh, mdd


def main():
    df = load_m1()
    tr = build_trades(df)
    feat = ["rel_range", "range_z", "entry_hour", "dow", "side", "prev_day_ret", "aclose_pos"]
    tr["win"] = (tr["net"] > 0).astype(int)

    n = len(tr); split = int(0.7 * n); emb = 5
    train, test = tr.iloc[:split - emb], tr.iloc[split:]

    model = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                          eval_metric="logloss", n_jobs=-1)
    model.fit(train[feat], train["win"])
    p = model.predict_proba(test[feat])[:, 1]
    sel = test[p > 0.5]

    eq, sh, mdd = stats(sel["net"])
    eq_all, sh_all, _ = stats(test["net"])
    win = (sel["net"] > 0).mean() * 100
    total_ret = (eq.iloc[-1] / 10000 - 1) * 100 if len(sel) else 0
    pf = sel["net"][sel["net"] > 0].sum() / abs(sel["net"][sel["net"] < 0].sum()) if (sel["net"] < 0).any() else np.nan
    _, psr = probabilistic_sharpe_ratio(sel["net"])
    sh_gross, _ = stats(sel["gross"])[1], None
    sh_gross = sel["gross"].mean() / sel["gross"].std() * np.sqrt(252) if sel["gross"].std() else np.nan

    verdict = ("sirvió" if (psr or 0) > 0.95 and sh > 0.245
               else "parcial" if (psr or 0) > 0.7 or sh > 0 else "no sirvió")
    print(f"test_trades={len(test)} seleccionados={len(sel)} win={win:.1f}% "
          f"Sharpe_sel={sh:.3f} (todos {sh_all:.3f}, gross_sel {sh_gross:.3f}) "
          f"Ret={total_ret:.1f}% MaxDD={mdd:.1f}% PSR={psr:.3f} -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Scatter(x=eq.index, y=eq.values, name="Seleccionados (ML)", line=dict(color="#2ecc71")))
    ef.add_trace(go.Scatter(x=eq_all.index, y=eq_all.values, name="Todos (sin filtro)", line=dict(color="#e74c3c")))
    ef.update_layout(title="Equity OOS: reversion filtrada por ML vs sin filtrar",
                     xaxis_title="Fecha", yaxis_title="Equity ($)")
    metrics = {"Total Return [%]": total_ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
               "Win Rate [%]": win, "Profit Factor": pf, "Total Trades": int(len(sel)),
               "PSR": psr, "Sharpe sin filtro": sh_all, "Sharpe gross sel": sh_gross}
    log_experiment_equity(
        name="Meta-labeling reversion sesion v8", family="intraday",
        description=("Meta-labeling (Lopez de Prado) sobre la reversion de sesion #7: XGBoost binario "
                     "predice que reversiones seran net-positivas (features conocidas en la entrada) y "
                     "solo operamos las de alta conviccion (p>0.5). Split cronologico, OOS, costes."),
        params={"features": feat, "umbral": 0.5, "train": int(len(train)), "test": int(len(test)),
                "seleccionados": int(len(sel))},
        equity=eq, metrics=metrics, extra_fig=ef, table_df=sel.round(5), verdict=verdict,
        notes=(f"Sharpe seleccionados={sh:.3f} (sin filtro {sh_all:.3f}; gross sel {sh_gross:.3f}), "
               f"PSR={psr:.3f}, {len(sel)}/{len(test)} trades. Meta-labeling AFML 2018: el ML elige "
               f"los mejores trades para que el edge sobreviva a los costes."))
    print("experimento #8 registrado", flush=True)


if __name__ == "__main__":
    main()
