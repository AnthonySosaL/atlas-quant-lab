"""
EXPERIMENTO #22 — IA para REGIMEN: Hidden Markov Model (Hamilton 1989) vs filtro manual.
Leccion de #1-#8: el ML no sirve para DIRECCION (no hay señal); SI hay señal en el REGIMEN
(lo probo el filtro VIX/credito). Aqui un HMM gaussiano de 2 estados aprende los regimenes
SOLO (no supervisado, sin umbrales a mano) sobre [retorno del basket, cambio del VIX].
HONESTIDAD ANTI-LOOKAHEAD:
  - Refit EXPANDIENTE cada 126 dias usando SOLO datos pasados.
  - La prob. del estado en t se infiere con datos hasta t-1 (posterior filtrada del prefijo).
  - El estado "malo" se identifica por la VARIANZA del modelo (no mirando performance).
Validacion identica a la del filtro manual: 2014-2024 (4 crisis) + OOS puro 2007-2013 (GFC).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
# Workaround del bug nativo del env (0xc06d007f, el mismo que rompio matplotlib):
# threadpoolctl crashea al inspeccionar una DLL OpenMP -> lo neutralizamos ANTES de sklearn.
import contextlib
import threadpoolctl
threadpoolctl.threadpool_limits = lambda *a, **k: contextlib.nullcontext()
threadpoolctl.threadpool_info = lambda *a, **k: []
threadpoolctl.ThreadpoolController.info = lambda self: []
threadpoolctl.ThreadpoolController.limit = lambda self, *a, **k: contextlib.nullcontext()

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from hmmlearn.hmm import GaussianHMM

import config
from regime import risk_off_series
from exp_macro16_validate import load_long
from exp_oos21_predates import load_early
from exp_variants18 import engine, evaluate
from experiment_logger import log_experiment_equity

MACRO = r"D:\ATLAS\data\macro\macro.parquet"
BURN, REFIT = 500, 126


def hmm_risk_off(panel):
    """Serie booleana risk-off del HMM, sin lookahead (refit expandiente + prob filtrada)."""
    rets = panel.pct_change()
    ew = rets.mean(axis=1)
    vix = pd.read_parquet(MACRO)["VIX"]
    vix.index = vix.index.normalize()
    dvix = np.log(vix).diff().reindex(panel.index, method="ffill")
    X = pd.DataFrame({"ret": ew, "dvix": dvix}).dropna()
    Xv = ((X - X.mean()) / X.std()).to_numpy()   # estandarizar (medias del total: solo escala, no señal)

    n = len(Xv)
    p_bad = np.zeros(n)
    model, bad_state = None, 0
    for t in range(BURN, n):
        if model is None or (t - BURN) % REFIT == 0:
            # init_params="" evita el KMeans de sklearn (fuente del crash nativo):
            # inicializamos a mano con 2 estados que difieren en VARIANZA (calma vs panico)
            past = Xv[:t]
            mu = past.mean(axis=0)
            cov = np.cov(past.T) + 1e-6 * np.eye(past.shape[1])
            model = GaussianHMM(n_components=2, covariance_type="full",
                                n_iter=100, random_state=0, init_params="")
            model.startprob_ = np.array([0.5, 0.5])
            model.transmat_ = np.array([[0.97, 0.03], [0.03, 0.97]])
            model.means_ = np.vstack([mu, mu])
            model.covars_ = np.stack([cov * 0.5, cov * 2.0])
            model.fit(past)                        # SOLO pasado
            var0 = model.covars_[0][0, 0]
            var1 = model.covars_[1][0, 0]
            bad_state = 0 if var0 > var1 else 1    # estado malo = mayor varianza del retorno
        post = model.predict_proba(Xv[:t])          # posterior; ultima fila = filtrada en t-1
        p_bad[t] = post[-1, bad_state]
    ro = pd.Series(p_bad > 0.5, index=X.index)
    return ro.reindex(panel.index).fillna(False)


def run_period(label, panel):
    rets = panel.pct_change()
    ro_manual = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    ro_ml = hmm_risk_off(panel).to_numpy()

    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    out = {}
    for name, ro in [("filtro manual", ro_manual), ("HMM (IA)", ro_ml),
                     ("HMM OR manual", ro_manual | ro_ml)]:
        eq, rm = engine(panel, rets, lambda t: rp.iloc[t - 1],
                        lambda t, ro=ro: 0.0 if ro[t] else 3.0)
        ret, sh, mdd, yr = evaluate(eq, rm)
        flat = int(ro[config.VOL_WINDOW + 1:].sum())
        out[name] = (eq, rm, ret, sh, mdd, yr, flat)
        print(f"[{label}] {name:14s} | vivo={str(rm.alive):5s} ret={ret:+6.0f}% "
              f"Sharpe={sh:5.2f} MaxDD={mdd:6.1f}% flat={flat}", flush=True)
    return out


def main():
    modern = run_period("2014-2024", load_long())
    early = run_period("2007-2013 OOS", load_early())

    eq, rm, ret, sh, mdd, yr, flat = modern["HMM (IA)"]
    _, rm_e, ret_e, sh_e, mdd_e, _, _ = early["HMM (IA)"]
    verdict = ("sirvió" if rm.alive and rm_e.alive and sh > 1.0
               else "parcial" if rm.alive and rm_e.alive else "no sirvió")

    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
    ef.update_layout(title="HMM regime (IA) — retorno por año 2014-2024",
                     xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="HMM regime detection (IA) v22", family="ml",
        description=("Hidden Markov Model gaussiano 2 estados (Hamilton 1989) aprende los regimenes "
                     "del mercado sin umbrales a mano, sobre [retorno basket, dlogVIX]. Sin lookahead "
                     "(refit expandiente cada 126d, prob filtrada con datos hasta t-1). Flat en estado "
                     "de alta varianza, x3 en calma. Comparado contra el filtro manual en 2014-2024 y "
                     "en OOS puro 2007-2013."),
        params={"modelo": "GaussianHMM 2 estados", "features": ["ret_basket", "dlogVIX"],
                "burn": BURN, "refit_dias": REFIT, "lev": 3},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe OOS 2007-13": sh_e, "Ret OOS 2007-13 [%]": ret_e,
                 "Sobrevivio ambos": rm.alive and rm_e.alive, "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=verdict,
        notes=("2014-24: " + " | ".join(f"{k}: Sharpe {v[3]:.2f}, ret {v[2]:+.0f}%, vivo {v[1].alive}"
                                        for k, v in modern.items()) +
               " /// OOS 2007-13: " + " | ".join(f"{k}: Sharpe {v[3]:.2f}, ret {v[2]:+.0f}%, vivo {v[1].alive}"
                                                 for k, v in early.items())))
    print("experimento #22 registrado", flush=True)


if __name__ == "__main__":
    main()
