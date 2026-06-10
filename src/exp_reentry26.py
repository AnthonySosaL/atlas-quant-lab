"""
EXPERIMENTO #26 — RE-ENTRADA "panico enfriandose" (regla a priori, sin ML).
Estamos flat ~50% del tiempo (coste de oportunidad). Regla: durante risk-off manual,
si el VIX ya cayo fuerte desde su maximo de 10 dias (el panico se enfria), re-entrar
a leverage REDUCIDO. El rebote post-panico es un fenomeno documentado (vol mean-reversion).
Grilla de sensibilidad: cooling 0.7/0.8/0.9 x lev_reentrada 1.5/2.0. Ambos periodos.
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
from experiment_logger import log_experiment_equity

MACRO = r"D:\ATLAS\data\macro\macro.parquet"


def prep(panel):
    rets = panel.pct_change()
    manual = risk_off_series().reindex(panel.index, method="ffill").fillna(False).to_numpy()
    vix = pd.read_parquet(MACRO)["VIX"]
    vix.index = vix.index.normalize()
    vix = vix.reindex(panel.index, method="ffill")
    cooling_ratio = (vix / vix.rolling(10).max()).to_numpy()   # <1 = VIX bajando del pico
    vol = rets.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    return rets, manual, cooling_ratio, rp


def main():
    panels = {"2014-2024": load_long(), "2007-2013": load_early()}
    preps = {k: prep(p) for k, p in panels.items()}

    # baseline
    base = {}
    for label, p in panels.items():
        rets, manual, cool, rp = preps[label]
        eq, rm = engine(p, rets, lambda t: rp.iloc[t - 1],
                        lambda t, m=manual: 0.0 if m[t] else 3.0)
        base[label] = evaluate(eq, rm)[:3] + (rm.alive,)
        print(f"[{label}] baseline x3        | vivo={rm.alive} Sharpe={base[label][1]:.2f} ret={base[label][0]:+.0f}%", flush=True)

    print("\ncooling lev_re | 2014-24: vivo Sharpe | 2007-13: vivo Sharpe", flush=True)
    results = {}
    for cth in [0.7, 0.8, 0.9]:
        for lre in [1.5, 2.0]:
            row = []
            for label, p in panels.items():
                rets, manual, cool, rp = preps[label]
                def lev(t, m=manual, c=cool, cth=cth, lre=lre):
                    if not m[t]:
                        return 3.0
                    return lre if (np.isfinite(c[t]) and c[t] < cth) else 0.0
                eq, rm = engine(p, rets, lambda t: rp.iloc[t - 1], lev)
                ret, sh, mdd, yr = evaluate(eq, rm)
                row.append((rm.alive, sh, ret, mdd, eq, yr))
            results[(cth, lre)] = row
            print(f"  {cth}   x{lre}   |  {str(row[0][0]):5s} {row[0][1]:5.2f}      |  "
                  f"{str(row[1][0]):5s} {row[1][1]:5.2f}", flush=True)

    # mejor combo que sobreviva ambos
    survivors = {k: v for k, v in results.items() if v[0][0] and v[1][0]}
    if survivors:
        bk = max(survivors, key=lambda k: survivors[k][0][1])
        alive_m, sh_m, ret_m, mdd_m, eq_m, yr_m = survivors[bk][0]
        alive_e, sh_e, ret_e, mdd_e, _, _ = survivors[bk][1]
        improved = sh_m > base["2014-2024"][1] and sh_e > base["2007-2013"][1]
        verdict = "sirvió" if improved else "parcial"
        notes_extra = f"mejor combo cooling={bk[0]} lev={bk[1]}"
    else:
        bk = None
        verdict = "no sirvió"
        eq_m, yr_m = None, None
        notes_extra = "ninguna combinacion sobrevive ambos periodos"
    print(f"-> {notes_extra} -> {verdict}", flush=True)

    if eq_m is not None:
        ef = go.Figure()
        ef.add_trace(go.Bar(x=[str(y) for y in yr_m.index], y=yr_m.values,
                            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr_m.values]))
        ef.update_layout(title="Re-entrada panico-enfriandose — por año (mejor combo)",
                         xaxis_title="año", yaxis_title="%")
        log_experiment_equity(
            name="Re-entrada panico enfriandose v26", family="bot",
            description=("Regla a priori: en risk-off manual, re-entrar a leverage reducido cuando "
                         "VIX < cooling*max10d (panico enfriandose). Grilla cooling x lev. "
                         "Objetivo: recuperar parte del ~50% de tiempo flat."),
            params={"grilla": "cooling 0.7/0.8/0.9 x lev 1.5/2.0", "mejor": str(bk)},
            equity=eq_m,
            metrics={"Total Return [%]": ret_m, "Sharpe Ratio": sh_m, "Max Drawdown [%]": mdd_m,
                     "Sharpe baseline": base["2014-2024"][1], "Sharpe OOS 07-13": sh_e,
                     "Sobrevivio ambos": True, "Total Trades": int(len(eq_m))},
            extra_fig=ef, verdict=verdict,
            notes=(notes_extra + f" | 2014-24 Sharpe {sh_m:.2f} (base {base['2014-2024'][1]:.2f}); "
                   f"2007-13 Sharpe {sh_e:.2f} (base {base['2007-2013'][1]:.2f}). "
                   "Grilla completa en stdout/registro."))
    print("experimento #26 registrado", flush=True)


if __name__ == "__main__":
    main()
