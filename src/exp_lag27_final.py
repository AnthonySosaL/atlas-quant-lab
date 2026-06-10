"""
EXPERIMENTO #27 — PRUEBA DE FUEGO de #26: señal REZAGADA 1 dia (cero lookahead posible)
+ consolidacion final. La re-entrada "panico enfriandose" salto a Sharpe 2.12 usando el
VIX del mismo dia (convencion de todos los filtros previos). Aqui TODO se decide con
datos de AYER (manual[t-1], cooling[t-1]). Si el edge sobrevive -> es real y desplegable.
Tambien: dias flat, por año, y baseline igualmente rezagado para comparacion justa.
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
from exp_macro16_validate import load_long
from exp_oos21_predates import load_early
from exp_variants18 import engine, evaluate
from exp_reentry26 import prep
from experiment_logger import log_experiment_equity


def main():
    panels = {"2014-2024": load_long(), "2007-2013": load_early()}
    summary = {}
    keep = None
    for label, p in panels.items():
        rets, manual, cool, rp = prep(p)
        variants = {
            "baseline lag1": lambda t, m=manual: 0.0 if m[t - 1] else 3.0,
            "reentry lag1 (0.9/x2)": lambda t, m=manual, c=cool:
                (3.0 if not m[t - 1]
                 else (2.0 if (np.isfinite(c[t - 1]) and c[t - 1] < 0.9) else 0.0)),
            "reentry lag1 (0.8/x2)": lambda t, m=manual, c=cool:
                (3.0 if not m[t - 1]
                 else (2.0 if (np.isfinite(c[t - 1]) and c[t - 1] < 0.8) else 0.0)),
        }
        summary[label] = {}
        for name, lf in variants.items():
            eq, rm = engine(p, rets, lambda t: rp.iloc[t - 1], lf)
            ret, sh, mdd, yr = evaluate(eq, rm)
            summary[label][name] = (ret, sh, mdd, rm.alive)
            print(f"[{label}] {name:22s} | vivo={str(rm.alive):5s} ret={ret:+6.0f}% "
                  f"Sharpe={sh:5.2f} MaxDD={mdd:6.1f}%", flush=True)
            if label == "2014-2024" and name == "reentry lag1 (0.9/x2)":
                keep = (eq, rm, ret, sh, mdd, yr)

    eq, rm, ret, sh, mdd, yr = keep
    base_sh = summary["2014-2024"]["baseline lag1"][1]
    sh_e = summary["2007-2013"]["reentry lag1 (0.9/x2)"][1]
    alive_e = summary["2007-2013"]["reentry lag1 (0.9/x2)"][3]
    base_sh_e = summary["2007-2013"]["baseline lag1"][1]
    real = rm.alive and alive_e and sh > base_sh and sh_e > base_sh_e
    verdict = "sirvió" if real else "parcial" if rm.alive and alive_e else "no sirvió"
    print(f"\n¿El edge de la re-entrada sobrevive al lag de 1 dia? -> "
          f"{'SI (real)' if real else 'NO (era lookahead/fragil)'}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
    ef.update_layout(title="Re-entrada con señal rezagada 1 dia — por año", xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="Prueba de fuego lag-1 re-entrada v27", family="bot",
        description=("Verificacion anti-lookahead de #26: manual y cooling decididos con datos de AYER "
                     "(t-1). Si el salto de Sharpe sobrevive, la re-entrada panico-enfriandose es real. "
                     "Incluye baseline igualmente rezagado para comparacion justa."),
        params={"lag": 1, "cooling": 0.9, "lev_reentrada": 2.0, "lev_on": 3.0},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe baseline lag1": base_sh, "Sharpe OOS 07-13": sh_e,
                 "Baseline OOS lag1": base_sh_e, "Sobrevivio ambos": bool(rm.alive and alive_e),
                 "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=verdict,
        notes=(" /// ".join(f"{lab}: " + " | ".join(f"{n}: Sharpe {v[1]:.2f} vivo {v[3]}"
                                                    for n, v in d.items())
                            for lab, d in summary.items())))
    print("experimento #27 registrado", flush=True)


if __name__ == "__main__":
    main()
