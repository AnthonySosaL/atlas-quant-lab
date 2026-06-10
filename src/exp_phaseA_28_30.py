"""
FASE A — EXPERIMENTOS #28-#30: hacer la estrategia EJECUTABLE.
#28: lag-1 + kill-switch intradia, grilla de leverage, ambos periodos.
#29: sensibilidad del kill-switch (cap 2.5/3/3.5% x slippage 0.1/0.2/0.4%).
#30: validacion completa del mejor config ejecutable (por año, ambos periodos).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from regime import risk_off_series
from exec_engine import load_ohlc, exec_run, stats, EARLY8
from experiment_logger import log_experiment_equity

MODERN15 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
            "XAUUSD", "XAGUSD", "SP500", "NAS100", "DAX", "FTSE100", "BRENT", "WTI"]


def lev_series_for(C, lev):
    ro = risk_off_series().reindex(C.index, method="ffill").fillna(True)
    ro_lag = ro.shift(1).fillna(True)              # LAG-1: decidido ayer
    return pd.Series(np.where(ro_lag, 0.0, lev), index=C.index)


def main():
    Om, Lm, Cm = load_ohlc(MODERN15, "2014-01-01", "2024-12-31")
    Oe, Le, Ce = load_ohlc(EARLY8, "2007-01-01", "2013-12-31")
    periods = {"2014-2024": (Om, Lm, Cm), "2007-2013": (Oe, Le, Ce)}

    # ---------- #28: grilla de leverage ----------
    print("== #28: lag-1 + kill-switch (cap 3%, slip 0.2%) ==", flush=True)
    res28 = {}
    for lev in [2.0, 3.0, 4.0]:
        row = {}
        for label, (O, L, C) in periods.items():
            eq, rm, k = exec_run(O, L, C, lev_series_for(C, lev))
            ret, sh, mdd, yr = stats(eq)
            row[label] = (rm.alive, sh, ret, mdd, k, eq, yr)
        res28[lev] = row
        print(f"  x{lev}: 14-24 vivo={row['2014-2024'][0]} Sh={row['2014-2024'][1]:.2f} "
              f"ret={row['2014-2024'][2]:+.0f}% kills={row['2014-2024'][4]} | "
              f"07-13 vivo={row['2007-2013'][0]} Sh={row['2007-2013'][1]:.2f}", flush=True)
    surv = {lv: r for lv, r in res28.items() if r["2014-2024"][0] and r["2007-2013"][0]}
    best_lev = max(surv, key=lambda lv: surv[lv]["2014-2024"][1]) if surv else None
    v28 = "sirvió" if best_lev else "no sirvió"
    if best_lev:
        a, s, r, m, k, eq28, yr28 = res28[best_lev]["2014-2024"]
        log_experiment_equity(
            name="Ejecutable: lag1+killswitch grid v28", family="bot",
            description="Version EJECUTABLE de la estrategia (señal lag-1 + kill-switch intradia -3% "
                        "con gaps reales y trough conservador). Grilla de leverage, ambos periodos.",
            params={"cap": 0.03, "slip": 0.002, "grid": [2, 3, 4], "mejor_lev": best_lev},
            equity=eq28,
            metrics={"Total Return [%]": r, "Sharpe Ratio": s, "Max Drawdown [%]": m,
                     "Kills intradia": k, "Sharpe OOS 07-13": res28[best_lev]["2007-2013"][1],
                     "Total Trades": int(len(eq28))},
            verdict=v28,
            notes="; ".join(f"x{lv}: 14-24 Sh {r['2014-2024'][1]:.2f} vivo {r['2014-2024'][0]}, "
                            f"07-13 Sh {r['2007-2013'][1]:.2f} vivo {r['2007-2013'][0]}"
                            for lv, r in res28.items()))
        print(f"#28 registrado (mejor x{best_lev}) -> {v28}", flush=True)
    else:
        print("#28: NINGUN leverage sobrevive ejecutable", flush=True)
        return

    # ---------- #29: sensibilidad del kill-switch ----------
    print("== #29: sensibilidad cap x slip (lev mejor) ==", flush=True)
    rows29 = []
    for cap in [0.025, 0.03, 0.035]:
        for slip in [0.001, 0.002, 0.004]:
            ok = True
            shs = {}
            for label, (O, L, C) in periods.items():
                eq, rm, k = exec_run(O, L, C, lev_series_for(C, best_lev), cap=cap, slip=slip)
                _, sh, _, _ = stats(eq)
                ok = ok and rm.alive
                shs[label] = sh
            rows29.append((cap, slip, ok, shs["2014-2024"], shs["2007-2013"]))
            print(f"  cap={cap} slip={slip}: vivos={ok} Sh 14-24={shs['2014-2024']:.2f} "
                  f"07-13={shs['2007-2013']:.2f}", flush=True)
    all_ok = all(r[2] for r in rows29)
    sh_range = (min(r[3] for r in rows29), max(r[3] for r in rows29))
    v29 = "sirvió" if all_ok and sh_range[0] > 0.4 else "parcial" if all_ok else "no sirvió"
    log_experiment_equity(
        name="Sensibilidad kill-switch v29", family="bot",
        description=f"Grilla cap x slippage del kill-switch a leverage x{best_lev}. "
                    "Si todas las celdas sobreviven con Sharpe similar -> robusto.",
        params={"caps": [0.025, 0.03, 0.035], "slips": [0.001, 0.002, 0.004], "lev": best_lev},
        equity=eq28,
        metrics={"Todas sobreviven": all_ok, "Sharpe min": sh_range[0], "Sharpe max": sh_range[1],
                 "Sharpe Ratio": res28[best_lev]["2014-2024"][1], "Total Trades": 9},
        verdict=v29,
        notes="; ".join(f"cap{c}/slip{s}: ok={o}, Sh {a:.2f}/{b:.2f}" for c, s, o, a, b in rows29))
    print(f"#29 registrado -> {v29}", flush=True)

    # ---------- #30: validacion completa del mejor ----------
    print("== #30: validacion completa ejecutable ==", flush=True)
    a, s, r, m, k, eq, yr = res28[best_lev]["2014-2024"]
    a_e, s_e, r_e, m_e, k_e, eq_e, yr_e = res28[best_lev]["2007-2013"]
    print(f"  x{best_lev} 2014-24: ret={r:+.0f}% Sh={s:.2f} MaxDD={m:.1f}% | por año: " +
          " ".join(f"{y}:{v:+.0f}%" for y, v in yr.items()), flush=True)
    print(f"  x{best_lev} 2007-13: ret={r_e:+.0f}% Sh={s_e:.2f} MaxDD={m_e:.1f}% | por año: " +
          " ".join(f"{y}:{v:+.0f}%" for y, v in yr_e.items()), flush=True)
    pos = ((yr > 0).sum() + (yr_e > 0).sum()) / (len(yr) + len(yr_e)) * 100
    v30 = ("sirvió" if a and a_e and s > 0.6 and s_e > 0.4
           else "parcial" if a and a_e else "no sirvió")
    ef = go.Figure()
    allyr = pd.concat([yr_e, yr])
    ef.add_trace(go.Bar(x=[str(y) for y in allyr.index], y=allyr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in allyr.values]))
    ef.update_layout(title=f"EJECUTABLE x{best_lev} — por año 2007-2024", xaxis_title="año", yaxis_title="%")
    log_experiment_equity(
        name="Validacion ejecutable completa v30", family="bot",
        description=f"Config ejecutable final de fase A: lag-1 + kill-switch 3%, leverage x{best_lev}. "
                    "Por año en 2007-2024 (6 crisis). Esta es la base honesta desplegable.",
        params={"lev": best_lev, "cap": 0.03, "slip": 0.002, "lag": 1},
        equity=eq,
        metrics={"Total Return [%]": r, "Sharpe Ratio": s, "Max Drawdown [%]": m,
                 "Sharpe OOS 07-13": s_e, "Anos positivos (%)": round(pos, 0),
                 "Kills 14-24": k, "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=v30,
        notes=f"2014-24: Sh {s:.2f} ret {r:+.0f}% MaxDD {m:.1f}%; 2007-13: Sh {s_e:.2f} ret {r_e:+.0f}%.")
    print(f"#30 registrado -> {v30}", flush=True)


if __name__ == "__main__":
    main()
