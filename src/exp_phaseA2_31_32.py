"""
#31-#32 — FILTRO REACTIVO INTRADIA (lo que un bot real puede hacer).
El bot monitorea VIX/credito en tiempo real y aplana AL DISPARARSE el filtro (no al dia
siguiente). Modelo con datos diarios: el dia que el filtro pasa de OFF->ON intradia,
participamos solo una fraccion phi del movimiento del dia (phi=0.5 = salimos a mitad;
phi=1 = lag-1 puro [murio]; phi=0 = clarividente [irreal]). Kill-switch sigue activo.
#31: grilla phi x cap x lev. #32: validacion completa del mejor + sensibilidad phi.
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
from risk import RiskManager
from regime import risk_off_series
from exec_engine import load_ohlc, stats, EARLY8
from experiment_logger import log_experiment_equity

MODERN15 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
            "XAUUSD", "XAGUSD", "SP500", "NAS100", "DAX", "FTSE100", "BRENT", "WTI"]


def reactive_run(O, L, C, lev, phi=0.5, cap=0.03, slip=0.002):
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap = (O / prevC - 1)
    trough = (L / prevC - 1)
    vol = rets_c.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)

    ro = risk_off_series().reindex(C.index, method="ffill").fillna(True).to_numpy()
    rm = RiskManager()
    curve = {}
    kills = triggers = 0
    for t in range(config.VOL_WINDOW + 1, len(C)):
        rm.start_day()
        if ro[t - 1]:                       # decidido ayer: flat hoy
            r = 0.0
        else:
            w = rp.iloc[t - 1]
            g = float((w * gap.iloc[t]).sum()) * lev
            tr = float((w * trough.iloc[t]).sum()) * lev
            full = float((w * rets_c.iloc[t]).sum()) * lev
            if ro[t]:                       # el filtro DISPARA hoy -> salimos intradia
                triggers += 1
                r = phi * full
                if phi * tr <= -cap or phi * g <= -cap:
                    r = min(r, -cap) - slip
                    kills += 1
            else:
                if g <= -cap:
                    r = g - slip; kills += 1
                elif tr <= -cap:
                    r = -cap - slip; kills += 1
                else:
                    r = full
        rm.update(r)
        curve[C.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm, kills, triggers


def main():
    periods = {"2014-2024": load_ohlc(MODERN15, "2014-01-01", "2024-12-31"),
               "2007-2013": load_ohlc(EARLY8, "2007-01-01", "2013-12-31")}

    print("== #31: reactivo intradia — phi x lev (cap 3%) ==", flush=True)
    res = {}
    for phi in [0.5, 0.75]:
        for lev in [1.5, 2.0, 3.0]:
            row = {}
            for label, (O, L, C) in periods.items():
                eq, rm, k, tg = reactive_run(O, L, C, lev, phi=phi)
                ret, sh, mdd, yr = stats(eq)
                row[label] = (rm.alive, sh, ret, mdd, eq, yr)
            res[(phi, lev)] = row
            print(f"  phi={phi} x{lev}: 14-24 vivo={row['2014-2024'][0]} Sh={row['2014-2024'][1]:5.2f} "
                  f"ret={row['2014-2024'][2]:+5.0f}% | 07-13 vivo={row['2007-2013'][0]} "
                  f"Sh={row['2007-2013'][1]:5.2f}", flush=True)

    surv = {k: v for k, v in res.items() if v["2014-2024"][0] and v["2007-2013"][0]}
    if not surv:
        print("#31: nada sobrevive ni con reaccion intradia", flush=True)
        log_experiment_equity(
            name="Filtro reactivo intradia v31", family="bot",
            description="Modelo de bot que aplana al dispararse el filtro intradia (phi=fraccion del "
                        "movimiento del dia que comes). Grilla phi x lev. NINGUNA combinacion sobrevive.",
            params={"phis": [0.5, 0.75], "levs": [1.5, 2, 3], "cap": 0.03},
            equity=list(res.values())[0]["2014-2024"][4],
            metrics={"Sobrevive alguna": False, "Total Trades": 0}, verdict="no sirvió",
            notes="; ".join(f"phi{p}/x{l}: {v['2014-2024'][0]}/{v['2007-2013'][0]}"
                            for (p, l), v in res.items()))
        return
    bk = max(surv, key=lambda k: surv[k]["2014-2024"][1])
    phi, lev = bk
    a, sh, ret, mdd, eq, yr = surv[bk]["2014-2024"]
    a2, sh2, ret2, mdd2, eq2, yr2 = surv[bk]["2007-2013"]
    v31 = "sirvió" if sh > 0.6 and sh2 > 0.3 else "parcial"
    log_experiment_equity(
        name="Filtro reactivo intradia v31", family="bot",
        description=("Bot que monitorea el filtro en TIEMPO REAL y aplana al disparo (ejecutable: "
                     "poll de VIX cada 15min). phi=fraccion del movimiento del dia de disparo que "
                     "se come. Kill-switch 3% activo. Grilla phi x lev, ambos periodos."),
        params={"mejor_phi": phi, "mejor_lev": lev, "cap": 0.03, "slip": 0.002},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe OOS 07-13": sh2, "Total Trades": int(len(eq))},
        verdict=v31,
        notes="; ".join(f"phi{p}/x{l}: Sh {v['2014-2024'][1]:.2f}|{v['2007-2013'][1]:.2f} "
                        f"vivo {v['2014-2024'][0]}|{v['2007-2013'][0]}" for (p, l), v in res.items()))
    print(f"#31 registrado: mejor phi={phi} x{lev} -> {v31}", flush=True)

    # ---------- #32: validacion completa del mejor ----------
    pos = ((yr > 0).sum() + (yr2 > 0).sum()) / (len(yr) + len(yr2)) * 100
    print(f"== #32: x{lev} phi={phi} | 14-24: Sh {sh:.2f} ret {ret:+.0f}% MaxDD {mdd:.1f}% | "
          f"07-13: Sh {sh2:.2f} ret {ret2:+.0f}% | años+ {pos:.0f}%", flush=True)
    print("  por año 14-24: " + " ".join(f"{y}:{v:+.0f}%" for y, v in yr.items()), flush=True)
    print("  por año 07-13: " + " ".join(f"{y}:{v:+.0f}%" for y, v in yr2.items()), flush=True)
    allyr = pd.concat([yr2, yr])
    ef = go.Figure()
    ef.add_trace(go.Bar(x=[str(y) for y in allyr.index], y=allyr.values,
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in allyr.values]))
    ef.update_layout(title=f"EJECUTABLE-REACTIVO x{lev} phi={phi} — 2007-2024", xaxis_title="año", yaxis_title="%")
    v32 = "sirvió" if a and a2 and pos >= 60 else "parcial" if a and a2 else "no sirvió"
    log_experiment_equity(
        name="Validacion ejecutable-reactivo v32", family="bot",
        description=f"Validacion completa del mejor config reactivo (phi={phi}, x{lev}, cap 3%): "
                    "por año 2007-2024, 6 crisis. Si aguanta, ESTE es el candidato de produccion "
                    "(requiere implementar el monitor intradia en el bot).",
        params={"phi": phi, "lev": lev, "cap": 0.03},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe OOS 07-13": sh2, "Anos positivos (%)": round(pos, 0),
                 "Total Trades": int(len(eq))},
        extra_fig=ef, verdict=v32,
        notes=f"phi es un supuesto a MEDIR en el forward test demo (reaccion real del monitor).")
    print(f"#32 registrado -> {v32}", flush=True)


if __name__ == "__main__":
    main()
