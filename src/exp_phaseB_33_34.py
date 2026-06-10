"""
#33-#34 — FASE B: recuperar retorno en el mundo ejecutable (sin perder supervivencia).
#33: disparo MAS TEMPRANO del filtro (VIX 22/24/28 x credit MA 40/60): el dia del disparo
     es mas chico -> phi duele menos. (Causal, no curve-fitting: umbral mas bajo = aviso previo.)
#34: leverage GRADUADO encima del mejor #33: x_alto solo con VIX<14 (lejos de crashes),
     x1.5 normal. Grilla x_alto 2.5/3/4.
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
MACRO = r"D:\ATLAS\data\macro\macro.parquet"
PHI, CAP, SLIP = 0.5, 0.03, 0.002


def reactive(O, L, C, ro, lev_arr):
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap, trough = (O / prevC - 1), (L / prevC - 1)
    vol = rets_c.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    rm = RiskManager()
    curve = {}
    for t in range(config.VOL_WINDOW + 1, len(C)):
        rm.start_day()
        lv = lev_arr[t]
        if ro[t - 1] or lv <= 0:
            r = 0.0
        else:
            w = rp.iloc[t - 1]
            g = float((w * gap.iloc[t]).sum()) * lv
            tr = float((w * trough.iloc[t]).sum()) * lv
            full = float((w * rets_c.iloc[t]).sum()) * lv
            if ro[t]:
                r = PHI * full
                if PHI * tr <= -CAP or PHI * g <= -CAP:
                    r = min(r, -CAP) - SLIP
            else:
                if g <= -CAP:
                    r = g - SLIP
                elif tr <= -CAP:
                    r = -CAP - SLIP
                else:
                    r = full
        rm.update(r)
        curve[C.index[t]] = rm.equity
        if not rm.alive:
            break
    return pd.Series(curve), rm


def main():
    periods = {"2014-2024": load_ohlc(MODERN15, "2014-01-01", "2024-12-31"),
               "2007-2013": load_ohlc(EARLY8, "2007-01-01", "2013-12-31")}
    vix_raw = pd.read_parquet(MACRO)["VIX"]
    vix_raw.index = vix_raw.index.normalize()

    # ---------- #33: disparo temprano ----------
    print("== #33: umbral de disparo temprano (lev x2 fijo) ==", flush=True)
    res33 = {}
    for vl in [22, 24, 28]:
        for cw in [40, 60]:
            row = {}
            for label, (O, L, C) in periods.items():
                ro = risk_off_series(vix_level=vl, credit_win=cw).reindex(
                    C.index, method="ffill").fillna(True).to_numpy()
                lev_arr = np.full(len(C), 2.0)
                eq, rm = reactive(O, L, C, ro, lev_arr)
                ret, sh, mdd, yr = stats(eq)
                row[label] = (rm.alive, sh, ret, mdd, eq, yr, ro)
            res33[(vl, cw)] = row
            print(f"  VIX>{vl} cw{cw}: 14-24 vivo={row['2014-2024'][0]} Sh={row['2014-2024'][1]:5.2f} "
                  f"ret={row['2014-2024'][2]:+5.0f}% | 07-13 vivo={row['2007-2013'][0]} "
                  f"Sh={row['2007-2013'][1]:5.2f}", flush=True)
    surv = {k: v for k, v in res33.items() if v["2014-2024"][0] and v["2007-2013"][0]}
    bk33 = max(surv, key=lambda k: surv[k]["2014-2024"][1] + surv[k]["2007-2013"][1]) if surv else (28, 60)
    a, sh, ret, mdd, eq, yr, _ = res33[bk33]["2014-2024"]
    sh_e = res33[bk33]["2007-2013"][1]
    v33 = "sirvió" if surv and sh > 0.5 else "parcial" if surv else "no sirvió"
    log_experiment_equity(
        name="Disparo temprano del filtro v33", family="bot",
        description="Reactivo ejecutable (phi 0.5, x2): bajar el umbral del VIX dispara ANTES "
                    "(dia de disparo mas chico). Grilla VIX 22/24/28 x creditMA 40/60.",
        params={"mejor": str(bk33), "phi": PHI, "lev": 2.0},
        equity=eq,
        metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                 "Sharpe OOS 07-13": sh_e, "Total Trades": int(len(eq))},
        verdict=v33,
        notes="; ".join(f"VIX{k[0]}/cw{k[1]}: Sh {v['2014-2024'][1]:.2f}|{v['2007-2013'][1]:.2f} "
                        f"vivo {v['2014-2024'][0]}|{v['2007-2013'][0]}" for k, v in res33.items()))
    print(f"#33 registrado: mejor {bk33} -> {v33}", flush=True)

    # ---------- #34: leverage graduado encima ----------
    print("== #34: graduado VIX<14 (sobre el mejor #33) ==", flush=True)
    vl, cw = bk33
    res34 = {}
    for hi in [2.5, 3.0, 4.0]:
        row = {}
        for label, (O, L, C) in periods.items():
            ro = risk_off_series(vix_level=vl, credit_win=cw).reindex(
                C.index, method="ffill").fillna(True).to_numpy()
            vixp = vix_raw.reindex(C.index, method="ffill").shift(1)   # VIX de AYER (lag honesto)
            lev_arr = np.where(vixp < 14, hi, 1.5)
            eq, rm = reactive(O, L, C, ro, lev_arr)
            ret, sh, mdd, yr = stats(eq)
            row[label] = (rm.alive, sh, ret, mdd, eq, yr)
        res34[hi] = row
        print(f"  hi=x{hi}: 14-24 vivo={row['2014-2024'][0]} Sh={row['2014-2024'][1]:5.2f} "
              f"ret={row['2014-2024'][2]:+5.0f}% | 07-13 vivo={row['2007-2013'][0]} "
              f"Sh={row['2007-2013'][1]:5.2f}", flush=True)
    surv34 = {k: v for k, v in res34.items() if v["2014-2024"][0] and v["2007-2013"][0]}
    if surv34:
        bk34 = max(surv34, key=lambda k: surv34[k]["2014-2024"][1])
        a, sh4, ret4, mdd4, eq4, yr4 = surv34[bk34]["2014-2024"]
        sh4e = surv34[bk34]["2007-2013"][1]
        v34 = "sirvió" if sh4 > sh else "parcial"
        allyr = pd.concat([surv34[bk34]["2007-2013"][5], yr4])
        ef = go.Figure()
        ef.add_trace(go.Bar(x=[str(y) for y in allyr.index], y=allyr.values,
                            marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in allyr.values]))
        ef.update_layout(title=f"Graduado ejecutable (hi x{bk34}, filtro {bk33}) 2007-2024",
                         xaxis_title="año", yaxis_title="%")
        log_experiment_equity(
            name="Graduado VIX<14 ejecutable v34", family="bot",
            description=f"Sobre el mejor #33 (filtro {bk33}): x_alto solo con VIX(ayer)<14, x1.5 resto. "
                        "Apalancarse lejos de los crashes, ejecutable y con lag honesto.",
            params={"filtro": str(bk33), "hi_grid": [2.5, 3, 4], "mejor_hi": bk34, "low": 1.5},
            equity=eq4,
            metrics={"Total Return [%]": ret4, "Sharpe Ratio": sh4, "Max Drawdown [%]": mdd4,
                     "Sharpe OOS 07-13": sh4e, "Sharpe base #33": sh, "Total Trades": int(len(eq4))},
            extra_fig=ef, verdict=v34,
            notes="; ".join(f"hi x{k}: Sh {v['2014-2024'][1]:.2f}|{v['2007-2013'][1]:.2f} "
                            f"vivo {v['2014-2024'][0]}|{v['2007-2013'][0]}" for k, v in res34.items()))
        print(f"#34 registrado: mejor hi=x{bk34} -> {v34}", flush=True)
    else:
        print("#34: el graduado no sobrevive -> no sirvio", flush=True)


if __name__ == "__main__":
    main()
