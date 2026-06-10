"""
EXPERIMENTO #12 — STRESS TEST por REGIMEN: ¿el EV del negocio prop firm sobrevive
mercados feos, o solo gana en bull market? Re-corro P(pasar) (challenge x4) y la fase
fondeada (x2) sobre ventanas concretas: crisis 2008, USD/commodities 2014-15, COVID 2020,
bear 2022, y el total. La VERDAD: si el EV se vuelve negativo en crisis, el algoritmo es
solo beta alcista y NO se debe arriesgar dinero sin un edge robusto.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import os
import glob
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from prop_challenge import simulate
from exp_funded11_ev import simulate_funded
from experiment_logger import log_experiment_equity

LONG_DIR = r"D:\ATLAS\data\basket_long"
FEE = 500.0
CH_LEV, FU_LEV = 4, 2

WINDOWS = [
    ("Crisis 2008", "2007-07-01", "2009-06-30"),
    ("USD/commod 2014-15", "2014-07-01", "2016-02-29"),
    ("COVID 2020", "2020-01-01", "2020-12-31"),
    ("Bear 2022", "2022-01-01", "2022-12-31"),
    ("Full 2006-2024", None, None),
]


def panel_returns():
    closes = {}
    for f in glob.glob(os.path.join(LONG_DIR, "*_D1.parquet")):
        name = os.path.basename(f).replace("_D1.parquet", "")
        closes[name] = pd.read_parquet(f)["close"]
    panel = pd.DataFrame(closes).sort_index()
    panel = panel[~panel.index.duplicated()]
    return panel.pct_change()


def main():
    rets = panel_returns()

    rows = []
    for label, a, b in WINDOWS:
        sub = rets.loc[a:b] if a else rets
        ew = sub.mean(axis=1, skipna=True).dropna()
        n_instr = int(sub.notna().any().sum())
        ann_ret = ew.mean() * 252 * 100
        ann_sh = ew.mean() / ew.std() * np.sqrt(252) if ew.std() else np.nan
        if len(ew) < 60:
            continue
        p_pass = simulate(ew.values, CH_LEV)["P_pass"]
        e_ext, p_any = simulate_funded(ew.values, FU_LEV)
        ev = -FEE + p_pass * e_ext
        rows.append({"regimen": label, "n_dias": len(ew), "instr": n_instr,
                     "ret_anual_%": round(ann_ret, 1), "sharpe": round(ann_sh, 2),
                     "P_pasar_%": round(p_pass * 100, 1), "E_cobro_$": round(e_ext, 0),
                     "EV_intento_$": round(ev, 0)})
        print(f"{label:20s} | retAnual {ann_ret:6.1f}% Sharpe {ann_sh:5.2f} | "
              f"P(pasar) {p_pass*100:5.1f}% | EV/intento ${ev:8,.0f}", flush=True)

    rt = pd.DataFrame(rows).set_index("regimen")
    bad = rt.drop(index="Full 2006-2024", errors="ignore")
    pos = (bad["EV_intento_$"] > 0).mean() if len(bad) else 0
    verdict = ("sirvió" if pos == 1 else "parcial" if pos >= 0.5 else "no sirvió")
    print(f"Regimenes malos con EV>0: {pos*100:.0f}% -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Bar(x=rt.index, y=rt["EV_intento_$"],
                        marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in rt["EV_intento_$"]]))
    ef.update_layout(title="EV por intento segun el REGIMEN de mercado",
                     xaxis_title="regimen", yaxis_title="EV ($)")

    # equity de referencia (full)
    ew_full = rets.mean(axis=1, skipna=True).dropna()
    equity = (1 + ew_full).cumprod() * 10000
    metrics = {"EV crisis 2008 ($)": float(rt.loc["Crisis 2008", "EV_intento_$"]) if "Crisis 2008" in rt.index else None,
               "EV bear 2022 ($)": float(rt.loc["Bear 2022", "EV_intento_$"]) if "Bear 2022" in rt.index else None,
               "EV full ($)": float(rt.loc["Full 2006-2024", "EV_intento_$"]) if "Full 2006-2024" in rt.index else None,
               "Regimenes malos EV>0 (%)": round(pos * 100, 0), "Total Trades": 0}
    log_experiment_equity(
        name="Stress test por regimen v12", family="risk",
        description=("Re-corre el EV (challenge x4 + fondeo x2) sobre ventanas de mercado feo "
                     "(crisis 2008, USD 2014-15, COVID 2020, bear 2022) vs el total. La prueba de fuego: "
                     "¿sobrevive el EV en crisis o es solo beta alcista?"),
        params={"challenge_lev": CH_LEV, "funded_lev": FU_LEV, "ventanas": [w[0] for w in WINDOWS]},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=rt, verdict=verdict,
        notes="Si el EV cae a negativo en crisis, el algoritmo es beta alcista y NO se arriesga dinero "
              "sin un edge robusto. Si aguanta, el sizing+diversificacion da resiliencia real.")
    print("experimento #12 registrado", flush=True)


if __name__ == "__main__":
    main()
