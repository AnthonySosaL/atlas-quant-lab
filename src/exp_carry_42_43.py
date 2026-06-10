"""
#42 — CARRY FX ejecutable: señal = signo del diferencial de tasas (mensual, lag 1 mes),
      posicion long/short por par con pesos risk-parity. Kill-switch. 7 pares FX.
#43 — COMBOS: carry + filtro macro (el carry crashea en risk-off -> el filtro deberia
      protegerlo) y carry∧trend (solo donde ambos factores coinciden; Koijen et al.).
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
from exec_engine import load_ohlc, stats
from experiment_logger import log_experiment_equity

FX7 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
RATES = r"D:\ATLAS\data\macro\rates.parquet"
CAP, SLIP = 0.03, 0.002


def carry_signs(index):
    rt = pd.read_parquet(RATES)
    rt.index = rt.index.normalize()
    usd = rt["USD"].fillna(rt["USD_TB3"])
    diff = pd.DataFrame({
        "EURUSD": rt["EUR"] - usd, "GBPUSD": rt["GBP"] - usd,
        "USDJPY": usd - rt["JPY"], "AUDUSD": rt["AUD"] - usd,
        "USDCAD": usd - rt["CAD"], "USDCHF": usd - rt["CHF"],
        "NZDUSD": rt["NZD"] - usd,
    })
    sig = np.sign(diff).shift(1)                       # lag 1 mes (publicacion)
    return sig.reindex(index, method="ffill")


def run_ls(O, L, C, H, sign_df, ro, lev):
    """Engine ejecutable long/short con kill-switch (adverso: low si long, high si short)."""
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap, lo_r, hi_r = (O / prevC - 1), (L / prevC - 1), (H / prevC - 1)
    vol = rets_c.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    rm = RiskManager()
    curve = {}
    for t in range(config.VOL_WINDOW + 1, len(C)):
        rm.start_day()
        if ro is not None and ro[t - 1]:
            r = 0.0
        else:
            w = (rp.iloc[t - 1] * sign_df.iloc[t - 1]).fillna(0.0)
            g = float((w * gap.iloc[t]).sum()) * lev
            adverse = np.where(w >= 0, lo_r.iloc[t], hi_r.iloc[t])
            tr = float((w.to_numpy() * adverse).sum()) * lev
            full = float((w * rets_c.iloc[t]).sum()) * lev
            phi_hit = ro is not None and ro[t] and not ro[t - 1]
            if phi_hit:
                r = 0.5 * full
                if 0.5 * tr <= -CAP or 0.5 * g <= -CAP:
                    r = min(r, -CAP) - SLIP
            elif g <= -CAP:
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


def load_hi(instr, a, b):
    import glob, os
    h = {}
    for f in glob.glob(r"D:\ATLAS\data\basket_long\*_D1.parquet"):
        name = os.path.basename(f).replace("_D1.parquet", "")
        if name in instr:
            df = pd.read_parquet(f)
            df.index = df.index.normalize()
            h[name] = df[~df.index.duplicated()]["high"]
    H = pd.DataFrame(h).sort_index().ffill()
    return H.loc[a:b]


def main():
    periods = {}
    for a, b in [("2007-01-01", "2013-12-31"), ("2014-01-01", "2024-12-31")]:
        O, L, C = load_ohlc(FX7, a, b)
        H = load_hi(FX7, a, b).reindex(C.index).ffill()
        periods[f"{a[:4]}-{b[:4]}"] = (O, L, C, H)

    results = {}
    for label, (O, L, C, H) in periods.items():
        cs = carry_signs(C.index)
        ro = risk_off_series(28, credit_win=40).reindex(C.index, method="ffill").fillna(True).to_numpy()
        mom = np.sign(np.log(C).diff(120)).shift(1)
        agree = ((cs * mom) > 0) * cs                   # solo donde carry y trend coinciden
        for name, sgn, rof in [("carry puro", cs, None),
                               ("carry+filtro", cs, ro),
                               ("carry∧trend+filtro", agree, ro)]:
            eq, rm = run_ls(O, L, C, H, sgn, rof, lev=2.0)
            ret, sh, mdd, yr = stats(eq)
            results[(label, name)] = (rm.alive, sh, ret, mdd, eq, yr)
            print(f"[{label}] {name:20s} | vivo={str(rm.alive):5s} Sh={sh:5.2f} "
                  f"ret={ret:+5.0f}% MaxDD={mdd:6.1f}%", flush=True)

    # registrar #42 (carry puro/filtrado) y #43 (combo)
    for num, picks, title in [("42", ["carry puro", "carry+filtro"], "Carry FX ejecutable v42"),
                              ("43", ["carry∧trend+filtro"], "Carry+Trend combo v43")]:
        cands = {k: v for k, v in results.items() if k[1] in picks}
        both_ok = {n: all(results[(p, n)][0] for p in ["2007-2013", "2014-2024"]) for n in picks}
        bestn = max(picks, key=lambda n: results[("2014-2024", n)][1] if both_ok[n] else -9)
        a_, sh, ret, mdd, eq, yr = results[("2014-2024", bestn)]
        sh_e = results[("2007-2013", bestn)][1]
        ok = both_ok[bestn]
        verdict = ("sirvió" if ok and sh > 0.5 and sh_e > 0.3
                   else "parcial" if ok else "no sirvió")
        log_experiment_equity(
            name=title, family="carry",
            description=("Factor CARRY (diferencial de tasas FRED, lag 1 mes) sobre 7 pares FX, "
                         "long/short risk-parity, motor ejecutable con kill-switch. "
                         + ("Solo y con filtro macro." if num == "42" else
                            "Combo: posicion solo donde carry y momentum coinciden (Koijen et al.).")),
            params={"lev": 2.0, "variantes": picks, "mejor": bestn},
            equity=eq,
            metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                     "Sharpe OOS 07-13": sh_e, "Sobrevive ambos": ok, "Total Trades": int(len(eq))},
            verdict=verdict,
            notes="; ".join(f"{k[0]}|{k[1]}: Sh {v[1]:.2f} vivo {v[0]}" for k, v in cands.items()))
        print(f"#{num} registrado ({bestn}) -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
