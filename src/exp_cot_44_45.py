"""
#44 — Datos COT (CFTC, API publica Socrata): posicionamiento non-commercial semanal
      en futuros de divisas + oro. Lo que los INSTITUCIONALES estan haciendo.
#45 — Estrategia contraria en extremos (documentada): cuando el posicionamiento esta
      en percentil >90 (long abarrotado) -> corto; <10 -> largo. Lag 3 dias (publicacion).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import requests
import numpy as np
import pandas as pd

import config
from exec_engine import load_ohlc, stats
from exp_carry_42_43 import run_ls, load_hi
from experiment_logger import log_experiment_equity

MARKETS = {
    "EURUSD": "EURO FX", "GBPUSD": "BRITISH POUND", "USDJPY": "JAPANESE YEN",
    "AUDUSD": "AUSTRALIAN DOLLAR", "USDCAD": "CANADIAN DOLLAR",
    "USDCHF": "SWISS FRANC", "NZDUSD": "NZ DOLLAR", "XAUUSD": "GOLD",
}
OUT = r"D:\ATLAS\data\macro\cot.parquet"
API = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"


def fetch_market(name):
    rows = []
    offset = 0
    while True:
        params = {"$select": "report_date_as_yyyy_mm_dd,noncomm_positions_long_all,"
                             "noncomm_positions_short_all,open_interest_all",
                  "$where": f"contains(upper(market_and_exchange_names),'{name}')",
                  "$limit": 5000, "$offset": offset, "$order": "report_date_as_yyyy_mm_dd"}
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        chunk = r.json()
        rows += chunk
        if len(chunk) < 5000:
            break
        offset += 5000
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], utc=True)
    for c in ["noncomm_positions_long_all", "noncomm_positions_short_all", "open_interest_all"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().groupby("date").sum(numeric_only=True).sort_index()
    net_pct = (df["noncomm_positions_long_all"] - df["noncomm_positions_short_all"]) / df["open_interest_all"]
    return net_pct


def main():
    # ---------- #44: descarga ----------
    nets = {}
    for pair, mkt in MARKETS.items():
        try:
            s = fetch_market(mkt)
            if s is not None and len(s) > 200:
                nets[pair] = s
                print(f"{pair} ({mkt}): {len(s)} semanas, {s.index.min().date()} -> {s.index.max().date()}", flush=True)
            else:
                print(f"{pair}: insuficiente", flush=True)
        except Exception as e:
            print(f"{pair}: ERROR {e}", flush=True)
    cot = pd.DataFrame(nets)
    cot.to_parquet(OUT)
    print(f"#44 guardado {cot.shape}", flush=True)
    if cot.shape[1] < 5:
        print("#44: cobertura insuficiente, abortando #45", flush=True)
        return

    # señal contraria: percentil rolling 52 semanas del net positioning, lag 3 dias
    pct = cot.rolling(104, min_periods=52).rank(pct=True)
    sig_w = pd.DataFrame(0.0, index=pct.index, columns=pct.columns)
    sig_w[pct > 0.9] = -1.0
    sig_w[pct < 0.1] = 1.0
    # USDJPY/USDCAD/USDCHF: el futuro es de la divisa extranjera vs USD -> invertir signo del par
    for inv in ["USDJPY", "USDCAD", "USDCHF"]:
        if inv in sig_w:
            sig_w[inv] = -sig_w[inv]
    sig_d = sig_w.resample("1D").ffill().shift(3)

    # ---------- #45: backtest ejecutable ----------
    FX = [c for c in sig_d.columns if c != "XAUUSD"]
    results = {}
    for a, b in [("2007-01-01", "2013-12-31"), ("2014-01-01", "2024-12-31")]:
        O, L, C = load_ohlc(FX, a, b)
        H = load_hi(FX, a, b).reindex(C.index).ffill()
        sgn = sig_d.reindex(C.index, method="ffill")[FX]
        eq, rm = run_ls(O, L, C, H, sgn, None, lev=2.0)
        ret, sh, mdd, yr = stats(eq)
        label = f"{a[:4]}-{b[:4]}"
        results[label] = (rm.alive, sh, ret, mdd, eq)
        print(f"[{label}] COT contrarian | vivo={rm.alive} Sh={sh:5.2f} ret={ret:+5.0f}% MaxDD={mdd:6.1f}%", flush=True)

    ok = all(v[0] for v in results.values())
    sh_m = results["2014-2024"][1]
    sh_e = results["2007-2013"][1]
    verdict = ("sirvió" if ok and sh_m > 0.5 and sh_e > 0.3
               else "parcial" if ok and (sh_m > 0.3 or sh_e > 0.3) else "no sirvió")
    log_experiment_equity(
        name="COT contrarian extremos v45", family="cot",
        description=("Posicionamiento non-commercial CFTC (API publica): contrarian en extremos "
                     "(percentil>90 del net/OI rolling 2y -> corto; <10 -> largo), lag 3 dias, "
                     "long/short risk-parity ejecutable, 7 pares FX."),
        params={"percentiles": [0.1, 0.9], "ventana": "104w", "lag_dias": 3, "lev": 2.0},
        equity=results["2014-2024"][4],
        metrics={"Sharpe 14-24": sh_m, "Sharpe 07-13": sh_e, "Sobrevive ambos": ok,
                 "Sharpe Ratio": sh_m, "Total Trades": 0},
        verdict=verdict,
        notes="; ".join(f"{k}: Sh {v[1]:.2f} vivo {v[0]}" for k, v in results.items()))
    print(f"#45 registrado -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
