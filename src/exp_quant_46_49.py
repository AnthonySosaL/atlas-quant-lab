"""
FRONTERAS MATEMATICAS PURAS (quant institucional) — #46-#49:
#46 COINTEGRACION / PAIRS (Engle-Granger rolling + z-score, 6 pares relacionados)
#47 STAT-ARB PCA (Avellaneda & Lee 2010: reversion de residuos vs factor comun)
#48 MOMENTUM CROSS-SECTIONAL (long top-3 / short bottom-3 por retorno 90d)
#49 TURN-OF-MONTH (efecto calendario documentado en indices)
Todo: motor ejecutable (lag-1, kill-switch), ambos periodos cuando los datos existen.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import config
from risk import RiskManager
from exec_engine import load_ohlc, stats, EARLY8
from exp_carry_42_43 import load_hi
from experiment_logger import log_experiment_equity

MODERN15 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
            "XAUUSD", "XAGUSD", "SP500", "NAS100", "DAX", "FTSE100", "BRENT", "WTI"]
CAP, SLIP = 0.03, 0.002


def run_weights(O, L, C, H, W, lev):
    """Motor ejecutable: W = pesos firmados por dia (ya construidos con lag por el caller)."""
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap, lo_r, hi_r = (O / prevC - 1), (L / prevC - 1), (H / prevC - 1)
    rm = RiskManager()
    curve = {}
    for t in range(config.VOL_WINDOW + 1, len(C)):
        rm.start_day()
        w = W.iloc[t - 1].fillna(0.0)
        if w.abs().sum() < 1e-9:
            r = 0.0
        else:
            g = float((w * gap.iloc[t]).sum()) * lev
            adverse = np.where(w >= 0, lo_r.iloc[t], hi_r.iloc[t])
            tr = float((w.to_numpy() * adverse).sum()) * lev
            full = float((w * rets_c.iloc[t]).sum()) * lev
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


def norm_gross(W):
    g = W.abs().sum(axis=1)
    return W.div(g.where(g > 0, 1.0), axis=0)


# ---------- señales ----------
def pairs_weights(C):
    PAIRS = [("BRENT", "WTI"), ("XAUUSD", "XAGUSD"), ("SP500", "NAS100"),
             ("GER40", "FTSE100"), ("EURUSD", "GBPUSD"), ("AUDUSD", "NZDUSD")]
    PAIRS = [(a, b) for a, b in PAIRS if a in C.columns and b in C.columns]
    logc = np.log(C)
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for a, b in PAIRS:
        la, lb = logc[a], logc[b]
        cov = la.rolling(250).cov(lb)
        var = lb.rolling(250).var()
        beta = (cov / var).clip(0.1, 10)
        spread = la - beta * lb
        z = (spread - spread.rolling(250).mean()) / spread.rolling(250).std()
        pos = pd.Series(0.0, index=C.index)
        state = 0.0
        zv = z.to_numpy()
        for i in range(len(zv)):
            if not np.isfinite(zv[i]):
                state = 0.0
            elif state == 0.0:
                if zv[i] > 2.0: state = -1.0
                elif zv[i] < -2.0: state = 1.0
            elif abs(zv[i]) < 0.5:
                state = 0.0
            pos.iloc[i] = state
        W[a] += pos * 0.5
        W[b] += -pos * 0.5 * np.sign(beta.fillna(1.0))
    return norm_gross(W)


def pca_weights(C):
    rets = C.pct_change()
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    stdr = rets.rolling(250).std()
    zall = pd.DataFrame(index=C.index, columns=C.columns, dtype=float)
    # factor comun aproximado: media estandarizada (≈PC1 de mercados correlacionados)
    znorm = rets / stdr
    factor = znorm.mean(axis=1)
    for col in C.columns:
        beta = rets[col].rolling(250).cov(factor) / factor.rolling(250).var()
        resid = rets[col] - beta * factor
        cum = resid.rolling(60).sum()
        zall[col] = (cum - cum.rolling(250).mean()) / cum.rolling(250).std()
    sel = zall.where(zall.abs() > 1.5, 0.0)
    W = -sel.clip(-3, 3)
    return norm_gross(W.fillna(0.0))


def xsec_weights(C):
    mom = C.pct_change(90)
    rank = mom.rank(axis=1)
    n = rank.max(axis=1)
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    top = rank.ge(n - 2, axis=0)
    bot = rank.le(3, axis=0)
    W[top] = 1.0
    W[bot] = -1.0
    W = W.resample("1ME").ffill().reindex(C.index).ffill() if False else W
    W = W.rolling(21).mean()      # suavizado mensual aprox (evita churn diario)
    return norm_gross(W.fillna(0.0))


def tom_weights(C):
    idx_cols = [c for c in ["SP500", "NAS100", "DAX", "FTSE100"] if c in C.columns]
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    if not idx_cols:
        return W
    days = pd.Series(C.index, index=C.index)
    month = days.dt.to_period("M")
    pos_in_month = month.groupby(month).cumcount()
    last_day = month.map(month.value_counts()) - 1
    tom = (pos_in_month >= last_day - 1) | (pos_in_month <= 2)   # ultimos 2 + primeros 3
    for c in idx_cols:
        W.loc[tom.values, c] = 1.0 / len(idx_cols)
    return W


def main():
    periods = {}
    for instr, a, b in [(EARLY8, "2007-01-01", "2013-12-31"),
                        (MODERN15, "2014-01-01", "2024-12-31")]:
        O, L, C = load_ohlc(instr, a, b)
        H = load_hi(instr, a, b).reindex(C.index).ffill()
        periods[f"{a[:4]}-{b[:4]}"] = (O, L, C, H)

    strategies = {
        "46": ("Pairs cointegracion v46", pairs_weights,
               "Engle-Granger rolling 250d sobre 6 pares relacionados (Brent-WTI, oro-plata, "
               "SP500-NAS100, DAX-FTSE, EUR-GBP, AUD-NZD): entra |z|>2, sale |z|<0.5. Market-neutral."),
        "47": ("Stat-arb PCA residual v47", pca_weights,
               "Avellaneda & Lee 2010: reversion de residuos vs factor comun (PC1 aprox). "
               "Long residuos hundidos / short estirados (|z|>1.5)."),
        "48": ("Momentum cross-sectional v48", xsec_weights,
               "Jegadeesh-Titman cross-sectional: long top-3 / short bottom-3 por retorno 90d, "
               "suavizado mensual. Market-neutral."),
        "49": ("Turn-of-month indices v49", tom_weights,
               "Efecto calendario documentado: long indices solo en ultimos 2 + primeros 3 dias "
               "del mes. (Solo 2014-24 tiene indices: validacion limitada.)"),
    }

    for num, (title, fn, desc) in strategies.items():
        out = {}
        for label, (O, L, C, H) in periods.items():
            W = fn(C)
            if W.abs().sum().sum() < 1:
                continue
            eq, rm = run_weights(O, L, C, H, W, lev=2.0)
            ret, sh, mdd, yr = stats(eq)
            out[label] = (rm.alive, sh, ret, mdd, eq)
            print(f"[#{num}] [{label}] | vivo={str(rm.alive):5s} Sh={sh:5.2f} "
                  f"ret={ret:+5.0f}% MaxDD={mdd:6.1f}%", flush=True)
        if not out:
            continue
        ok = all(v[0] for v in out.values())
        shs = [v[1] for v in out.values()]
        main_label = "2014-2024" if "2014-2024" in out else list(out)[0]
        a_, sh, ret, mdd, eq = out[main_label]
        verdict = ("sirvió" if ok and min(shs) > 0.4
                   else "parcial" if ok and max(shs) > 0.3 else "no sirvió")
        log_experiment_equity(
            name=title, family="quant",
            description=desc + " Motor ejecutable (kill-switch, lag), lev x2.",
            params={"lev": 2.0},
            equity=eq,
            metrics={"Total Return [%]": ret, "Sharpe Ratio": sh, "Max Drawdown [%]": mdd,
                     "Sobrevive todos": ok, "Total Trades": int(len(eq))},
            verdict=verdict,
            notes="; ".join(f"{k}: Sh {v[1]:.2f} vivo {v[0]}" for k, v in out.items()))
        print(f"#{num} registrado -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
