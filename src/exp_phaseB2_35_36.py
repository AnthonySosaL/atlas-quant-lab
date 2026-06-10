"""
#35: ¿añadir la CURVA DE TASAS (term spread TNX-IRX, hint del #24) al filtro ayuda?
#36: ¿el cuello de botella es la ESTRATEGIA o las REGLAS del prop firm?
     Misma estrategia ejecutable SIN las reglas (sin daily-loss kill / sin floor DD):
     mide la calidad intrinseca -> separa "mala estrategia" de "reglas incompatibles".
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import config
from regime import risk_off_series
from exec_engine import load_ohlc, stats, EARLY8
from exp_phaseB_33_34 import reactive, MODERN15, MACRO
from experiment_logger import log_experiment_equity


def reactive_returns_no_rules(O, L, C, ro, lev, phi=0.5, cap=0.03, slip=0.002):
    """Retornos diarios de la estrategia ejecutable SIN RiskManager (sin reglas prop)."""
    rets_c = C.pct_change()
    prevC = C.shift(1)
    gap, trough = (O / prevC - 1), (L / prevC - 1)
    vol = rets_c.rolling(config.VOL_WINDOW).std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    rp = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    out = {}
    for t in range(config.VOL_WINDOW + 1, len(C)):
        if ro[t - 1]:
            r = 0.0
        else:
            w = rp.iloc[t - 1]
            g = float((w * gap.iloc[t]).sum()) * lev
            tr = float((w * trough.iloc[t]).sum()) * lev
            full = float((w * rets_c.iloc[t]).sum()) * lev
            if ro[t]:
                r = phi * full
                if phi * tr <= -cap or phi * g <= -cap:
                    r = min(r, -cap) - slip
            elif g <= -cap:
                r = g - slip
            elif tr <= -cap:
                r = -cap - slip
            else:
                r = full
        out[C.index[t]] = r
    return pd.Series(out)


def main():
    periods = {"2014-2024": load_ohlc(MODERN15, "2014-01-01", "2024-12-31"),
               "2007-2013": load_ohlc(EARLY8, "2007-01-01", "2013-12-31")}
    m = pd.read_parquet(MACRO)
    m.index = m.index.normalize()
    term = (m["TNX"] - m["IRX"])

    # ---------- #35: curva de tasas ----------
    print("== #35: filtro + curva invertida (term<0 => risk-off) ==", flush=True)
    rows = {}
    for label, (O, L, C) in periods.items():
        base_ro = risk_off_series(vix_level=28, credit_win=40).reindex(
            C.index, method="ffill").fillna(True)
        t_inv = (term.reindex(C.index, method="ffill") < 0)
        for name, ro in [("sin curva", base_ro), ("con curva", base_ro | t_inv)]:
            eq, rm = reactive(O, L, C, ro.to_numpy(), np.full(len(C), 2.0))
            ret, sh, mdd, yr = stats(eq)
            rows[(label, name)] = (rm.alive, sh, ret)
            print(f"  [{label}] {name}: vivo={rm.alive} Sh={sh:5.2f} ret={ret:+5.0f}%", flush=True)
    helps = (rows[("2014-2024", "con curva")][1] > rows[("2014-2024", "sin curva")][1] and
             rows[("2007-2013", "con curva")][1] > rows[("2007-2013", "sin curva")][1])
    eq_dummy, _ = reactive(*periods["2014-2024"],
                           risk_off_series(28, credit_win=40).reindex(
                               periods["2014-2024"][2].index, method="ffill").fillna(True).to_numpy(),
                           np.full(len(periods["2014-2024"][2]), 2.0))
    log_experiment_equity(
        name="Curva de tasas como filtro v35", family="bot",
        description="Añadir term-spread invertido (TNX-IRX<0) como condicion extra de risk-off "
                    "(hint de feature importance #24). Reactivo ejecutable x2.",
        params={"regla": "term<0 => flat", "base": "VIX28/cw40"},
        equity=eq_dummy,
        metrics={"Mejora ambos periodos": helps,
                 "Sh con curva 14-24": rows[("2014-2024", "con curva")][1],
                 "Sh sin curva 14-24": rows[("2014-2024", "sin curva")][1],
                 "Sharpe Ratio": rows[("2014-2024", "con curva")][1], "Total Trades": 0},
        verdict="sirvió" if helps else "no sirvió",
        notes=str({f"{k[0]}|{k[1]}": f"Sh {v[1]:.2f}" for k, v in rows.items()}))
    print(f"#35 registrado -> {'sirvio' if helps else 'no sirvio'}", flush=True)

    # ---------- #36: ¿estrategia o reglas? ----------
    print("== #36: calidad intrinseca SIN reglas prop ==", flush=True)
    notes = []
    for label, (O, L, C) in periods.items():
        ro = risk_off_series(28, credit_win=40).reindex(C.index, method="ffill").fillna(True).to_numpy()
        for lev in [2.0, 3.0, 4.0]:
            r = reactive_returns_no_rules(O, L, C, ro, lev)
            eqf = 10000 * (1 + r).cumprod()
            sh = r.mean() / r.std() * np.sqrt(252) if r.std() else np.nan
            mdd = (eqf / eqf.cummax() - 1).min() * 100
            cagr = ((eqf.iloc[-1] / eqf.iloc[0]) ** (252 / len(r)) - 1) * 100
            notes.append(f"[{label}] x{lev}: Sh {sh:.2f}, CAGR {cagr:+.1f}%, MaxDD {mdd:.1f}%")
            print(f"  [{label}] x{lev}: Sh={sh:5.2f} CAGR={cagr:+5.1f}% MaxDD={mdd:6.1f}%", flush=True)
    log_experiment_equity(
        name="Calidad intrinseca sin reglas prop v36", family="bot",
        description="La estrategia ejecutable SIN daily-loss/max-DD del prop firm: ¿la estrategia es "
                    "mala o las reglas son el cuello de botella? Si el MaxDD intrinseco >>10%, las "
                    "reglas del challenge son incompatibles con esta clase de estrategia a ese leverage.",
        params={"filtro": "VIX28/cw40", "phi": 0.5, "levs": [2, 3, 4]},
        equity=eq_dummy,
        metrics={"Total Trades": 0, "Sharpe Ratio": 0},
        verdict="parcial",
        notes=" | ".join(notes))
    print("#36 registrado", flush=True)


if __name__ == "__main__":
    main()
