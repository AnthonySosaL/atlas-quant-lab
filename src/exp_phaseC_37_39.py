"""
#37: ¿Se puede PASAR un challenge con la config ejecutable? (Monte Carlo, sin limite de tiempo)
#38: DEFLATED SHARPE — ¿el Sharpe 0.40 ejecutable es real tras ~40 configuraciones probadas?
     (Bailey & Lopez de Prado: el mejor de N intentos sobre ruido puro tambien luce bien.)
#39: EV del negocio completo con los numeros ejecutables.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import norm

from regime import risk_off_series
from exec_engine import load_ohlc, EARLY8
from exp_phaseB_33_34 import MODERN15
from exp_phaseB2_35_36 import reactive_returns_no_rules
from experiment_logger import log_experiment_equity

FEE, PAYOUT_SPLIT = 500.0, 0.80


def exec_returns():
    rs = []
    for instr, a, b in [(EARLY8, "2007-01-01", "2013-12-31"),
                        (MODERN15, "2014-01-01", "2024-12-31")]:
        O, L, C = load_ohlc(instr, a, b)
        ro = risk_off_series(28, credit_win=40).reindex(C.index, method="ffill").fillna(True).to_numpy()
        rs.append(reactive_returns_no_rules(O, L, C, ro, lev=2.0))
    return pd.concat(rs)


def sim_challenge(r, max_days, n_sims=4000, block=5, seed=0,
                  target=0.10, daily=0.05, max_dd=0.10, min_days=4):
    rng = np.random.default_rng(seed)
    r = np.asarray(r); n = len(r); p = 0; days = []
    for _ in range(n_sims):
        eq = peak = 1.0; day = 0; out = None
        while day < max_days and out is None:
            s = rng.integers(0, n); blk = r[s:s + block]
            if len(blk) < block:
                blk = np.concatenate([blk, r[:block - len(blk)]])
            for ret in blk:
                day += 1; eq0 = eq; eq *= (1 + ret)
                if eq / eq0 - 1 <= -daily: out = "x"; break
                peak = max(peak, eq)
                if eq / peak - 1 <= -max_dd: out = "x"; break
                if eq - 1 >= target and day >= min_days: out = "pass"; days.append(day); break
                if day >= max_days: break
            if out: break
        if out == "pass": p += 1
    return p / n_sims, (np.median(days) if days else None)


def main():
    r = exec_returns()
    eq = 10000 * (1 + r).cumprod()
    sh = r.mean() / r.std() * np.sqrt(252)
    T = len(r)
    print(f"retornos ejecutables 2007-2024: {T} dias, Sharpe={sh:.3f}", flush=True)

    # ---------- #37 ----------
    print("== #37: P(pasar) ejecutable (x2, sin limite / 1 año / 2 años) ==", flush=True)
    rows = []
    for md in [252, 504, 2000]:
        p, med = sim_challenge(r.values, md)
        rows.append((md, p, med))
        print(f"  max {md}d: P(pasar)={p*100:5.1f}%  mediana dias={med}", flush=True)
    p2000 = rows[-1][1]
    v37 = "parcial" if p2000 > 0.3 else "no sirvió"
    log_experiment_equity(
        name="P(pasar) ejecutable v37", family="risk",
        description="Monte Carlo del challenge (objetivo 10%, DD 10%, daily 5%) con los retornos "
                    "EJECUTABLES (lag honesto + kill-switch, x2). Sin limite de tiempo incluido.",
        params={"lev": 2.0, "horizontes": [252, 504, 2000]},
        equity=eq,
        metrics={"P pasar 1y (%)": rows[0][1]*100, "P pasar 2y (%)": rows[1][1]*100,
                 "P pasar sin limite (%)": rows[2][1]*100,
                 "Mediana dias (sin limite)": rows[2][2],
                 "Sharpe Ratio": sh, "Total Trades": 0},
        verdict=v37,
        notes=f"Sharpe ejecutable {sh:.2f}. " + "; ".join(f"{md}d: {p*100:.1f}% (med {m})" for md, p, m in rows))
    print(f"#37 registrado -> {v37}", flush=True)

    # ---------- #38: Deflated Sharpe ----------
    print("== #38: Deflated Sharpe (correccion por multiple testing) ==", flush=True)
    N = 40                                    # ~configuraciones/experimentos probados
    g = 0.5772156649
    sr_d = sh / np.sqrt(252)                  # Sharpe diario observado
    std0 = np.sqrt(1.0 / T)                   # std del SR diario bajo la nula
    e_max = std0 * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    sr_star_ann = e_max * np.sqrt(252)
    skew, kurt = r.skew(), r.kurtosis() + 3
    denom = np.sqrt(max(1e-12, 1 - skew * sr_d + (kurt - 1) / 4 * sr_d ** 2))
    z = (sr_d - e_max) * np.sqrt(T - 1) / denom
    dsr = float(norm.cdf(z))
    print(f"  Sharpe obs={sh:.3f} | E[max Sharpe de {N} intentos sobre RUIDO]={sr_star_ann:.3f} | "
          f"DSR={dsr:.3f}", flush=True)
    significant = dsr > 0.95
    v38 = "sirvió" if significant else "no sirvió"
    log_experiment_equity(
        name="Deflated Sharpe del ejecutable v38", family="risk",
        description=f"Bailey & Lopez de Prado: tras probar ~{N} configuraciones, el mejor Sharpe "
                    "esperado SOLO POR AZAR se compara con el observado. DSR>0.95 = edge real.",
        params={"N_trials": N, "T_dias": int(T)},
        equity=eq,
        metrics={"Sharpe observado": round(sh, 3), "E[max] por azar": round(sr_star_ann, 3),
                 "DSR": round(dsr, 3), "Significativo": significant,
                 "Sharpe Ratio": sh, "Total Trades": 0},
        verdict=v38,
        notes=f"DSR={dsr:.3f}: {'el edge sobrevive la correccion' if significant else 'NO distinguible del mejor resultado por azar tras la busqueda'}.")
    print(f"#38 registrado -> {v38}", flush=True)

    # ---------- #39: EV del negocio ----------
    print("== #39: EV del negocio (ejecutable) ==", flush=True)
    p_pass = p2000
    med_days = rows[-1][2]
    # fase fondeada x2 ejecutable: cobro esperado aprox = CAGR*split*vida (2y) sobre 100k
    cagr = (1 + r.mean()) ** 252 - 1
    e_extract = 100_000 * max(0.0, cagr) * PAYOUT_SPLIT * 2
    ev = -FEE + p_pass * e_extract
    yrs = (med_days or 9999) / 252
    print(f"  P(pasar)={p_pass*100:.0f}% | mediana {yrs:.1f} AÑOS para pasar | "
          f"CAGR ejecutable={cagr*100:.1f}% | EV/intento=${ev:,.0f}", flush=True)
    v39 = "sirvió" if ev > 1000 and yrs < 1.5 else "no sirvió"
    log_experiment_equity(
        name="EV del negocio ejecutable v39", family="risk",
        description="EV por intento con los numeros EJECUTABLES (no los clarividentes): "
                    "P(pasar) sin limite + cobro esperado de la fase fondeada (CAGR*split*2y).",
        params={"fee": FEE, "split": PAYOUT_SPLIT, "lev": 2.0},
        equity=eq,
        metrics={"P pasar (%)": round(p_pass*100, 1), "Años para pasar (mediana)": round(yrs, 1),
                 "CAGR ejecutable (%)": round(cagr*100, 2), "EV intento ($)": round(ev, 0),
                 "Sharpe Ratio": sh, "Total Trades": 0},
        verdict=v39,
        notes=f"Comparar con los numeros clarividentes de #17 (~82% / ~5 meses / +$9k): "
              f"la version ejecutable da {p_pass*100:.0f}% / {yrs:.1f} años / ${ev:,.0f}.")
    print(f"#39 registrado -> {v39}", flush=True)


if __name__ == "__main__":
    main()
