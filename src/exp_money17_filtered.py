"""
EXPERIMENTO #17 — EL DINERO REAL del bot CON filtro macro (vs sin filtro).
Calcula P(pasar) (a 30 y 60 dias) y el EV de la fase fondeada usando los retornos del bot
CON el filtro de regimen macro (validado en #16). Compara contra el bot sin filtro.
Responde, con el edge ya validado: ¿cuanto dinero, de verdad?
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
import strategy
from regime import risk_off_series
from exp_macro16_validate import load_long
from exp_funded11_ev import simulate_funded, FEE
from experiment_logger import log_experiment_equity


def strategy_returns(panel, rets, ro, use_filter):
    """Retorno diario UNLEVERED del bot (risk parity), 0 en dias risk-off si use_filter."""
    out = {}
    for t in range(config.VOL_WINDOW + 1, len(panel)):
        w = strategy.target_weights(panel.iloc[:t])
        r = float((w * rets.iloc[t]).sum())
        if use_filter and bool(ro.iloc[t]):
            r = 0.0
        out[panel.index[t]] = r
    return pd.Series(out)


def sim_challenge(r, lev, max_days, n_sims=4000, block=5, seed=0,
                  target=0.10, daily=0.05, max_dd=0.10, min_days=4):
    rng = np.random.default_rng(seed)
    r = np.asarray(r); n = len(r); p = 0
    for _ in range(n_sims):
        eq = peak = 1.0; day = 0; out = None
        while day < max_days and out is None:
            s = rng.integers(0, n); blk = r[s:s + block]
            if len(blk) < block:
                blk = np.concatenate([blk, r[:block - len(blk)]])
            for ret in blk:
                day += 1; eq0 = eq; eq *= (1 + ret * lev)
                if eq / eq0 - 1 <= -daily:
                    out = "daily"; break
                peak = max(peak, eq)
                if eq / peak - 1 <= -max_dd:
                    out = "dd"; break
                if eq - 1 >= target and day >= min_days:
                    out = "pass"; break
                if day >= max_days:
                    break
            if out:
                break
        if out == "pass":
            p += 1
    return p / n_sims


def main():
    panel = load_long()
    rets = panel.pct_change()
    ro = risk_off_series().reindex(panel.index, method="ffill").fillna(False)

    r_filt = strategy_returns(panel, rets, ro, True)
    r_base = strategy_returns(panel, rets, ro, False)

    print("== P(pasar) por leverage y limite de tiempo ==", flush=True)
    print("            | SIN filtro 30d/60d | CON filtro 30d/60d", flush=True)
    LEV = 3
    for lev in [3, 4]:
        b30 = sim_challenge(r_base.values, lev, 30); b60 = sim_challenge(r_base.values, lev, 60)
        f30 = sim_challenge(r_filt.values, lev, 30); f60 = sim_challenge(r_filt.values, lev, 60)
        print(f"  leverage x{lev} |   {b30*100:4.0f}% / {b60*100:4.0f}%     |   "
              f"{f30*100:4.0f}% / {f60*100:4.0f}%", flush=True)

    # EV (challenge 30d x3 + fase fondeada x2) CON filtro
    p_pass = sim_challenge(r_filt.values, LEV, 30)
    e_ext, p_any = simulate_funded(r_filt.values, 2)
    ev = -FEE + p_pass * e_ext
    # comparacion sin filtro
    p_pass_b = sim_challenge(r_base.values, LEV, 30)
    e_ext_b, _ = simulate_funded(r_base.values, 2)
    ev_b = -FEE + p_pass_b * e_ext_b
    print(f"\n== EV (challenge x3 a 30d + fondeo x2) ==", flush=True)
    print(f"  SIN filtro: P(pasar)={p_pass_b*100:.0f}%  E[cobro]=${e_ext_b:,.0f}  EV/intento=${ev_b:,.0f}", flush=True)
    print(f"  CON filtro: P(pasar)={p_pass*100:.0f}%  E[cobro]=${e_ext:,.0f}  EV/intento=${ev:,.0f}  "
          f"P(algun payout)={p_any*100:.0f}%", flush=True)

    verdict = "sirvió" if ev > ev_b and ev > 0 else "parcial"
    ef = go.Figure()
    ef.add_trace(go.Bar(x=["SIN filtro", "CON filtro macro"], y=[ev_b, ev],
                        marker_color=["#e74c3c", "#2ecc71"]))
    ef.update_layout(title="EV por intento (challenge 30d x3 + fondeo x2): filtro macro vs sin",
                     xaxis_title="", yaxis_title="EV ($)")
    equity = (1 + r_filt).cumprod() * 10000
    metrics = {"P pasar 30d (%)": round(p_pass * 100, 0), "EV intento ($)": round(ev, 0),
               "EV sin filtro ($)": round(ev_b, 0), "E cobro fondeada ($)": round(e_ext, 0),
               "P algun payout (%)": round(p_any * 100, 0), "Total Trades": 0}
    log_experiment_equity(
        name="Dinero real con filtro macro v17", family="risk",
        description=("EV del negocio (challenge 30d + fase fondeada) usando los retornos del bot CON "
                     "el filtro de regimen macro (validado en #16), comparado contra sin filtro. "
                     "Limite de challenge REALISTA de 30 dias (corregido tras feedback del usuario)."),
        params={"challenge_lev": LEV, "funded_lev": 2, "challenge_days": 30, "fee": FEE},
        equity=equity, metrics=metrics, extra_fig=ef, verdict=verdict,
        notes=(f"CON filtro: P(pasar 30d)={p_pass*100:.0f}%, EV/intento=${ev:,.0f} (vs sin filtro ${ev_b:,.0f}). "
               "El filtro reduce busts -> la fase fondeada sobrevive mas -> mas cobros. Sigue siendo beta "
               "cronometrada y un solo camino; falta forward test live."))
    print("experimento #17 registrado", flush=True)


if __name__ == "__main__":
    main()
