"""
EXPERIMENTO #11 — EV REAL del negocio de prop firms (challenge + fase FONDEADA).
Pasar es la mitad: el dinero se hace COBRANDO payouts de la cuenta fondeada antes de
reventarla. Aqui modelo la fase fondeada por Monte Carlo (reglas FTMO: DD max 10% del
inicial, perdida diaria 5%, split 80%, retiro de beneficio cada ~mes) y combino con
P(pasar) y el fee para el EV por intento. Objetivo directo: ¿se gana dinero con esto?
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from prop_challenge import simulate, basket_returns
from experiment_logger import log_experiment_equity

ACCOUNT = 100_000.0
FEE = 500.0
SPLIT = 0.80
MAX_DD = 0.10          # 10% del inicial (floor estatico en 0.90)
DAILY_LOSS = 0.05
PAYOUT_DAYS = 21       # retiro de beneficio ~mensual
MAX_MONTHS = 24
CHALLENGE_LEV = 4      # sizing del challenge (mejor de #9/#10)


def simulate_funded(r, lev, n_sims=4000, seed=1):
    rng = np.random.default_rng(seed)
    r = np.asarray(r, dtype="float64"); n = len(r)
    floor = 1.0 - MAX_DD
    extracted = np.zeros(n_sims)
    for s in range(n_sims):
        eq = 1.0; tot = 0.0; bust = False; months = 0
        while months < MAX_MONTHS and not bust:
            for _ in range(PAYOUT_DAYS):
                ret = r[rng.integers(0, n)]
                eq0 = eq
                eq *= (1 + ret * lev)
                if eq / eq0 - 1 <= -DAILY_LOSS or eq <= floor:
                    bust = True; break
            if bust:
                break
            months += 1
            if eq > 1.0:                 # retiro del beneficio (balance vuelve al inicial)
                tot += (eq - 1.0) * SPLIT
                eq = 1.0
        extracted[s] = tot
    return extracted.mean() * ACCOUNT, (extracted > 0).mean()


def main():
    ew = basket_returns()
    p_pass = simulate(ew, CHALLENGE_LEV)["P_pass"]
    print(f"P(pasar challenge) con x{CHALLENGE_LEV} = {p_pass*100:.1f}%", flush=True)
    print("Fase fondeada (E[$ cobrado por cuenta fondeada] y EV total por intento):", flush=True)

    funded_levs = [1, 2, 3, 4]
    rows = []
    for L in funded_levs:
        e_extracted, p_anypay = simulate_funded(ew, L)
        ev = -FEE + p_pass * e_extracted   # EV por intento de challenge
        rows.append({"funded_lev": L, "E_cobro_fondeada": e_extracted,
                     "P_algun_payout": p_anypay, "EV_por_intento": ev})
        print(f"  funded x{L}: E[cobro]=${e_extracted:,.0f}  P(algun payout)={p_anypay*100:.0f}%  "
              f"EV/intento=${ev:,.0f}", flush=True)

    rt = pd.DataFrame(rows).set_index("funded_lev")
    best = rt["EV_por_intento"].idxmax()
    best_ev = rt.loc[best, "EV_por_intento"]
    verdict = ("sirvió" if best_ev > 0 else "no sirvió")
    print(f"MEJOR: funded x{best} -> EV/intento=${best_ev:,.0f} -> {verdict}", flush=True)

    ef = go.Figure()
    ef.add_trace(go.Bar(x=[f"x{L}" for L in funded_levs],
                        y=[rt.loc[L, "EV_por_intento"] for L in funded_levs],
                        marker_color=["#2ecc71" if rt.loc[L, "EV_por_intento"] > 0 else "#e74c3c" for L in funded_levs]))
    ef.update_layout(title="EV por intento de challenge segun el sizing de la cuenta fondeada",
                     xaxis_title="leverage en cuenta fondeada", yaxis_title="EV ($)")

    equity = (1 + ew).cumprod() * 10000
    metrics = {"P pasar (%)": round(p_pass*100, 1), "Mejor EV intento ($)": round(best_ev, 0),
               "Mejor funded leverage": int(best), "E cobro fondeada ($)": round(rt.loc[best, "E_cobro_fondeada"], 0),
               "P algun payout (%)": round(rt.loc[best, "P_algun_payout"]*100, 0), "Total Trades": 0}
    log_experiment_equity(
        name="EV real prop firm (challenge+fondeo) v11", family="risk",
        description=("Monte Carlo de la fase FONDEADA (reglas FTMO: DD 10%, perdida diaria 5%, split 80%, "
                     "retiro mensual) combinado con P(pasar) y el fee, para el EV REAL por intento segun "
                     "el sizing en la cuenta fondeada. Responde: ¿se gana dinero operando prop firms?"),
        params={"account": ACCOUNT, "fee": FEE, "split": SPLIT, "max_dd": MAX_DD,
                "daily_loss": DAILY_LOSS, "challenge_lev": CHALLENGE_LEV, "funded_levs": funded_levs},
        equity=equity, metrics=metrics, extra_fig=ef, table_df=rt.round(2), verdict=verdict,
        notes=(f"P(pasar)={p_pass*100:.1f}%. Mejor EV/intento=${best_ev:,.0f} con funded x{best}. "
               "Honesto: usa solo BETA del basket 2019-24 (período alcista) -> optimista; en mercado "
               "feo cae. Pero muestra la mecanica real: el dinero esta en sobrevivir la fase fondeada "
               "con sizing conservador para cobrar varios payouts. Sin alfa, todo depende del beta + sizing."))
    print("experimento #11 registrado", flush=True)


if __name__ == "__main__":
    main()
