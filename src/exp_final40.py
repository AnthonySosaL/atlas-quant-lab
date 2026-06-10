"""
#40 — VEREDICTO DE PRODUCCION (consolidacion de los 39 experimentos).
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from exp_phaseC_37_39 import exec_returns
from experiment_logger import log_experiment_equity

r = exec_returns()
eq = 10000 * (1 + r).cumprod()
sh = r.mean() / r.std() * np.sqrt(252)
yr = eq.groupby(eq.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)
ef = go.Figure()
ef.add_trace(go.Bar(x=[str(y) for y in yr.index], y=yr.values,
                    marker_color=["#2ecc71" if v > 0 else "#e74c3c" for v in yr.values]))
ef.update_layout(title="Config ejecutable final (x2) — por año 2007-2024", xaxis_title="año", yaxis_title="%")

log_experiment_equity(
    name="VEREDICTO FINAL 40 experimentos v40", family="risk",
    description=("Consolidacion: (1) precio-solo sin edge (#1-8). (2) El dinero del fondeo es sizing, "
                 "pero el limite de 1 mes lo mata (#9-17). (3) El filtro macro Sharpe 1.23 era en gran "
                 "parte clarividencia same-day (#27). (4) La version EJECUTABLE sobrevive solo a x<=2 "
                 "con Sharpe ~0.4 y ~2%/año (#28-36), tarda 2.3 AÑOS de mediana en pasar un challenge "
                 "(#37) y su Sharpe NO supera el Deflated Sharpe test tras ~40 intentos (DSR 0.35, #38). "
                 "(5) EV nominal +$1.7k pero impracticable (#39). CONCLUSION: con datos retail y "
                 "rebalanceo diario NO existe un edge desplegable que pase challenges con expectativa "
                 "positiva real. El ~7% de aprobacion del sector refleja esta matematica."),
    params={"experimentos_totales": 40, "config_final": "basket+filtro VIX28/cw40, phi 0.5, kill 3%, x2"},
    equity=eq,
    metrics={"Sharpe ejecutable": round(sh, 3), "DSR": 0.353, "P pasar 1y (%)": 8.6,
             "Mediana años para pasar": 2.3, "Sharpe Ratio": sh, "Total Trades": 0},
    extra_fig=ef, verdict="no sirvió",
    notes=("LO QUE SI VALE: framework de validacion que cazo 6+ ilusiones (incluida la nuestra), "
           "infra completa (bot+MCP+dashboard+simulador), y el conocimiento exacto de por que falla. "
           "Bot demo ajustado a x2 (config ejecutable) como instrumento de MEDICION (phi real, "
           "slippage real, swaps). Direcciones genuinas futuras: carry/tasas FRED, posicionamiento COT, "
           "o usar el basket+filtro a x1-2 como inversion personal de largo plazo (fuera de reglas prop)."))
print(f"#40 registrado. Sharpe ejecutable final: {sh:.3f}", flush=True)
