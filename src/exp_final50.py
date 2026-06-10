"""#50 — CONSOLIDACION FINAL: 49 experimentos, 11 clases de estrategia."""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from exp_phaseC_37_39 import exec_returns
from experiment_logger import log_experiment_equity

r = exec_returns()
eq = 10000 * (1 + r).cumprod()
log_experiment_equity(
    name="CIERRE: 11 clases probadas v50", family="quant",
    description=("Programa completo (49 experimentos, 11 clases): ML precio, TSMOM, intradia sesion, "
                 "sizing/fondeo, regimen macro (manual+4 IA), carry, COT, pairs cointegracion, "
                 "stat-arb PCA, momentum cross-sectional, turn-of-month. NINGUNA clase produce edge "
                 "ejecutable que pase el triple test (OOS temporal + lag ejecutable + Deflated Sharpe) "
                 "con datos retail y costes CFD. La ventaja institucional no esta en la matematica "
                 "(es publica) sino en DATOS (tick/order flow), COSTES (acceso directo) y AMPLITUD "
                 "(miles de instrumentos) - inaccesibles al retail."),
    params={"experimentos": 49, "clases": 11},
    equity=eq,
    metrics={"Sharpe Ratio": float(r.mean() / r.std() * np.sqrt(252)), "Total Trades": 0},
    verdict="no sirvió",
    notes="Veredicto #40 confirmado y extendido a las clases quant institucionales. "
          "Valor real: framework + infra + conocimiento; bot demo x2 midiendo; "
          "opcion 'fondo personal' x1-2 abierta.")
print("#50 registrado", flush=True)
