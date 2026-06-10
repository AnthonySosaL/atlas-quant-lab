"""Configuracion del bot ATLAS (objetivo: aprobar fondeos y cobrar)."""

INSTRUMENTS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
               "XAUUSD", "XAGUSD", "SP500", "NAS100", "DAX", "FTSE100", "BRENT", "WTI"]
DATA_DIR = r"D:\ATLAS\data\basket"

VOL_WINDOW = 60        # ventana para la volatilidad (risk parity)
REBALANCE_DAYS = 1     # rebalanceo diario

# Sizing por fase (hallazgo de la investigacion: agresivo para pasar, conservador para ordeñar)
CHALLENGE_LEVERAGE = 4.0
FUNDED_LEVERAGE = 2.0

# Volatility targeting (proteccion ante crashes: baja exposicion cuando la vol sube)
TARGET_VOL = 0.095        # vol anual objetivo de la cartera
MAX_LEVERAGE = 4.0        # tope de apalancamiento

# Reglas tipo FTMO
PROFIT_TARGET = 0.10
DAILY_LOSS_LIMIT = 0.05
MAX_DRAWDOWN = 0.10        # del balance inicial (floor estatico)
INITIAL_BALANCE = 100_000.0
