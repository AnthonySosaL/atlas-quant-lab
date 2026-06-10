"""
EXPERIMENTO #4 — TIME-SERIES MOMENTUM (Moskowitz, Ooi & Pedersen 2012).
Cambio de palanca: pasamos a frecuencia DIARIA. La señal es el signo del retorno
de los ultimos LOOKBACK dias (regla, sin ajuste de parametros): long si el momentum
es positivo, short si negativo. Muy pocos trades -> los costes dejan de matar.
Caveat honesto (literatura): el edge de TSMOM se debe en gran parte al volatility
scaling, no a la señal sola; y se valido en carteras diversificadas de futuros,
no en un solo par. Aqui lo probamos crudo en EUR/USD para ver la base.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import numpy as np
import pandas as pd
import vectorbt as vbt

from ml_utils import strat_bar_returns, probabilistic_sharpe_ratio, monte_carlo_permutation
from experiment_logger import log_experiment

H1 = r"D:\ATLAS\data\processed\EURUSD_H1_2019_2024.parquet"
LOOKBACK = 120  # dias (~6 meses), elegido a priori (no ajustado en datos)
FEES, SLIPPAGE = 0.00007, 0.00002


def verdict_from(psr, pval, sharpe, baseline=0.245):
    if pval is not None and pval < 0.05 and psr is not None and psr > 0.95 and (sharpe or 0) > baseline:
        return "sirvió"
    if (psr or 0) > 0.7 or (pval is not None and pval < 0.2):
        return "parcial"
    return "no sirvió"


def main():
    h1 = pd.read_parquet(H1)
    d = h1.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                               "close": "last", "volume": "sum"}).dropna()
    close = d["close"]

    mom = np.log(close).diff(LOOKBACK)
    sig = pd.Series(np.sign(mom), index=close.index).fillna(0)

    long_e, long_x = sig == 1, sig != 1
    short_e, short_x = sig == -1, sig != -1
    pf = vbt.Portfolio.from_signals(
        close=close, entries=long_e, exits=long_x, short_entries=short_e, short_exits=short_x,
        fees=FEES, slippage=SLIPPAGE, init_cash=10000, freq="1D")
    stats = pf.stats()
    sharpe = float(stats.get("Sharpe Ratio", float("nan")))
    n_trades = int(stats.get("Total Trades", 0))

    sr, psr = probabilistic_sharpe_ratio(strat_bar_returns(close, sig))
    _, pval = monte_carlo_permutation(close, sig, n_perm=500)
    verdict = verdict_from(psr, pval, sharpe)
    print(f"trades={n_trades} Sharpe={sharpe:.3f} PSR={psr} MCPT_p={pval} -> {verdict}", flush=True)

    log_experiment(
        name="Time-Series Momentum diario v4",
        family="trend",
        description=("Time-series momentum (Moskowitz, Ooi & Pedersen 2012) a frecuencia DIARIA: "
                     f"long/short por el signo del retorno de los ultimos {LOOKBACK} dias. "
                     "Cambio de palanca para atacar el problema de costes (muy pocos trades). Con costes reales."),
        params={"estrategia": "TSMOM", "frecuencia": "diaria", "lookback_dias": LOOKBACK,
                "fees": FEES, "slippage": SLIPPAGE, "bars": int(len(close))},
        pf=pf, verdict=verdict,
        notes=(f"PSR={psr:.3f}, MCPT p={pval:.3f}, trades={n_trades}. "
               f"Fuente: Moskowitz, Ooi & Pedersen (2012) 'Time Series Momentum'. "
               f"Caveat: la literatura dice que el volatility scaling aporta gran parte del edge "
               f"(lo probaremos en la siguiente). Lookback fijo a priori, no ajustado."))
    print("experimento #4 registrado", flush=True)


if __name__ == "__main__":
    main()
