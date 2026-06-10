"""
ml_utils.py — utilidades de validacion honesta (anti data-leakage / anti autoengaño).
Base: Lopez de Prado (AFML 2018), Bailey & Lopez de Prado (PSR/DSR), Aronson (MCPT).
"""
import numpy as np
import pandas as pd
import vectorbt as vbt
from scipy.stats import norm

FEES = 0.00007
SLIPPAGE = 0.00002
FREQ = "1h"
INIT_CASH = 10000


def purged_split(n, train_frac=0.7, embargo=24):
    """Split cronologico con embargo: el test es el futuro; se purgan `embargo`
    barras al final del train para que las etiquetas (que miran adelante) no filtren."""
    split = int(n * train_frac)
    train_end = max(0, split - embargo)
    return slice(0, train_end), slice(split, n)


def signals_to_portfolio(close, sig, fees=FEES, slippage=SLIPPAGE):
    """sig in {-1,0,1} -> portfolio vectorbt long/short/flat con costes reales."""
    sig = sig.reindex(close.index).fillna(0)
    long_e, long_x = sig == 1, sig != 1
    short_e, short_x = sig == -1, sig != -1
    return vbt.Portfolio.from_signals(
        close=close, entries=long_e, exits=long_x,
        short_entries=short_e, short_exits=short_x,
        fees=fees, slippage=slippage, init_cash=INIT_CASH, freq=FREQ)


def strat_bar_returns(close, sig):
    """Retorno por barra de la estrategia (sin costes), usando la señal de la barra
    anterior (sin lookahead). Para tests estadisticos (PSR/MCPT)."""
    mkt = np.log(close).diff()
    return (sig.shift(1).reindex(close.index).fillna(0) * mkt).dropna()


def probabilistic_sharpe_ratio(returns, sr_benchmark=0.0):
    """PSR (Bailey & Lopez de Prado): prob. de que el SR real > sr_benchmark,
    corrigiendo por sesgo, curtosis y tamaño de muestra. Devuelve (sr, psr)."""
    r = pd.Series(returns).dropna()
    if len(r) < 10 or r.std() == 0:
        return None, None
    sr = r.mean() / r.std()
    T = len(r)
    skew = r.skew()
    kurt = r.kurtosis() + 3.0  # pandas da exceso de curtosis
    denom = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2))
    z = (sr - sr_benchmark) * np.sqrt(T - 1) / denom
    return sr, float(norm.cdf(z))


def monte_carlo_permutation(close, sig, n_perm=1000, seed=42):
    """MCPT: ¿la señal real bate a versiones permutadas (mismas posiciones, tiempos al azar)?
    p-value = fraccion de permutaciones con SR >= SR real. p bajo => la señal NO es suerte."""
    rng = np.random.default_rng(seed)
    real = strat_bar_returns(close, sig)
    if real.std() == 0:
        return None, None
    real_sr = real.mean() / real.std()
    mkt = np.log(close).diff().reindex(sig.index)
    s = sig.to_numpy().copy()
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(s)
        pr = (pd.Series(perm, index=sig.index).shift(1) * mkt).dropna()
        if pr.std() == 0:
            continue
        if pr.mean() / pr.std() >= real_sr:
            count += 1
    return real_sr, (count + 1) / (n_perm + 1)
