"""Estrategia ATLAS: cartera diversificada LONG-only ponderada por riesgo inverso (risk parity).
Honesto: cosecha BETA diversificado con riesgo balanceado entre clases (FX, metales, indices,
energia). No es alfa secreta; es exposicion disciplinada y diversificada. El edge del negocio
esta en el SIZING + la gestion de riesgo (ver risk.py), no en predecir el mercado.
"""
import numpy as np
import config


def target_weights(price_panel, vol_window=config.VOL_WINDOW):
    """price_panel: DataFrame de precios (dias x instrumentos) hasta HOY inclusive.
    Devuelve pesos long-only que suman 1, inversos a la volatilidad reciente (risk parity)."""
    rets = price_panel.pct_change().tail(vol_window)
    vol = rets.std()
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    w = inv / inv.sum()
    return w.fillna(0.0)


def portfolio_daily_vol(price_panel, weights, vol_window=config.VOL_WINDOW):
    """Volatilidad diaria reciente de la cartera con los pesos dados."""
    rets = price_panel.pct_change().tail(vol_window)
    return float((rets * weights).sum(axis=1).std())


def vol_target_leverage(price_panel, weights, target_vol=config.TARGET_VOL,
                        max_lev=config.MAX_LEVERAGE, vol_window=config.VOL_WINDOW):
    """Apalancamiento DINAMICO = vol objetivo / vol realizada. Cuando la vol se dispara
    (crash), el leverage cae solo -> proteccion. Tope en max_lev. Es gestion de riesgo
    institucional estandar (vol targeting), no curve-fitting."""
    pv = portfolio_daily_vol(price_panel, weights, vol_window)
    if pv <= 0 or not np.isfinite(pv):
        return 0.0
    target_daily = target_vol / np.sqrt(252)
    return float(min(max_lev, target_daily / pv))

