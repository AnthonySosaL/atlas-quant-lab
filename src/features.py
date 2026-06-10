"""
features.py — ingenieria de features SIN lookahead para EUR/USD H1.
Todas las features usan solo informacion pasada (rolling/diff hacia atras).
Base: evidencia 2024 de que el feature engineering con conocimiento de dominio
es lo que mas rinde en FX (ver ATLAS-fuentes-y-autores).
"""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low = df["close"], df["high"], df["low"]
    out = pd.DataFrame(index=df.index)
    logc = np.log(close)
    ret = logc.diff()

    # Retornos a varios rezagos (pasado)
    out["ret_1"] = ret
    for k in (2, 3, 6, 12, 24):
        out[f"ret_{k}"] = logc.diff(k)

    # Volatilidad rolling (pasado)
    for w in (12, 24, 72):
        out[f"vol_{w}"] = ret.rolling(w).std()

    # ATR(14) y su version normalizada por precio
    prev_close = close.shift()
    tr = pd.concat([(high - low),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    out["atr_norm"] = out["atr_14"] / close

    # RSI(14)
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi_14"] = 100 - 100 / (1 + up / (down + 1e-12))

    # Distancia relativa a medias (pasado)
    for w in (20, 50, 100):
        sma = close.rolling(w).mean()
        out[f"dist_sma_{w}"] = (close - sma) / sma

    # Momentum
    out["mom_24"] = close / close.shift(24) - 1

    # Tiempo (sin lookahead)
    out["hour"] = df.index.hour
    out["dow"] = df.index.dayofweek

    return out
