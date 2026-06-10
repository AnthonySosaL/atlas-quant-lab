"""
labeling.py — Etiquetado TRIPLE-BARRERA (Lopez de Prado, AFML 2018).
Para cada barra t se ponen tres barreras hacia adelante:
  - TP arriba  = close_t * (1 + pt_mult * atr_norm_t)
  - SL abajo   = close_t * (1 - sl_mult * atr_norm_t)
  - tiempo     = max_h barras
La etiqueta es cual se toca PRIMERO (mirando high/low del camino):
  +1 = TP, -1 = SL, 0 = expiro por tiempo.
Esto enseña al modelo algo accionable (no "subio/bajo la proxima vela", que es ruido).
"""
import numpy as np
import pandas as pd


def triple_barrier_labels(close, high, low, atr_norm,
                          pt_mult=2.0, sl_mult=2.0, max_h=24):
    c = close.to_numpy(dtype="float64")
    h = high.to_numpy(dtype="float64")
    lo = low.to_numpy(dtype="float64")
    a = atr_norm.to_numpy(dtype="float64")
    n = len(c)
    labels = np.zeros(n, dtype="int8")

    for i in range(n):
        ai = a[i]
        if not np.isfinite(ai) or ai <= 0:
            labels[i] = 0
            continue
        up = c[i] * (1.0 + pt_mult * ai)
        dn = c[i] * (1.0 - sl_mult * ai)
        end = i + max_h if i + max_h < n else n - 1
        lab = 0
        j = i + 1
        while j <= end:
            if h[j] >= up:
                lab = 1
                break
            if lo[j] <= dn:
                lab = -1
                break
            j += 1
        labels[i] = lab

    return pd.Series(labels, index=close.index, name="label")
