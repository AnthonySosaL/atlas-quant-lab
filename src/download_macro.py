"""
Descarga indicadores MACRO / cross-asset (gratis, Yahoo) para el filtro de regimen.
La idea: salir del precio-solo. Estos datos (miedo, credito, tasas) a veces avisan ANTES
de un crash -> de-riesgar el bot a tiempo (lo que el precio rezagado no logro en COVID).
Guarda en data\\macro\\macro.parquet (precios de cierre diarios).
"""
import os
import yfinance as yf

OUT = r"D:\ATLAS\data\macro"
os.makedirs(OUT, exist_ok=True)

TICKERS = {
    "VIX": "^VIX",      # indice del miedo (vol implicita del S&P)
    "TNX": "^TNX",      # rendimiento bono 10 años
    "IRX": "^IRX",      # T-bill 13 semanas (tasa corta)
    "HYG": "HYG",       # ETF credito high-yield (riesgo)
    "LQD": "LQD",       # ETF credito investment-grade
    "DXY": "DX-Y.NYB",  # indice del dolar
}


def main():
    raw = yf.download(list(TICKERS.values()), start="2006-01-01", end="2025-01-01",
                      progress=False, auto_adjust=True)["Close"]
    raw = raw.rename(columns={v: k for k, v in TICKERS.items()})
    raw.index = raw.index.tz_localize("UTC") if raw.index.tz is None else raw.index
    raw.to_parquet(os.path.join(OUT, "macro.parquet"))
    print("guardado:", raw.shape, flush=True)
    print("rango:", raw.index.min().date(), "->", raw.index.max().date(), flush=True)
    print("cobertura por indicador (primer dato):", flush=True)
    for c in raw.columns:
        s = raw[c].dropna()
        print(f"  {c}: {len(s)} dias, desde {s.index.min().date()}", flush=True)


if __name__ == "__main__":
    main()
