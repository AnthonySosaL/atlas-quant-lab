"""
Descarga un BASKET diversificado (diario, 2019-2024) para TSMOM de cartera.
Estilo Moskowitz, Ooi & Pedersen (2012): FX + metales + indices + energia.
Todos tradeables en prop firms. Guarda parquet por instrumento en data\\basket\\.
"""
import os
import pandas as pd
import dukascopy_python
from datetime import datetime, timezone
from dukascopy_python.instruments import (
    INSTRUMENT_FX_MAJORS_EUR_USD, INSTRUMENT_FX_MAJORS_GBP_USD,
    INSTRUMENT_FX_MAJORS_USD_JPY, INSTRUMENT_FX_MAJORS_AUD_USD,
    INSTRUMENT_FX_MAJORS_USD_CAD, INSTRUMENT_FX_MAJORS_USD_CHF,
    INSTRUMENT_FX_MAJORS_NZD_USD,
    INSTRUMENT_FX_METALS_XAU_USD, INSTRUMENT_FX_METALS_XAG_USD,
    INSTRUMENT_IDX_AMERICA_E_SANDP_500, INSTRUMENT_IDX_AMERICA_E_NQ_100,
    INSTRUMENT_IDX_EUROPE_E_DAAX, INSTRUMENT_IDX_EUROPE_E_FUTSEE_100,
    INSTRUMENT_CMD_ENERGY_E_BRENT, INSTRUMENT_CMD_ENERGY_E_LIGHT,
)

OUT = r"D:\ATLAS\data\basket"
os.makedirs(OUT, exist_ok=True)
START = datetime(2019, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, tzinfo=timezone.utc)

BASKET = {
    "EURUSD": INSTRUMENT_FX_MAJORS_EUR_USD,
    "GBPUSD": INSTRUMENT_FX_MAJORS_GBP_USD,
    "USDJPY": INSTRUMENT_FX_MAJORS_USD_JPY,
    "AUDUSD": INSTRUMENT_FX_MAJORS_AUD_USD,
    "USDCAD": INSTRUMENT_FX_MAJORS_USD_CAD,
    "USDCHF": INSTRUMENT_FX_MAJORS_USD_CHF,
    "NZDUSD": INSTRUMENT_FX_MAJORS_NZD_USD,
    "XAUUSD": INSTRUMENT_FX_METALS_XAU_USD,
    "XAGUSD": INSTRUMENT_FX_METALS_XAG_USD,
    "SP500": INSTRUMENT_IDX_AMERICA_E_SANDP_500,
    "NAS100": INSTRUMENT_IDX_AMERICA_E_NQ_100,
    "DAX": INSTRUMENT_IDX_EUROPE_E_DAAX,
    "FTSE100": INSTRUMENT_IDX_EUROPE_E_FUTSEE_100,
    "BRENT": INSTRUMENT_CMD_ENERGY_E_BRENT,
    "WTI": INSTRUMENT_CMD_ENERGY_E_LIGHT,
}


def main():
    ok = 0
    for name, instr in BASKET.items():
        try:
            df = dukascopy_python.fetch(instr, dukascopy_python.INTERVAL_DAY_1,
                                        dukascopy_python.OFFER_SIDE_BID, START, END)
            if df is None or len(df) == 0:
                print(f"{name}: VACIO", flush=True)
                continue
            if "timestamp" in df.columns:
                df = df.set_index("timestamp")
            df.index = pd.to_datetime(df.index, utc=True)
            df.columns = [str(c).lower() for c in df.columns]
            df.to_parquet(os.path.join(OUT, f"{name}_D1.parquet"))
            print(f"{name}: {len(df)} dias  ({df.index.min().date()} -> {df.index.max().date()})", flush=True)
            ok += 1
        except Exception as e:
            print(f"{name}: ERROR {e}", flush=True)
    print(f"LISTO: {ok}/{len(BASKET)} instrumentos descargados", flush=True)


if __name__ == "__main__":
    main()
