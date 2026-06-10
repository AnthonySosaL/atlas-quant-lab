"""
Descarga historia LARGA del basket (2006-2024) para estresar el EV en mercados feos
(crisis 2008, bear 2022). Algunos indices/CFD no tienen historia tan vieja -> se usa
lo disponible por instrumento. Guarda en data\\basket_long\\.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\src")
import os
import pandas as pd
import dukascopy_python
from datetime import datetime, timezone
from download_basket import BASKET

OUT = r"D:\ATLAS\data\basket_long"
os.makedirs(OUT, exist_ok=True)
START = datetime(2006, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, tzinfo=timezone.utc)


def main():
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
            print(f"{name}: {len(df)} dias ({df.index.min().date()} -> {df.index.max().date()})", flush=True)
        except Exception as e:
            print(f"{name}: ERROR {e}", flush=True)
    print("LISTO", flush=True)


if __name__ == "__main__":
    main()
