"""
#41 — Datos de TASAS de interes (FRED, gratis sin key) para el factor CARRY.
Tasas interbancarias 3m (OECD) por moneda + T-bill US como respaldo.
"""
import io
import requests
import pandas as pd

OUT = r"D:\ATLAS\data\macro\rates.parquet"
SERIES = {
    "USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "GBP": "IR3TIB01GBM156N",
    "JPY": "IR3TIB01JPM156N", "AUD": "IR3TIB01AUM156N", "CAD": "IR3TIB01CAM156N",
    "CHF": "IR3TIB01CHM156N", "NZD": "IR3TIB01NZM156N", "USD_TB3": "TB3MS",
}


def fetch(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("date")["value"]


def main():
    out = {}
    for cc, sid in SERIES.items():
        try:
            s = fetch(sid).dropna()
            out[cc] = s
            print(f"{cc} ({sid}): {len(s)} obs, {s.index.min().date()} -> {s.index.max().date()}", flush=True)
        except Exception as e:
            print(f"{cc} ({sid}): ERROR {e}", flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(OUT)
    print(f"guardado {OUT} {df.shape}", flush=True)


if __name__ == "__main__":
    main()
