import os
import time
import pandas as pd
from datetime import datetime, timezone
from tqdm import tqdm

import dukascopy_python
from dukascopy_python.instruments import INSTRUMENT_FX_MAJORS_EUR_USD

RAW_DIR = r"D:\ATLAS\data\raw"
PROCESSED_DIR = r"D:\ATLAS\data\processed"

SYMBOL = "EURUSD"
START_YEAR = 2019
END_YEAR = 2024

def fetch_data_with_retry(symbol, year, retries=3):
    """
    Descarga de datos a nivel M1 por año, con manejo de excepciones y reintentos.
    """
    for attempt in range(retries):
        try:
            start_date = datetime(year, 1, 1, tzinfo=timezone.utc)
            end_date = datetime(year + 1, 1, 1, tzinfo=timezone.utc)

            # Descarga real desde Dukascopy (M1, lado BID). fetch() pagina internamente.
            df = dukascopy_python.fetch(
                INSTRUMENT_FX_MAJORS_EUR_USD,
                dukascopy_python.INTERVAL_MIN_1,
                dukascopy_python.OFFER_SIDE_BID,
                start_date,
                end_date,
            )

            if df is None or len(df) == 0:
                raise ValueError(f"Dukascopy devolvio 0 filas para {year}")

            # Normalizar: timestamp como indice UTC y columnas en minuscula
            if 'timestamp' in df.columns:
                df = df.set_index('timestamp')
            df.index = pd.to_datetime(df.index, utc=True)
            df.columns = [str(c).lower() for c in df.columns]

            return df
            
        except Exception as e:
            if attempt < retries - 1:
                print(f"\n[!] Error descargando {year} (Intento {attempt + 1}/{retries}): {e}. Reintentando en 5s...")
                time.sleep(5)
            else:
                raise ConnectionError(f"Fallo definitivo al descargar {year} luego de {retries} intentos: {e}")

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    rows_per_year = {}
    all_data = []
    
    years = range(START_YEAR, END_YEAR + 1)
    
    print(f"Iniciando descarga M1 de {SYMBOL} ({START_YEAR}-{END_YEAR})...\n")
    
    # Descarga e iteración con barra de progreso tqdm
    for year in tqdm(years, desc="Descargando por año", unit="año"):
        df_year = fetch_data_with_retry(SYMBOL, year)
        
        # Validar y asentar zona horaria UTC
        if not 'UTC' in str(df_year.index.tz):
            df_year.index = pd.to_datetime(df_year.index, utc=True)
            
        # Limpiar columnas asegundando OHLCV
        cols = ['open', 'high', 'low', 'close', 'volume']
        df_year = df_year[cols]
        df_year.index.name = 'timestamp'
        
        # Guardar en crudo particionado por año usando parquet
        raw_filepath = os.path.join(RAW_DIR, f"{SYMBOL}_M1_{year}.parquet")
        df_year.to_parquet(raw_filepath, engine='pyarrow')
        
        # Monitorear total de filas para el reporte final
        rows_per_year[year] = len(df_year)
        all_data.append(df_year)
        
    # Fase 2: Consolidar y resamplear
    if all_data:
        print("\n\nConsolidando los datos y generando timeframes M5 y H1...")
        df_full = pd.concat(all_data)
        
        # Resampleo a M5
        df_m5 = df_full.resample('5min').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        m5_filepath = os.path.join(PROCESSED_DIR, f"{SYMBOL}_M5_{START_YEAR}_{END_YEAR}.parquet")
        df_m5.to_parquet(m5_filepath, engine='pyarrow')
        
        # Resampleo a H1
        df_h1 = df_full.resample('1h').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()
        
        h1_filepath = os.path.join(PROCESSED_DIR, f"{SYMBOL}_H1_{START_YEAR}_{END_YEAR}.parquet")
        df_h1.to_parquet(h1_filepath, engine='pyarrow')
    
    # Imprimir sumario final
    print("\n" + "=" * 50)
    print("REPORTE FINAL DE EXTRACCIÓN".center(50))
    print("=" * 50)
    total_rows = 0
    for y, count in rows_per_year.items():
        print(f"Año {y}: {count:,} filas M1 guardadas.")
        total_rows += count
    print("-" * 50)
    print(f"TOTAL: {total_rows:,} filas M1 en total.")
    print("=" * 50)

if __name__ == "__main__":
    main()
