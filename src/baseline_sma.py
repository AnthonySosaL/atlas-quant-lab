import os
import pandas as pd
import vectorbt as vbt
from experiment_logger import log_experiment

# Directorios y rutas de archivos
DATA_PATH = r"D:\ATLAS\data\processed\EURUSD_H1_2019_2024.parquet"
EXPERIMENTS_DIR = r"D:\ATLAS\experiments"

def main():
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    
    print(f"Iniciando evaluación del Baseline. \nCargando datos: {DATA_PATH}")
    if not os.path.exists(DATA_PATH):
        print("\n[!] ADVERTENCIA: No se encontró el dataset procesado.")
        print("Por favor, asegúrate de correr primero el script de descarga.")
        return

    # Cargar los datos y extraer la serie 'close'
    df = pd.read_parquet(DATA_PATH)
    close = df['close']
    
    # --- ESTRATEGIA (Cruce de Medias, parámetros fijos) ---
    print("\nCalculando indicadores y señales...")
    fast = vbt.MA.run(close, 20).ma
    slow = vbt.MA.run(close, 50).ma
    
    # always in the market rules
    long_entries  = fast.vbt.crossed_above(slow)
    long_exits    = fast.vbt.crossed_below(slow)
    short_entries = fast.vbt.crossed_below(slow)
    short_exits   = fast.vbt.crossed_above(slow)
    
    # --- BACKTEST ---
    print("\nEjecutando backtest de la estrategia Baseline (SMA 20/50)...")
    pf = vbt.Portfolio.from_signals(
        close=close, 
        entries=long_entries, 
        exits=long_exits,
        short_entries=short_entries, 
        short_exits=short_exits,
        fees=0.00007,        # ~0.7 pip: modela spread + comisión
        slippage=0.00002,
        init_cash=10000, 
        freq='1h'
    )
    
    # --- BENCHMARK ---
    print("Ejecutando backtest del Benchmark (Buy & Hold)...")
    pf_benchmark = vbt.Portfolio.from_holding(
        close, 
        init_cash=10000, 
        freq='1h'
    )
    
    # Extracción de estadísticas
    stats_strat = pf.stats()
    stats_bench = pf_benchmark.stats()
    
    print("\n" + "="*40)
    print(" ESTADÍSTICAS: BASELINE (SMA) ".center(40, "="))
    print(stats_strat)
    
    print("\n" + "="*40)
    print(" ESTADÍSTICAS: BENCHMARK (B&H) ".center(40, "="))
    print(stats_bench)
    
    # --- TABLA COMPARATIVA ---
    metrics = [
        'Total Return [%]', 'Sharpe Ratio', 'Sortino Ratio', 
        'Calmar Ratio', 'Max Drawdown [%]', 'Win Rate [%]', 'Profit Factor'
    ]
    
    comp_data = []
    for m in metrics:
        # Usamos .get() o fallback a null/None debido a posibles diferencias de salida en pf.stats()
        val_strat = stats_strat.get(m) if m in stats_strat else None
        val_bench = stats_bench.get(m) if m in stats_bench else None
        comp_data.append({
            'Metric': m,
            'Baseline SMA': val_strat,
            'Buy & Hold': val_bench
        })
        
    comp_df = pd.DataFrame(comp_data).set_index('Metric')
    print("\n" + "="*40)
    print(" TABLA COMPARATIVA ".center(40, "="))
    print("="*40)
    print(comp_df.to_string())
    
    # --- REGISTRAR EXPERIMENTO (alimenta el dashboard ATLAS Lab) ---
    run_id = log_experiment(
        name="Baseline SMA 20/50",
        family="baseline",
        description=("Cruce de medias SMA 20/50 long/short sobre EUR/USD H1 (2019-2024), "
                     "parametros fijos, con costes (0.7 pip fees + slippage)."),
        params={"timeframe": "H1", "fast": 20, "slow": 50,
                "fees": 0.00007, "slippage": 0.00002, "init_cash": 10000,
                "symbol": "EURUSD", "period": "2019-2024"},
        pf=pf,
        benchmark_pf=pf_benchmark,
        verdict="parcial",
        notes=("Le gana al Buy&Hold pero Sharpe 0.245 (flojo) y los costes se comen casi "
               "todo el edge (~$1273 en 822 trades). Sirve como vara minima para el ML."),
    )
    print(f"\n[OK] Experimento registrado con id: {run_id}", flush=True)

if __name__ == '__main__':
    main()
