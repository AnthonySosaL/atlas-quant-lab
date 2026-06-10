"""Runner del FORWARD TEST en la demo MT5 (Pepperstone).
Una corrida = un dia: lee historia del broker, baja macro fresco (VIX/credito),
decide regimen + pesos risk-parity, y rebalancea. dry_run=True por defecto
(imprime el plan, NO manda ordenes). Log diario en D:\\ATLAS\\experiments\\forward_log.csv.
Uso:  python run_live.py            (dry run)
      python run_live.py --live     (manda ordenes; requiere Algo Trading ON en MT5)
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
import datetime
import os
import pandas as pd
import yfinance as yf

import config
import strategy
from mt5_broker import MT5Broker

LOG = r"D:\ATLAS\experiments\forward_log.csv"
LEVERAGE = 2.0  # ajustado tras #27-#40: x4 era insostenible en version ejecutable (lag-1);
                # x2 es la unica config que sobrevive crashes. El demo ahora es instrumento
                # de MEDICION (phi real, slippage, swaps), no candidato a challenge.


def fresh_risk_off():
    """Regimen macro con datos FRESCOS de Yahoo (mismas reglas que bot/regime.py)."""
    d = yf.download(["^VIX", "HYG", "LQD"], period="1y", progress=False, auto_adjust=True)["Close"]
    vix, credit = d["^VIX"].dropna(), (d["HYG"] / d["LQD"]).dropna()
    cond = (vix.iloc[-1] > 28.0) or \
           (vix.pct_change(5).iloc[-1] > 0.50) or \
           (credit.iloc[-1] < credit.rolling(60).mean().iloc[-1])
    return bool(cond), float(vix.iloc[-1])


def main():
    dry = "--live" not in sys.argv
    print(f"=== ATLAS forward test | {datetime.datetime.now():%Y-%m-%d %H:%M} | "
          f"{'DRY-RUN' if dry else 'LIVE (demo)'} ===", flush=True)

    risk_off, vix = fresh_risk_off()
    br = MT5Broker(dry_run=dry)
    eq = br.equity()
    print(f"equity=${eq:,.2f} | VIX={vix:.1f} | regimen={'RISK-OFF (flat)' if risk_off else 'RISK-ON'}", flush=True)

    if risk_off:
        weights = {k: 0.0 for k in br.symbols}
        print("risk-off: objetivo = FLAT (cerrar/no abrir posiciones)", flush=True)
    else:
        panel = br.history(days=400)
        w = strategy.target_weights(panel)
        weights = {k: float(w.get(k, 0.0)) for k in br.symbols}
        print(f"pesos risk-parity sobre {len(panel.columns)} instrumentos "
              f"({panel.index.max().date()})", flush=True)

    plan = br.rebalance(weights, LEVERAGE)
    if not plan:
        print("  (sin ajustes necesarios)", flush=True)

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    row = pd.DataFrame([{"ts": datetime.datetime.now().isoformat(timespec='seconds'),
                         "equity": eq, "vix": vix, "risk_off": risk_off,
                         "dry_run": dry, "n_orders": len(plan)}])
    row.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)
    print(f"log -> {LOG}", flush=True)
    br.close()


if __name__ == "__main__":
    main()
