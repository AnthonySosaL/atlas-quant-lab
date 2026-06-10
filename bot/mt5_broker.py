"""Adaptador MetaTrader 5 real para el bot ATLAS (Pepperstone demo).
Solo se envian ordenes si dry_run=False Y el boton Algo Trading del terminal esta activo.
"""
import MetaTrader5 as mt5
import pandas as pd

# nombres del basket (config.INSTRUMENTS) -> simbolos de Pepperstone
SYMBOL_MAP = {
    "EURUSD": "EURUSD", "GBPUSD": "GBPUSD", "USDJPY": "USDJPY", "AUDUSD": "AUDUSD",
    "USDCAD": "USDCAD", "USDCHF": "USDCHF", "NZDUSD": "NZDUSD",
    "XAUUSD": "XAUUSD", "XAGUSD": "XAGUSD",
    "SP500": "US500", "NAS100": "NAS100", "DAX": "GER40", "FTSE100": "UK100",
    "BRENT": "SpotBrent", "WTI": "SpotCrude",
}


class MT5Broker:
    def __init__(self, dry_run=True):
        self.dry_run = dry_run
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize fallo: {mt5.last_error()}")
        acc = mt5.account_info()
        if acc is None or "Demo" not in acc.server:
            mt5.shutdown()
            raise RuntimeError("Cuenta no-demo detectada. Por seguridad solo operamos demo.")
        self.account = acc
        self.symbols = {}
        for ours, broker in SYMBOL_MAP.items():
            if mt5.symbol_info(broker) is not None:
                mt5.symbol_select(broker, True)
                self.symbols[ours] = broker

    def equity(self):
        return float(mt5.account_info().equity)

    def history(self, days=400):
        closes = {}
        for ours, broker in self.symbols.items():
            rates = mt5.copy_rates_from_pos(broker, mt5.TIMEFRAME_D1, 0, days)
            if rates is None or len(rates) == 0:
                continue
            df = pd.DataFrame(rates)
            idx = pd.to_datetime(df["time"], unit="s", utc=True).dt.normalize()
            closes[ours] = pd.Series(df["close"].values, index=idx)
        panel = pd.DataFrame(closes)
        return panel[~panel.index.duplicated()].ffill().dropna()

    def _notional_per_lot(self, broker_sym):
        """Valor (en USD de la cuenta) de 1 lote: precio * tick_value/tick_size."""
        si = mt5.symbol_info(broker_sym)
        tick = mt5.symbol_info_tick(broker_sym)
        if si is None or tick is None or si.trade_tick_size == 0:
            return None
        price = (tick.bid + tick.ask) / 2
        return price * si.trade_tick_value / si.trade_tick_size

    def current_lots(self):
        out = {b: 0.0 for b in self.symbols.values()}
        for p in (mt5.positions_get() or []):
            if p.symbol in out:
                out[p.symbol] += p.volume if p.type == mt5.POSITION_TYPE_BUY else -p.volume
        return out

    def rebalance(self, weights, leverage):
        """weights: dict nuestro_nombre->peso (suma 1). Posicion objetivo = equity*peso*leverage."""
        eq = self.equity()
        held = self.current_lots()
        plan = []
        for ours, w in weights.items():
            broker = self.symbols.get(ours)
            if broker is None or w == 0:
                continue
            npl = self._notional_per_lot(broker)
            si = mt5.symbol_info(broker)
            if not npl or si is None:
                continue
            target_lots = (eq * w * leverage) / npl
            step = si.volume_step or 0.01
            target_lots = max(0.0, round(target_lots / step) * step)
            diff = round(target_lots - held.get(broker, 0.0), 4)
            if abs(diff) >= (si.volume_min or 0.01):
                plan.append((broker, diff, target_lots))
        for broker, diff, target in plan:
            if self.dry_run:
                print(f"  [dry-run] {broker}: ajustar {diff:+.2f} lotes (objetivo {target:.2f})", flush=True)
                continue
            tick = mt5.symbol_info_tick(broker)
            req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": broker, "volume": abs(diff),
                   "type": mt5.ORDER_TYPE_BUY if diff > 0 else mt5.ORDER_TYPE_SELL,
                   "price": tick.ask if diff > 0 else tick.bid, "deviation": 20,
                   "magic": 20260609, "comment": "ATLAS",
                   "type_filling": mt5.ORDER_FILLING_IOC}
            res = mt5.order_send(req)
            print(f"  [LIVE] {broker} {diff:+.2f} lotes -> retcode={res.retcode}", flush=True)
        return plan

    def close(self):
        mt5.shutdown()
