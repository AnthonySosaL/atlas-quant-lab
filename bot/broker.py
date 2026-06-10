"""Interfaz de broker para ATLAS.
- PaperBroker: para forward-test / backtest (lo usa run_paper.py).
- MT5Broker: STUB a implementar cuando conectemos el terminal MetaTrader 5
  (el paquete `MetaTrader5` ya esta instalado en el entorno).
"""
from abc import ABC, abstractmethod


class Broker(ABC):
    @abstractmethod
    def history(self):
        """Panel de precios disponible hasta ahora (DataFrame dias x instrumentos)."""

    @abstractmethod
    def rebalance(self, weights, leverage):
        """Ajusta las posiciones al objetivo (weights * leverage)."""

    @abstractmethod
    def equity(self):
        """Equity actual de la cuenta."""


class MT5Broker(Broker):
    """STUB — pasos para activarlo:
      1) Instalar el terminal MetaTrader 5: https://www.metatrader5.com/en/download
      2) Abrir cuenta demo y hacer login en el terminal.
      3) Implementar con el paquete MetaTrader5:
         - history()  -> mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_D1, 0, N)
         - rebalance() -> mt5.order_send(...) para cada simbolo segun weights*leverage
         - equity()   -> mt5.account_info().equity
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "MT5Broker pendiente: instala el terminal MT5 + cuenta demo y conectamos el puente.")

    def history(self):
        raise NotImplementedError

    def rebalance(self, weights, leverage):
        raise NotImplementedError

    def equity(self):
        raise NotImplementedError
