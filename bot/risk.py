"""Gestion de riesgo del bot ATLAS — el verdadero 'edge' del negocio de fondeos.
Vigila el limite de perdida diaria y el drawdown maximo (reglas tipo FTMO) y APAGA el bot
si se violan. Es lo que separa al ~40% que pasa del ~7% que revienta por indisciplina.
"""
import config


class RiskManager:
    def __init__(self, initial=config.INITIAL_BALANCE,
                 daily=config.DAILY_LOSS_LIMIT, max_dd=config.MAX_DRAWDOWN):
        self.initial = initial
        self.daily = daily
        self.max_dd = max_dd
        self.floor = initial * (1 - max_dd)   # FTMO: perdida maxima vs balance inicial
        self.equity = initial
        self.peak = initial
        self.day_start = initial
        self.alive = True
        self.reason = "ok"

    def start_day(self):
        self.day_start = self.equity

    def update(self, day_return):
        """Aplica el retorno del dia y verifica las reglas. Si se viola, alive=False."""
        if not self.alive:
            return
        self.equity *= (1 + day_return)
        self.peak = max(self.peak, self.equity)
        if self.equity / self.day_start - 1 <= -self.daily:
            self.alive = False
            self.reason = "daily_loss"
        elif self.equity <= self.floor:
            self.alive = False
            self.reason = "max_drawdown"

    def hit_target(self, target=config.PROFIT_TARGET):
        return self.equity / self.initial - 1 >= target
