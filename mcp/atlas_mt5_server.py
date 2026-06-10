"""
ATLAS MT5 — servidor MCP para que Claude opere el bot directamente.
Herramientas sobre la demo Pepperstone via el paquete MetaTrader5.
Seguridad: guard demo-only (heredado de mt5_broker); las acciones que envian
ordenes requieren live=True explicito Y el boton Algo Trading activo en MT5.
Requiere: terminal MT5 abierto y logueado en la demo.
"""
import sys
sys.path.insert(0, r"D:\ATLAS\bot")
sys.path.insert(0, r"D:\ATLAS\src")

import MetaTrader5 as mt5
from mcp.server.fastmcp import FastMCP

mcp_server = FastMCP("atlas-mt5")


def _connect():
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize fallo: {mt5.last_error()} (¿terminal abierto y logueado?)")
    acc = mt5.account_info()
    if acc is None or "Demo" not in acc.server:
        mt5.shutdown()
        raise RuntimeError("Cuenta no-demo detectada; por seguridad solo se opera demo.")
    return acc


@mcp_server.tool()
def mt5_status() -> str:
    """Estado de la cuenta MT5: login, servidor, balance, equity, margen y si Algo Trading esta activo."""
    acc = _connect()
    term = mt5.terminal_info()
    n_pos = len(mt5.positions_get() or [])
    out = (f"login={acc.login} server={acc.server}\n"
           f"balance=${acc.balance:,.2f} equity=${acc.equity:,.2f} "
           f"margen_libre=${acc.margin_free:,.2f} {acc.currency}\n"
           f"posiciones_abiertas={n_pos} | AlgoTrading={'ON' if term.trade_allowed else 'OFF'}")
    mt5.shutdown()
    return out


@mcp_server.tool()
def mt5_positions() -> str:
    """Lista las posiciones abiertas con su P&L flotante."""
    _connect()
    pos = mt5.positions_get() or []
    if not pos:
        mt5.shutdown()
        return "Sin posiciones abiertas."
    lines = []
    total = 0.0
    for p in pos:
        side = "LONG" if p.type == mt5.POSITION_TYPE_BUY else "SHORT"
        lines.append(f"{p.symbol:10s} {side:5s} {p.volume:.2f} lotes @ {p.price_open} "
                     f"-> P&L ${p.profit:+,.2f}")
        total += p.profit
    lines.append(f"{'TOTAL':10s} P&L flotante: ${total:+,.2f}")
    mt5.shutdown()
    return "\n".join(lines)


@mcp_server.tool()
def atlas_regime() -> str:
    """Regimen macro AHORA (VIX + credito HYG/LQD frescos de Yahoo): RISK-ON u OFF."""
    from run_live import fresh_risk_off
    risk_off, vix = fresh_risk_off()
    return f"VIX={vix:.1f} -> {'RISK-OFF (bot debe estar FLAT)' if risk_off else 'RISK-ON (bot puede operar)'}"


@mcp_server.tool()
def atlas_rebalance(live: bool = False) -> str:
    """Corre la logica diaria del bot (regimen macro + pesos risk-parity + plan de lotes).
    live=False: dry-run, solo muestra el plan. live=True: ENVIA ordenes a la demo
    (requiere Algo Trading ON en el terminal)."""
    import io
    import contextlib
    import run_live
    argv_bak = sys.argv
    sys.argv = ["run_live.py"] + ([] if not live else ["--live"])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            run_live.main()
    finally:
        sys.argv = argv_bak
    return buf.getvalue() or "(sin salida)"


@mcp_server.tool()
def atlas_flatten(live: bool = False) -> str:
    """Cierra TODAS las posiciones abiertas (boton de emergencia / risk-off manual).
    live=False solo muestra que cerraria; live=True las cierra de verdad."""
    _connect()
    pos = mt5.positions_get() or []
    if not pos:
        mt5.shutdown()
        return "Nada que cerrar."
    lines = []
    for p in pos:
        if not live:
            lines.append(f"[dry-run] cerraria {p.symbol} {p.volume:.2f} lotes")
            continue
        tick = mt5.symbol_info_tick(p.symbol)
        is_long = p.type == mt5.POSITION_TYPE_BUY
        req = {"action": mt5.TRADE_ACTION_DEAL, "position": p.ticket, "symbol": p.symbol,
               "volume": p.volume,
               "type": mt5.ORDER_TYPE_SELL if is_long else mt5.ORDER_TYPE_BUY,
               "price": tick.bid if is_long else tick.ask, "deviation": 20,
               "magic": 20260609, "comment": "ATLAS flatten",
               "type_filling": mt5.ORDER_FILLING_IOC}
        res = mt5.order_send(req)
        lines.append(f"cerrado {p.symbol} {p.volume:.2f} -> retcode={res.retcode}")
    mt5.shutdown()
    return "\n".join(lines)


@mcp_server.tool()
def forward_log(last_n: int = 10) -> str:
    """Ultimas filas del log del forward test (equity, regimen, ordenes por dia)."""
    import pandas as pd
    import os
    log = r"D:\ATLAS\experiments\forward_log.csv"
    if not os.path.exists(log):
        return "Aun no hay log (no se ha corrido run_live)."
    return pd.read_csv(log).tail(last_n).to_string(index=False)


if __name__ == "__main__":
    mcp_server.run()
