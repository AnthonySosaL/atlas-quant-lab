import MetaTrader5 as mt5

mt5.initialize()
pos = mt5.positions_get() or []
a = mt5.account_info()
print(f"posiciones abiertas: {len(pos)}")
total = 0.0
for p in pos:
    side = "LONG" if p.type == mt5.POSITION_TYPE_BUY else "SHORT"
    print(f"  {p.symbol:10s} {side} {p.volume:.2f} lotes @ {p.price_open} | P&L ${p.profit:+.2f}")
    total += p.profit
print(f"P&L flotante total: ${total:+.2f}")
print(f"equity: ${a.equity:,.2f} | margen usado: ${a.margin:,.2f} | margen libre: ${a.margin_free:,.2f}")
mt5.shutdown()
