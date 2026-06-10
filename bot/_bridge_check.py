"""Chequeo del puente Python->MT5 (SOLO LECTURA: nada de ordenes)."""
import MetaTrader5 as mt5

if not mt5.initialize():
    print("ERROR initialize:", mt5.last_error())
    raise SystemExit(1)

acc = mt5.account_info()
term = mt5.terminal_info()
print(f"CONECTADO: login={acc.login} server={acc.server}")
print(f"balance={acc.balance} {acc.currency} | leverage=1:{acc.leverage} | modo={'demo' if 'emo' in acc.server else '?'}")
print(f"terminal build={term.build} | trade_allowed={term.trade_allowed}")

# ¿Que simbolos del basket existen aqui? (nombres pueden variar por broker)
want = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
        "XAUUSD", "XAGUSD"]
print("\n-- FX/metales del basket --")
for s in want:
    info = mt5.symbol_info(s)
    print(f"  {s}: {'OK' if info else 'NO EXISTE'}")

print("\n-- Busqueda de indices/energia (nombres del broker) --")
allsyms = mt5.symbols_get()
keys = ["US500", "SPX", "NAS", "USTEC", "GER", "DE40", "UK100", "FTSE", "BRENT", "UKOIL", "WTI", "USOIL", "XTI", "XBR"]
hits = sorted({s.name for s in allsyms if any(k.lower() in s.name.lower() for k in keys)})
print(" ", hits[:40] if hits else "nada encontrado")
print(f"\ntotal simbolos del broker: {len(allsyms)}")
mt5.shutdown()
