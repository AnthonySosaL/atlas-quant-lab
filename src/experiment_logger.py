"""
experiment_logger.py — registra cada corrida (experimento) de forma uniforme
para que el dashboard ATLAS Lab las muestre.

Cada experimento crea D:\\ATLAS\\experiments\\<id>\\ con:
  meta.json        -> nombre, familia, fecha, descripcion, params, veredicto, notas
  metrics.json     -> todas las metricas de pf.stats()
  equity.html      -> curva de equity (tema oscuro)
  trades_chart.html-> precio con marcadores de donde se hicieron las operaciones
  trades.csv       -> lista de trades descargable
"""
import os
import re
import json
import datetime
import pandas as pd
import plotly.graph_objects as go

EXPERIMENTS_DIR = r"D:\ATLAS\experiments"
DARK = "plotly_dark"


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def _jsonable(v):
    """Convierte valores de pandas a algo serializable en JSON."""
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, str)) or v is None:
        return v
    return str(v)


def _orders_markers_fig(close, pf, title):
    """Grafica el precio con marcadores de compra/venta (donde hizo las operaciones)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=close.index, y=close.values, name="EUR/USD close",
        line=dict(color="#9aa4b2", width=1),
    ))
    try:
        od = pf.orders.records_readable
        # Detectar columnas de forma robusta (los nombres varian por version)
        col_ts = next((c for c in od.columns if "Timestamp" in c or "Index" in c), None)
        col_px = next((c for c in od.columns if "Price" in c), None)
        col_side = next((c for c in od.columns if "Side" in c), None)
        if col_ts and col_px and col_side:
            buys = od[od[col_side].astype(str).str.lower().str.contains("buy")]
            sells = od[od[col_side].astype(str).str.lower().str.contains("sell")]
            fig.add_trace(go.Scatter(
                x=buys[col_ts], y=buys[col_px], mode="markers", name="Compra",
                marker=dict(symbol="triangle-up", color="#2ecc71", size=9,
                            line=dict(color="#0b3d1f", width=1)),
            ))
            fig.add_trace(go.Scatter(
                x=sells[col_ts], y=sells[col_px], mode="markers", name="Venta",
                marker=dict(symbol="triangle-down", color="#e74c3c", size=9,
                            line=dict(color="#4d130d", width=1)),
            ))
    except Exception as e:
        print(f"[logger] aviso: no se pudieron dibujar marcadores de ordenes: {e}", flush=True)
    fig.update_layout(template=DARK, title=title, xaxis_title="Fecha",
                      yaxis_title="Precio", margin=dict(l=40, r=20, t=45, b=40))
    return fig


def log_experiment(name, family, description, params, pf,
                   benchmark_pf=None, verdict="", notes=""):
    ts = datetime.datetime.now()
    run_id = ts.strftime("%Y%m%d_%H%M%S") + "_" + _slug(name)
    folder = os.path.join(EXPERIMENTS_DIR, run_id)
    os.makedirs(folder, exist_ok=True)

    # --- metricas ---
    stats = pf.stats()
    metrics = {str(k): _jsonable(v) for k, v in stats.items()}
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # --- meta ---
    meta = {
        "id": run_id, "name": name, "family": family,
        "date": ts.isoformat(timespec="seconds"),
        "description": description, "params": params,
        "verdict": verdict, "notes": notes,
    }
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # --- curva de equity (oscuro) ---
    eq = pf.value()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=name,
                             line=dict(color="#4da3ff", width=2)))
    if benchmark_pf is not None:
        b = benchmark_pf.value()
        fig.add_trace(go.Scatter(x=b.index, y=b.values, name="Buy & Hold",
                                 line=dict(color="#888", width=1)))
    fig.update_layout(template=DARK, title="Curva de Equity",
                      xaxis_title="Fecha", yaxis_title="Valor del portfolio ($)",
                      margin=dict(l=40, r=20, t=45, b=40))
    fig.write_html(os.path.join(folder, "equity.html"), include_plotlyjs="cdn")

    # --- trades.csv (descargable) ---
    try:
        pf.trades.records_readable.to_csv(os.path.join(folder, "trades.csv"), index=False)
    except Exception as e:
        print(f"[logger] aviso: no se pudo exportar trades.csv: {e}", flush=True)
        pd.DataFrame().to_csv(os.path.join(folder, "trades.csv"), index=False)

    # --- grafico de donde hizo las operaciones ---
    close = pf.close if hasattr(pf, "close") else eq
    tfig = _orders_markers_fig(close, pf, "Operaciones sobre el precio")
    tfig.write_html(os.path.join(folder, "trades_chart.html"), include_plotlyjs="cdn")

    print(f"[logger] experimento guardado: {folder}", flush=True)
    return run_id


def log_experiment_equity(name, family, description, params, equity, metrics,
                          extra_fig=None, table_df=None, benchmark=None,
                          verdict="", notes=""):
    """Para estrategias custom / multi-activo: registras una curva de equity ya calculada
    + un dict de metricas. extra_fig = figura plotly opcional ('que hizo'),
    table_df = lo que va a trades.csv (descargable)."""
    import datetime as _dt
    ts = _dt.datetime.now()
    run_id = ts.strftime("%Y%m%d_%H%M%S") + "_" + _slug(name)
    folder = os.path.join(EXPERIMENTS_DIR, run_id)
    os.makedirs(folder, exist_ok=True)

    meta = {"id": run_id, "name": name, "family": family,
            "date": ts.isoformat(timespec="seconds"), "description": description,
            "params": params, "verdict": verdict, "notes": notes}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): _jsonable(v) for k, v in metrics.items()}, f,
                  ensure_ascii=False, indent=2)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity.values, name=name,
                             line=dict(color="#4da3ff", width=2)))
    if benchmark is not None:
        fig.add_trace(go.Scatter(x=benchmark.index, y=benchmark.values, name="Benchmark",
                                 line=dict(color="#888", width=1)))
    fig.update_layout(template=DARK, title="Curva de Equity", xaxis_title="Fecha",
                      yaxis_title="Valor del portfolio ($)", margin=dict(l=40, r=20, t=45, b=40))
    fig.write_html(os.path.join(folder, "equity.html"), include_plotlyjs="cdn")

    if extra_fig is not None:
        extra_fig.update_layout(template=DARK)
        extra_fig.write_html(os.path.join(folder, "trades_chart.html"), include_plotlyjs="cdn")
    else:
        fig.write_html(os.path.join(folder, "trades_chart.html"), include_plotlyjs="cdn")

    (table_df if table_df is not None else pd.DataFrame()).to_csv(
        os.path.join(folder, "trades.csv"))

    print(f"[logger] experimento (equity) guardado: {folder}", flush=True)
    return run_id
