"""
ATLAS Lab — dashboard de experimentos de trading (Flask, tema oscuro).
Lee D:\\ATLAS\\experiments\\<id>\\ (meta.json + metrics.json + charts + trades.csv).

Correr:  D:\\ATLAS\\envs\\atlas\\python.exe D:\\ATLAS\\dashboard\\app.py
Abrir :  http://127.0.0.1:5000
"""
import os
import json
import time
import threading
from flask import Flask, render_template_string, send_from_directory, request, redirect, url_for, abort

EXPERIMENTS_DIR = r"D:\ATLAS\experiments"
ROADMAP_PATH = r"D:\ATLAS\ROADMAP.md"

app = Flask(__name__)

# ------------------------------------------------------------------ helpers
def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt(metrics, key, nd=3):
    v = _num(metrics.get(key))
    if v is None:
        return "—"
    return f"{v:,.{nd}f}"


def _verdict_class(v):
    v = (v or "").lower()
    if "no" in v:
        return "bad"
    if "parc" in v:
        return "warn"
    if v.strip():
        return "good"
    return "muted"


def load_experiments():
    rows = []
    if not os.path.isdir(EXPERIMENTS_DIR):
        return rows
    for name in os.listdir(EXPERIMENTS_DIR):
        folder = os.path.join(EXPERIMENTS_DIR, name)
        meta_p = os.path.join(folder, "meta.json")
        if not os.path.isfile(meta_p):
            continue
        meta = _load_json(meta_p)
        metrics = _load_json(os.path.join(folder, "metrics.json"))
        rows.append({
            "id": meta.get("id", name),
            "name": meta.get("name", name),
            "family": meta.get("family", "—"),
            "date": (meta.get("date", "") or "")[:16].replace("T", " "),
            "verdict": meta.get("verdict", "") or "",
            "verdict_class": _verdict_class(meta.get("verdict", "")),
            "sharpe": _fmt(metrics, "Sharpe Ratio", 3),
            "ret": _fmt(metrics, "Total Return [%]", 2),
            "maxdd": _fmt(metrics, "Max Drawdown [%]", 2),
            "pf": _fmt(metrics, "Profit Factor", 3),
            "trades": _fmt(metrics, "Total Trades", 0),
        })
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows


# ------------------------------------------------------------------ styles
CSS = """
:root{--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#c9d1d9;--mut:#8b949e;
--accent:#4da3ff;--good:#2ecc71;--bad:#e74c3c;--warn:#e3b341;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;font-size:15px}
a{color:var(--accent);text-decoration:none}
.nav{background:#010409;border-bottom:1px solid var(--bd);padding:12px 24px;
display:flex;gap:22px;align-items:center}
.nav .brand{font-weight:700;color:#fff;font-size:18px;letter-spacing:.5px}
.nav a{color:var(--mut)} .nav a:hover{color:#fff}
.wrap{max-width:1180px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 6px} h2{font-size:17px;color:#fff;margin:24px 0 10px}
.sub{color:var(--mut);margin:0 0 18px}
table{width:100%;border-collapse:collapse;background:var(--card);
border:1px solid var(--bd);border-radius:10px;overflow:hidden}
th,td{padding:11px 14px;text-align:left;border-bottom:1px solid var(--bd)}
th{color:var(--mut);font-weight:600;font-size:13px;text-transform:uppercase;letter-spacing:.4px}
tbody tr{cursor:pointer} tbody tr:hover{background:#1c2333}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.badge{padding:3px 10px;border-radius:20px;font-size:12px;font-weight:600}
.badge.good{background:rgba(46,204,113,.15);color:var(--good)}
.badge.bad{background:rgba(231,76,60,.15);color:var(--bad)}
.badge.warn{background:rgba(227,179,65,.15);color:var(--warn)}
.badge.muted{background:#21262d;color:var(--mut)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}
.metric{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px}
.metric .k{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.4px}
.metric .v{font-size:22px;font-weight:700;color:#fff;margin-top:4px;font-variant-numeric:tabular-nums}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:18px;margin:16px 0}
iframe{width:100%;height:520px;border:1px solid var(--bd);border-radius:10px;background:#111}
textarea,select{width:100%;background:#0d1117;color:var(--tx);border:1px solid var(--bd);
border-radius:8px;padding:10px;font-family:inherit;font-size:14px}
.btn{display:inline-block;background:var(--accent);color:#06203f;font-weight:700;
padding:9px 18px;border:0;border-radius:8px;cursor:pointer;margin-top:10px}
.btn.alt{background:#21262d;color:var(--tx);border:1px solid var(--bd)}
.row{display:flex;gap:16px;flex-wrap:wrap} .row>*{flex:1;min-width:280px}
pre.desc{white-space:pre-wrap;color:var(--mut);background:#0d1117;border:1px solid var(--bd);
border-radius:8px;padding:12px}
.md h1,.md h2,.md h3{color:#fff} .md code{background:#0d1117;padding:2px 6px;border-radius:5px}
.pos{color:var(--good)} .neg{color:var(--bad)}
.btn-off{background:#3d1418;color:#ff7b72;border:1px solid #6e2329;border-radius:8px;
padding:6px 14px;cursor:pointer;font-weight:600;font-family:inherit}
.btn-off:hover{background:#5a1d22}
"""

NAV = """
<div class="nav">
  <span class="brand">⚡ ATLAS Lab</span>
  <a href="/">Experimentos</a>
  <a href="/roadmap">Roadmap</a>
  <form method="post" action="/shutdown" style="margin-left:auto"
        onsubmit="return confirm('¿Apagar el servidor de ATLAS Lab?');">
    <button class="btn-off" type="submit">⏻ Apagar</button>
  </form>
</div>
"""

PAGE = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }} · ATLAS Lab</title><style>{{ css }}</style></head>
<body>{{ nav|safe }}<div class="wrap">{{ body|safe }}</div></body></html>"""


def page(title, body):
    return render_template_string(PAGE, title=title, css=CSS, nav=NAV, body=body)


# ------------------------------------------------------------------ routes
INDEX_BODY = """
<h1>Experimentos de trading</h1>
<p class="sub">{{ rows|length }} corrida(s) registrada(s). Clic en una fila para ver el detalle.</p>
{% if rows %}
<table><thead><tr>
<th>Estrategia</th><th>Familia</th><th>Fecha</th>
<th>Sharpe</th><th>Retorno %</th><th>Max DD %</th><th>Profit Factor</th><th>Trades</th><th>Veredicto</th>
</tr></thead><tbody>
{% for r in rows %}
<tr onclick="location.href='/exp/{{ r.id }}'">
<td><b>{{ r.name }}</b></td><td>{{ r.family }}</td><td>{{ r.date }}</td>
<td class="num">{{ r.sharpe }}</td>
<td class="num {{ 'pos' if r.ret not in ['—'] and '-' not in r.ret else 'neg' }}">{{ r.ret }}</td>
<td class="num">{{ r.maxdd }}</td><td class="num">{{ r.pf }}</td><td class="num">{{ r.trades }}</td>
<td><span class="badge {{ r.verdict_class }}">{{ r.verdict or '—' }}</span></td>
</tr>
{% endfor %}
</tbody></table>
{% else %}
<div class="card">Aún no hay experimentos. Corre un script que use <code>log_experiment(...)</code>.</div>
{% endif %}
"""


@app.route("/")
def index():
    body = render_template_string(INDEX_BODY, rows=load_experiments())
    return page("Experimentos", body)


DETAIL_BODY = """
<p class="sub"><a href="/">← Experimentos</a></p>
<h1>{{ meta.name }} <span class="badge {{ vclass }}">{{ meta.verdict or 'sin veredicto' }}</span></h1>
<p class="sub">{{ meta.family }} · {{ meta.date }}</p>
<pre class="desc">{{ meta.description }}</pre>

<div class="grid">
{% for k,label,nd in keys %}
<div class="metric"><div class="k">{{ label }}</div><div class="v">{{ fmt(metrics,k,nd) }}</div></div>
{% endfor %}
</div>

<h2>Curva de equity</h2>
<iframe src="/exp/{{ meta.id }}/file/equity.html"></iframe>

<h2>Dónde hizo las operaciones</h2>
<iframe src="/exp/{{ meta.id }}/file/trades_chart.html"></iframe>

<div class="row">
  <div class="card">
    <h2 style="margin-top:0">Bitácora: ¿sirvió o no?</h2>
    <form method="post" action="/exp/{{ meta.id }}/save">
      <label>Veredicto</label>
      <select name="verdict">
        {% for opt in ['','sirvió','parcial','no sirvió'] %}
        <option value="{{opt}}" {{ 'selected' if meta.verdict==opt else '' }}>{{ opt or '— sin veredicto —' }}</option>
        {% endfor %}
      </select>
      <label style="display:block;margin-top:10px">Notas / aprendizajes</label>
      <textarea name="notes" rows="6">{{ meta.notes }}</textarea>
      <button class="btn" type="submit">Guardar</button>
    </form>
  </div>
  <div class="card">
    <h2 style="margin-top:0">Datos</h2>
    <p class="sub">Parámetros de la corrida:</p>
    <pre class="desc">{{ params_str }}</pre>
    <a class="btn alt" href="/exp/{{ meta.id }}/file/trades.csv" download>⬇ Descargar trades (CSV)</a>
  </div>
</div>
"""

METRIC_KEYS = [
    ("Total Return [%]", "Retorno total %", 2),
    ("Sharpe Ratio", "Sharpe", 3),
    ("Sortino Ratio", "Sortino", 3),
    ("Calmar Ratio", "Calmar", 3),
    ("Max Drawdown [%]", "Max Drawdown %", 2),
    ("Win Rate [%]", "Win Rate %", 1),
    ("Profit Factor", "Profit Factor", 3),
    ("Total Trades", "Trades", 0),
    ("Total Fees Paid", "Comisiones $", 2),
]


@app.route("/exp/<exp_id>")
def detail(exp_id):
    folder = os.path.join(EXPERIMENTS_DIR, exp_id)
    if not os.path.isfile(os.path.join(folder, "meta.json")):
        abort(404)
    meta = _load_json(os.path.join(folder, "meta.json"))
    metrics = _load_json(os.path.join(folder, "metrics.json"))
    params_str = json.dumps(meta.get("params", {}), indent=2, ensure_ascii=False)
    body = render_template_string(
        DETAIL_BODY, meta=meta, metrics=metrics, keys=METRIC_KEYS,
        fmt=_fmt, vclass=_verdict_class(meta.get("verdict", "")), params_str=params_str)
    return page(meta.get("name", exp_id), body)


@app.route("/exp/<exp_id>/save", methods=["POST"])
def save(exp_id):
    folder = os.path.join(EXPERIMENTS_DIR, exp_id)
    meta_p = os.path.join(folder, "meta.json")
    if not os.path.isfile(meta_p):
        abort(404)
    meta = _load_json(meta_p)
    meta["verdict"] = request.form.get("verdict", "")
    meta["notes"] = request.form.get("notes", "")
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return redirect(url_for("detail", exp_id=exp_id))


@app.route("/exp/<exp_id>/file/<path:filename>")
def exp_file(exp_id, filename):
    folder = os.path.join(EXPERIMENTS_DIR, exp_id)
    return send_from_directory(folder, filename)


@app.route("/roadmap")
def roadmap():
    raw = ""
    if os.path.isfile(ROADMAP_PATH):
        with open(ROADMAP_PATH, "r", encoding="utf-8") as f:
            raw = f.read()
    try:
        import markdown
        html = markdown.markdown(raw, extensions=["fenced_code", "tables"])
    except Exception:
        from markupsafe import escape
        html = "<pre class='desc'>" + str(escape(raw)) + "</pre>"
    body = '<h1>Roadmap / próximas actualizaciones</h1><div class="card md">' + html + "</div>"
    return page("Roadmap", body)


@app.route("/shutdown", methods=["POST"])
def shutdown():
    def _kill():
        time.sleep(0.7)
        os._exit(0)
    threading.Thread(target=_kill, daemon=True).start()
    body = ("<h1>Servidor apagado</h1>"
            "<p class='sub'>Ya puedes cerrar esta pestaña. Para volver a abrir ATLAS Lab, "
            "usa el acceso directo del escritorio.</p>")
    return page("Apagado", body)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
