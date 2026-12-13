import json
import subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "research-data"
MODEL_PATH = DATA / "model" / "gcn_gru_model_v2.pt"

class GCNGRU(nn.Module):
    def __init__(self, features=2, hidden=32):
        super().__init__()
        self.gcn = nn.Linear(features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, features)

    def forward(self, x, adj):
        x = torch.einsum("ij,btjf->btif", adj, x)
        x = torch.relu(self.gcn(x))
        b, t, nodes, hidden = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b * nodes, t, hidden)
        _, h = self.gru(x)
        return self.head(h[-1]).reshape(b, nodes, -1)

def get_model_scores():
    saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    services = saved["services"]
    mean = np.asarray(saved["mean"], dtype=np.float32)
    std = np.asarray(saved["std"], dtype=np.float32)
    medians = np.asarray(saved["medians"], dtype=np.float32)
    thresholds = np.asarray(saved["threshold"], dtype=np.float32)
    seq = int(saved["sequence_length"])

    # Prefer the latest recorded GCN-GRU prediction from a completed
    # fault-injection experiment when rolling predictions are available.
    results_root = DATA / "fault-injection" / "results"
    prediction_files = sorted(
        results_root.glob("*/rolling_predictions.csv"),
        key=lambda f: f.parent.name,
        reverse=True
    )

    if prediction_files:
        prediction_file = prediction_files[0]
        rolling = pd.read_csv(prediction_file)

        if not rolling.empty:
            rolling["prediction_time_utc"] = pd.to_datetime(
                rolling["prediction_time_utc"], utc=True
            )
            latest_time = rolling["prediction_time_utc"].max()
            latest = rolling[
                rolling["prediction_time_utc"] == latest_time
            ]

            by_service = {
                str(row["service"]): row
                for _, row in latest.iterrows()
            }

            results = []
            for service in services:
                row = by_service.get(service)

                if row is None:
                    score, status, count = None, "INSUFFICIENT DATA", 0
                else:
                    score = float(row["anomaly_score"])
                    if not np.isfinite(score):
                        score = None
                    status = str(row["status"])
                    count = int(row["observed_features"])

                results.append({
                    "service": service,
                    "score": None if score is None else round(score, 5),
                    "status": status,
                    "observed_features": count
                })

            results.sort(
                key=lambda item: -1 if item["score"] is None
                else item["score"],
                reverse=True
            )

            stage = int(latest["stage"].iloc[0])
            latency = int(latest["injected_latency_ms"].iloc[0])
            label = f"Rolling · Stage {stage} · {latency} ms"
            return results, label, services

    m = pd.read_csv(DATA / "metrics.csv")
    m["service"] = m["pod"].apply(
        lambda p: next((s for s in services if p.startswith(s + "-")), None)
    )
    m = m.dropna(subset=["service"])
    m = m.groupby(["timestamp", "service"])[
        ["cpu_cores", "memory_bytes"]
    ].mean().reset_index()

    wide = m.pivot(
        index="timestamp", columns="service",
        values=["cpu_cores", "memory_bytes"]
    )
    columns = pd.MultiIndex.from_product(
        [services, ["cpu_cores", "memory_bytes"]]
    )
    wide = wide.swaplevel(0, 1, axis=1).reindex(columns=columns)

    raw = wide.to_numpy(dtype=np.float32)
    observed = np.isfinite(raw)

    if len(raw) < seq + 1:
        raise RuntimeError("Not enough metric history to run inference.")

    # Match v2 preprocessing: causal forward-fill, then training medians.
    median_values = medians.reshape(-1)
    filled = pd.DataFrame(raw).ffill().fillna(
        pd.Series(median_values)
    ).to_numpy(dtype=np.float32)

    safe_std = np.where(std < 1e-8, 1.0, std)
    data = np.clip((filled.reshape(
        len(filled), len(services), 2
    ) - mean) / safe_std, -8, 8)

    # Forecast the latest observation using only the preceding sequence.
    x = torch.tensor(data[-seq-1:-1]).unsqueeze(0)
    actual = (raw[-1].reshape(len(services), 2) - mean) / safe_std
    valid = observed[-1].reshape(len(services), 2)

    edges = pd.read_csv(DATA / "dependencies.csv")
    idx = {service: i for i, service in enumerate(services)}
    A = np.eye(len(services), dtype=np.float32)

    for _, edge in edges.iterrows():
        if edge.source_service in idx and edge.target_service in idx:
            A[idx[edge.source_service], idx[edge.target_service]] = 1
            A[idx[edge.target_service], idx[edge.source_service]] = 1

    A /= np.sqrt(A.sum(1, keepdims=True) * A.sum(0, keepdims=True))

    model = GCNGRU()
    model.load_state_dict(saved["model_state"])
    model.eval()

    with torch.no_grad():
        forecast = model(x, torch.tensor(A)).squeeze(0).numpy()

    results = []
    for i, service in enumerate(services):
        mask = valid[i]
        count = int(mask.sum())

        if count == 0:
            score = None
            status = "INSUFFICIENT DATA"
        else:
            score = float(np.mean((forecast[i, mask] - actual[i, mask]) ** 2))
            threshold = thresholds[i]

            if not np.isfinite(threshold):
                status = "INSUFFICIENT VALIDATION"
            elif score > threshold:
                status = "ANOMALY CANDIDATE"
            else:
                status = "NORMAL"

        results.append({
            "service": service,
            "score": None if score is None else round(score, 5),
            "status": status,
            "observed_features": count
        })

    results.sort(
        key=lambda item: -1 if item["score"] is None else item["score"],
        reverse=True
    )
    return results, "Per-service P95", services

def get_pod_health(services):
    health = {s: {"pods": 0, "ready": 0, "restarts": 0}
              for s in services}

    try:
        result = subprocess.run(
            ["kubectl", "get", "pods", "-n", "default", "-o", "json"],
            capture_output=True, text=True, timeout=8, check=True
        )
        pods = json.loads(result.stdout).get("items", [])

        for pod in pods:
            name = pod["metadata"]["name"]
            service = next(
                (s for s in services if name.startswith(s + "-")), None
            )
            if service is None:
                continue

            health[service]["pods"] += 1
            statuses = pod.get("status", {}).get("containerStatuses", [])
            ready = bool(statuses) and all(c.get("ready", False) for c in statuses)
            if ready:
                health[service]["ready"] += 1
            health[service]["restarts"] += sum(
                c.get("restartCount", 0) for c in statuses
            )

    except Exception as exc:
        return health, str(exc)

    return health, None


def get_experiment_data():
    results_dir = DATA / "fault-injection" / "results"
    folders = [p for p in results_dir.iterdir() if p.is_dir()]
    if not folders:
        return {"run": None, "rows": []}

    run = max(folders, key=lambda p: p.stat().st_mtime)
    stage_names = {
        1: "Baseline (0 ms)",
        2: "Fault (100 ms)",
        3: "Fault (300 ms)",
        4: "Recovery (0 ms)"
    }
    rows = []

    for file in sorted(run.glob("stage_*_traces.csv")):
        import re
        match = re.match(r"stage_(\d+)_", file.name)
        if not match:
            continue
        stage = int(match.group(1))
        frame = pd.read_csv(file)
        if frame.empty or "duration_ms" not in frame.columns:
            continue

        frame["duration_ms"] = pd.to_numeric(
            frame["duration_ms"], errors="coerce"
        )
        frame = frame.dropna(subset=["duration_ms"])

        for service, group in frame.groupby("service"):
            rows.append({
                "stage": stage_names.get(stage, f"Stage {stage}"),
                "stage_number": stage,
                "service": str(service),
                "spans": int(len(group)),
                "median_ms": round(float(group["duration_ms"].median()), 4),
                "p95_ms": round(float(group["duration_ms"].quantile(.95)), 4)
            })

    rows.sort(key=lambda r: (r["stage_number"], r["service"]))
    return {"run": run.name, "rows": rows}


def get_dashboard_data():
    results, threshold, services = get_model_scores()
    health, kube_error = get_pod_health(services)
    edges = pd.read_csv(DATA / "dependencies.csv").fillna("").to_dict("records")

    for item in results:
        item["health"] = health[item["service"]]

    return {
        "services": results,
        "experiment": get_experiment_data(),
        "edges": edges,
        "threshold": threshold,
        "kubernetes_error": kube_error,
        "note": "Experimental healthy-baseline anomaly indicator. Not a failure probability or validated cascading-failure prediction."
    }

HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GCN-GRU Microservice Monitor</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#101827;color:#e8eef8;font-family:Arial,sans-serif}
header{padding:22px 5%;background:#172338;border-bottom:1px solid #30415c}
h1{margin:0;font-size:25px}
header p{color:#aabbd1;margin:8px 0 0}
main{max-width:1200px;margin:auto;padding:24px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}
.card,.panel{background:#1a2940;border:1px solid #30415c;border-radius:12px;padding:18px}
.card small{color:#aabbd1}
.card strong{display:block;font-size:27px;margin-top:10px}
.panel{margin-top:20px;overflow-x:auto}
h2{font-size:18px;margin:0 0 15px}
table{width:100%;border-collapse:collapse;min-width:650px}
th,td{text-align:left;padding:12px 10px;border-bottom:1px solid #30415c}
th{color:#aabbd1;font-size:13px}
.normal{color:#62d9a2;font-weight:bold}
.anomaly{color:#ffb45e;font-weight:bold}
.bad{color:#ff7777}
.good{color:#62d9a2}
.edge-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px}
.edge{padding:10px;background:#22334c;border-radius:7px;color:#cbd8e9}
.note{color:#f5ca79;line-height:1.5}
#updated{color:#aabbd1;font-size:13px}
button{background:#385d91;color:white;border:0;border-radius:7px;padding:10px 15px;cursor:pointer}
</style>
</head>
<body>
<header>
<h1>GCN-GRU Microservice Monitor</h1>
<p>Online Boutique · Experimental anomaly monitoring dashboard</p>
</header>
<main>
<div class="cards">
<div class="card"><small>Services monitored</small><strong id="total">--</strong></div>
<div class="card"><small>Anomaly candidates</small><strong id="anomalies">--</strong></div>
<div class="card"><small>Normal services</small><strong id="normal">--</strong></div>
<div class="card"><small>Threshold method</small><strong id="threshold">--</strong></div>
</div>


<section class="panel">
<h2>Fault Injection Experiment — Trace Latency</h2>
<p class="note">Actual Jaeger application-span measurements collected during the four experiment stages. Values are observed latency, not model predictions.</p>
<p id="experimentRun">Loading experiment...</p>
<table>
<thead><tr><th>Stage</th><th>Service</th><th>Spans</th><th>Median latency (ms)</th><th>P95 latency (ms)</th></tr></thead>
<tbody id="experimentRows"></tbody>
</table>
</section>

<section class="panel">
<h2>Service scores and Kubernetes health</h2>
<p id="updated">Loading...</p>
<table>
<thead><tr><th>Service</th><th>Anomaly score</th><th>Model status</th><th>Ready pods</th><th>Total pods</th><th>Restarts</th></tr></thead>
<tbody id="services"></tbody>
</table>
</section>

<section class="panel">
<h2>Observed service dependencies</h2>
<p class="note">These are the 12 dependencies observed in the collected traces, not necessarily the complete application dependency graph.</p>
<div id="edges" class="edge-list"></div>
</section>

<section class="panel">
<h2>Interpretation and limitations</h2>
<p class="note" id="note"></p>
<p>Scores measure forecast error against the saved healthy-baseline model. Each service uses its own validation threshold. These are experimental anomaly indicators, not failure probabilities or validated cascading-failure predictions.</p>
<p id="kubeerror" class="bad"></p>
<button onclick="refresh()">Refresh now</button>
</section>
</main>
<script>
async function refresh(){
 try{
  const response=await fetch('/api/data');
  const d=await response.json();
  if(d.error) throw new Error(d.error);
  const anomalies=d.services.filter(s=>s.status==='ANOMALY CANDIDATE').length;
  document.getElementById('total').textContent=d.services.length;
  document.getElementById('anomalies').textContent=anomalies;
  document.getElementById('normal').textContent=d.services.filter(s=>s.status==='NORMAL').length;
  document.getElementById('threshold').textContent=d.threshold;
  document.getElementById('updated').textContent='Updated: '+new Date().toLocaleTimeString();
  document.getElementById('note').textContent=d.note;

  const exp=d.experiment || {rows:[]};
  document.getElementById('experimentRun').textContent =
    exp.run ? 'Experiment run: '+exp.run : 'No experiment data found.';
  document.getElementById('experimentRows').innerHTML =
    (exp.rows || []).map(r=>`<tr>
      <td>${r.stage}</td><td>${r.service}</td><td>${r.spans}</td>
      <td>${Number(r.median_ms).toFixed(4)}</td>
      <td>${Number(r.p95_ms).toFixed(4)}</td>
    </tr>`).join('') ||
    '<tr><td colspan="5">No trace measurements available.</td></tr>';

  document.getElementById('kubeerror').textContent=d.kubernetes_error ?
    'Kubernetes status unavailable: '+d.kubernetes_error : '';
  document.getElementById('services').innerHTML=d.services.map(s=>{
   const h=s.health;
   const statusClass=s.status==='NORMAL'?'normal':s.status==='ANOMALY CANDIDATE'?'anomaly':'bad';
   return `<tr>
    <td>${s.service}</td><td>${s.score===null ? "N/A" : s.score.toFixed(5)}</td>
    <td class="${statusClass}">${s.status}</td>
    <td>${h.ready}</td><td>${h.pods}</td><td class="${h.restarts>0?'anomaly':''}">${h.restarts}</td>
   </tr>`;
  }).join('');
  document.getElementById('edges').innerHTML=d.edges.map(e=>
   `<div class="edge">${e.source_service} → ${e.target_service}</div>`
  ).join('');
 }catch(e){
  document.getElementById('updated').textContent='Dashboard error: '+e.message;
 }
}
refresh();
setInterval(refresh,15000);
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/data":
            try:
                payload = json.dumps(get_dashboard_data()).encode()
                self.send_response(200)
            except Exception as exc:
                payload = json.dumps({"error": str(exc)}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/":
            payload = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))

if __name__ == "__main__":
    print("Dashboard running at http://localhost:8050")
    ThreadingHTTPServer(("0.0.0.0", 8050), Handler).serve_forever()
