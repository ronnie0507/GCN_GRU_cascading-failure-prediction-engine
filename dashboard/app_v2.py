import json
import subprocess
import time
import threading
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError
from importlib.resources import files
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

RUN = DATA / "fault-injection" / "results" / "20261213_174338"
LOCK = threading.Lock()
LIVE_HISTORY = {}
LIVE_CACHE = {}


@lru_cache(maxsize=1)
def checkpoint():
    with torch.serialization.safe_globals([
        np._core.multiarray._reconstruct, np.ndarray, np.dtype,
        np.dtypes.Float32DType, np.dtypes.Float64DType,
    ]):
        return torch.load(MODEL_PATH, map_location="cpu", weights_only=True)


def infer(m):
    saved = checkpoint()
    services = saved["services"]
    mean, std, medians, thresholds = (
        np.asarray(saved[key], dtype=np.float32)
        for key in ("mean", "std", "medians", "threshold")
    )
    seq = int(saved["sequence_length"])
    m = m.copy()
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
            "score": None if score is None else score,
            "status": status,
            "observed_features": count
        })

    results.sort(
        key=lambda item: -1 if item["score"] is None else item["score"],
        reverse=True
    )
    return results, int(wide.index[-1])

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
    run = RUN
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


def fetch_metrics(end):
    selector = '{namespace="default",container!="",container!="POD"}'
    cpu = "container_cpu_usage_seconds_total" + selector
    memory = "container_memory_working_set_bytes" + selector
    queries = {
        "cpu_cores": f"rate({cpu}[5m]) and (time()-timestamp({cpu}) < 60)",
        "memory_bytes": f"{memory} and (time()-timestamp({memory}) < 60)",
    }
    rows = {}
    for field, expression in queries.items():
        params = urlencode(dict(query=f"sum by (pod) ({expression})",
                                start=end-1800, end=end, step=15))
        with urlopen("http://127.0.0.1:9091/api/v1/query_range?" + params,
                     timeout=2) as response:
            payload = json.load(response)
        if payload.get("status") != "success":
            raise ValueError("Prometheus query failed")
        for series in payload["data"]["result"]:
            pod = series["metric"]["pod"]
            if not any(pod.startswith(s + "-") for s in checkpoint()["services"]):
                continue
            for stamp, value in series["values"]:
                if np.isfinite(float(value)):
                    rows.setdefault((stamp, pod), {})[field] = float(value)
    frame = pd.DataFrame([dict(timestamp=t, pod=p, **values)
                          for (t, p), values in rows.items()])
    needed = int(checkpoint()["sequence_length"]) + 1
    if frame.empty or not set(range(end-(needed-1)*15, end+1, 15)).issubset(frame.timestamp):
        raise ValueError("Waiting for continuous recent service metrics")
    return frame.reindex(columns=["timestamp","pod","cpu_cores","memory_bytes"])


def live_snapshot():
    end = int(time.time()) // 15 * 15
    with LOCK:
        if LIVE_CACHE.get("end") != end:
            try:
                frame = fetch_metrics(end)
                scores, target = infer(frame)
                predicted = pd.Timestamp.now(tz="UTC").isoformat()
                LIVE_HISTORY[target] = [dict(service=r["service"], timestamp=target,
                                             anomaly_score=r["score"]) for r in scores]
                while len(LIVE_HISTORY) > 240:
                    del LIVE_HISTORY[min(LIVE_HISTORY)]
                snapshot = (scores, predicted, frame, [
                    row for batch in LIVE_HISTORY.values() for row in batch], None)
            except (URLError, OSError, ValueError, RuntimeError) as exc:
                snapshot = (None, None, None, [], str(exc))
            LIVE_CACHE.update(end=end, snapshot=snapshot)
        return LIVE_CACHE["snapshot"]


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


def get_dashboard_data():
    services = checkpoint()["services"]
    limits = dict(zip(services, checkpoint()["threshold"]))
    rolling = pd.read_csv(RUN / "rolling_predictions.csv")
    scores, predicted, metrics, history, reason = live_snapshot()
    live = scores is not None
    if not live:
        predicted = rolling.prediction_time_utc.max()
        latest = rolling[rolling.prediction_time_utc == predicted].set_index("service")
        scores = []
        for service in services:
            row = latest.loc[service] if service in latest.index else None
            scores.append(dict(service=service, score=float(row.anomaly_score)
                               if row is not None and pd.notna(row.anomaly_score) else None,
                               status=str(row.status) if row is not None else "INSUFFICIENT DATA",
                               observed_features=int(row.observed_features) if row is not None else 0))
        metrics = pd.read_csv(RUN / "combined_metrics.csv")
        history = records(rolling.rename(columns={"model_target_timestamp":"timestamp"})
                          [["timestamp","service","anomaly_score"]])
    health, kube_error = get_pod_health(services)
    for item in scores:
        limit = float(limits[item["service"]])
        item.update(threshold=limit if np.isfinite(limit) else None,
                    health=health[item["service"]])
    metrics = metrics.copy()
    metrics["service"] = metrics.pod.map(lambda p: next(
        (s for s in services if p.startswith(s+"-")), None))
    metrics = metrics.groupby(["timestamp","service"], as_index=False)[
        ["cpu_cores","memory_bytes"]].mean()
    traces = []
    for path in sorted(RUN.glob("stage_*_traces.csv")):
        frame = pd.read_csv(path)[["timestamp","service","duration_ms"]].dropna()
        frame["stage"] = int(path.name.split("_")[1])
        traces.extend(records(frame))
    return dict(services=scores, experiment=get_experiment_data(),
                edges=records(pd.read_csv(DATA / "dependencies.csv")),
                threshold="Per-service P95", kubernetes_error=kube_error,
                note="Experimental healthy-baseline forecast error.",
                live=live, collection_error=reason, prediction_time_utc=predicted,
                history=history, metrics=records(metrics), traces=traces)


HTML = Path(__file__).with_name("monitor.html").read_text(encoding="utf8")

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
        elif self.path == "/plotly.js":
            payload = files("plotly").joinpath("package_data/plotly.min.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Cache-Control", "max-age=86400")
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
    ThreadingHTTPServer(("127.0.0.1", 8050), Handler).serve_forever()
