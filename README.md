# Predicting Cascading Failures in Cloud-Native Microservices Using GCN-GRU

**An experimental anomaly monitoring and failure prediction system for microservice architectures.**

## Overview

This project explores the use of Graph Convolutional Networks (GCN) and Gated Recurrent Units (GRU) to identify abnormal behaviour and potential cascading failures in cloud-native microservices.

The system combines service dependency relationships, infrastructure metrics, and distributed tracing data to monitor microservice behaviour and identify services exhibiting anomalous patterns.

The implementation uses Google's Online Boutique microservices application as the experimental benchmark.

## Research Objectives

- Model dependencies between microservices using a service dependency graph.
- Analyse temporal patterns in microservice performance metrics.
- Develop a hybrid GCN-GRU architecture for anomaly detection.
- Monitor service behaviour using Prometheus and Jaeger.
- Evaluate system behaviour under controlled latency injection.
- Visualise anomaly scores and service health through a monitoring dashboard.

## System Architecture

```text
       Online Boutique Application
                  |
          Microservices
                  |
       +----------+----------+
       |                     |
   Prometheus              Jaeger
   Metrics                 Traces
       |                     |
       +----------+----------+
                  |
          Data Collection
                  |
       Feature Extraction
                  |
       Service Dependency Graph
                  |
             GCN Layer
                  |
             GRU Layer
                  |
        Anomaly Prediction
                  |
          Monitoring API
                  |
        GCN-GRU Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| Benchmark application | Google Online Boutique |
| Containerisation | Docker |
| Orchestration | Kubernetes |
| Local cluster | Minikube |
| Metrics monitoring | Prometheus |
| Distributed tracing | OpenTelemetry |
| Trace analysis | Jaeger |
| Machine learning | PyTorch |
| Model architecture | GCN-GRU |
| Data processing | Python, Pandas |
| Dashboard | Python HTTP server, Plotly |

## Model Architecture

The proposed model combines two neural network components:

### Graph Convolutional Network (GCN)

- Represents microservices as nodes in a dependency graph.
- Captures relationships between connected services.
- Learns service-level features using graph structure.

### Gated Recurrent Unit (GRU)

- Processes sequential service metrics.
- Learns temporal performance patterns.
- Helps identify changes in service behaviour over time.

### Combined GCN-GRU

The GCN component captures relationships between services, while the GRU component captures temporal dependencies.

The combined architecture is used to generate service-level anomaly scores and identify potential abnormal behaviour.

## Monitoring and Data Collection

The monitoring pipeline collects:

- CPU and memory utilisation.
- Microservice performance metrics.
- Service dependency information.
- Distributed trace data.
- Application span latency.

Prometheus is used for metrics collection, while Jaeger provides distributed tracing information.

## Fault Injection Experiments

Controlled latency injection is used to study how performance degradation affects connected microservices.

The experiment consists of four stages:

| Stage | Injected latency | Purpose |
|---|---:|---|
| Stage 1 | 0 ms | Baseline observation |
| Stage 2 | 100 ms | Low-latency degradation |
| Stage 3 | 300 ms | Higher-latency degradation |
| Stage 4 | 0 ms | Recovery observation |

The collected metrics and traces are analysed to observe service-level performance changes and model predictions.

**Note:** Injected latency values represent experimental configurations, not measured application latency.

## Experimental Monitoring Dashboard

The dashboard provides:

- Number of monitored services.
- Anomaly candidate count.
- Normal service count.
- Service-level anomaly scores.
- Fault injection experiment results.
- Trace latency measurements.
- Rolling prediction information.

It reads experiment data and presents the latest available monitoring results.

## Project Structure

```text
online-boutique/
│
├── dashboard/
│   ├── app.py
│   └── app_v2.py
│
├── research-data/
│   ├── baseline/
│   ├── fault-injection/
│   │   ├── results/
│   │   ├── dynamic_controller.py
│   │   └── analyze_timeline.py
│   │
│   ├── model/
│   │   ├── gcn_gru.py
│   │   ├── gcn_gru_v2.py
│   │   ├── predict.py
│   │   ├── predict_v2.py
│   │   ├── gcn_gru_model.pt
│   │   └── gcn_gru_model_v2.pt
│   │
│   ├── collect_metrics.py
│   └── extract_traces.py
│
├── otel-servicemonitor.yaml
├── otel-values.yaml
└── README.md
```

## Experimental Results

The current experimental implementation includes:

- Baseline service monitoring.
- Multiple latency injection experiment runs.
- Metrics and distributed trace collection.
- GCN-GRU V2 rolling predictions.
- Service-level anomaly candidate identification.
- Recovery-stage observations.

The latest recorded experiment is:

**Experiment ID:** `20261213_174338`

Results are stored in:

```text
research-data/fault-injection/results/
```

The current results are experimental observations. Further repeated experiments and quantitative evaluation are required to establish prediction accuracy, false-positive rates, and generalisation performance.

## Run the dashboard with live Prometheus metrics

These PowerShell commands run from the repository root. Use Docker Desktop with Linux containers, kind, kubectl, and Python 3.13. This setup uses a single-node kind cluster named `boutique-monitor`.

### 1. Deploy Online Boutique and Prometheus

With Docker Desktop running, create the cluster once or reuse it.

```powershell
if ((kind get clusters) -notcontains 'boutique-monitor') {
    kind create cluster --name boutique-monitor --wait 180s
}
kubectl config use-context kind-boutique-monitor
kubectl --context kind-boutique-monitor apply -f release/kubernetes-manifests.yaml
kubectl --context kind-boutique-monitor wait --for=condition=Available deployment --all -n default --timeout=8m
python monitoring/install.py
```

The installer discovers the node address and copies its public serving certificate into the monitoring namespace. Prometheus scrapes kubelet CPU and memory measurements every 10 seconds with read-only metrics access. The deployment retains up to 24 hours of samples on a persistent volume.

### 2. Connect the dashboard

Keep the port-forward running in one terminal.

```powershell
kubectl --context kind-boutique-monitor -n boutique-monitoring port-forward --address 127.0.0.1 service/prometheus 9091:9090
```

In a second terminal, create the environment on first use and install the dashboard dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas torch plotly
```

Start the dashboard using the same Windows account that can run `kubectl get pods -n default`.

```powershell
.\.venv\Scripts\python.exe dashboard/app_v2.py
```

Open [the local dashboard](http://127.0.0.1:8050/). It shows the bundled experiment until Prometheus supplies 11 consecutive 15-second metric timestamps. In a third terminal, check the scrape target and the dashboard's current data source.

```powershell
(Invoke-RestMethod http://127.0.0.1:9091/api/v1/targets).data.activeTargets | Select-Object health,lastError
$d = Invoke-RestMethod http://127.0.0.1:8050/api/data
$d | Select-Object live,collection_error,prediction_time_utc
$d.services | Select-Object service,score,threshold,status,observed_features
```

A healthy target reports `up`. When `live` is true, the dashboard computes scores from cluster metrics with the saved GCN-GRU V2 checkpoint.

### Verified cartservice recovery

On December 14, 2026, two consecutive live samples crossed the same service-specific validation threshold. Both predictions used observed CPU and memory. The cluster ran its ordinary Online Boutique workload throughout, without fault injection or a Kubernetes restart.

| Metric time (UTC) | Score | Validation threshold | Model status |
|---|---:|---:|---|
| 03:12:45 | 0.360310 | 0.354974 | ANOMALY CANDIDATE |
| 03:13:00 | 0.346241 | 0.354974 | NORMAL |

This records a return below the model threshold. Future crossings depend on the workload. [Captured timestamps, metrics, and scores](research-data/live-observations/cartservice-20261214.json)


## Research Scope and Limitations

- Evaluation is currently based on the Online Boutique benchmark.
- Experiments use controlled latency injection.
- Prediction performance requires further validation across repeated experimental runs.
- The current implementation is an experimental research prototype, not a production failure-prevention system.

## Future Enhancements

- Expand the range of fault injection scenarios.
- Improve anomaly detection and reduce false positives.
- Evaluate model performance using precision, recall, and F1-score.
- Compare GCN-GRU against baseline anomaly detection approaches.
- Evaluate generalisation across different microservice workloads.
- Improve real-time monitoring and visualisation.

## Authors

**Research Project:** Predicting Cascading Failures in Cloud-Native Microservices

**Team Members:**
- Avinash B. Zirli
- Sagar U. B.
- Ramesh S. K.

## Repository

[GCN-GRU Cascading Failure Prediction](https://github.com/Avinash1986-abc/gcn-gru-cascading-failure-prediction)
