"""Install the dashboard scrape configuration on the single-node boutique kind cluster."""
import argparse
import ipaddress
import json
import subprocess
from pathlib import Path

CONTEXT = "kind-boutique-monitor"
NODE = "boutique-monitor-control-plane"
NAMESPACE = "boutique-monitoring"


def command(args, data=None):
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, check=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="validate against an existing monitoring namespace")
    options = parser.parse_args()
    kubectl = ["kubectl", "--context", CONTEXT]
    address = command(kubectl + ["get", "node", NODE, "-o",
        "jsonpath={.status.addresses[?(@.type=='InternalIP')].address}"]).decode()
    ip = ipaddress.ip_address(address)
    target = f"[{ip}]" if ip.version == 6 else str(ip)
    manifest = Path(__file__).with_name("prometheus.yaml").read_text(encoding="utf-8-sig")
    cert = command(["docker", "exec", NODE, "cat", "/var/lib/kubelet/pki/kubelet.crt"])
    config = json.dumps({"apiVersion": "v1", "kind": "ConfigMap",
        "metadata": {"namespace": NAMESPACE, "name": "kubelet-tls"},
        "data": {"ca.pem": cert.decode("ascii")}})
    apply = kubectl + ["apply", "-f", "-"]
    if options.dry_run:
        apply.append("--dry-run=server")
    for document in (manifest.replace("__NODE_ADDRESS__", target), config):
        print(command(apply, document.encode()).decode().strip())
    if not options.dry_run:
        subprocess.run(kubectl + ["-n", NAMESPACE, "rollout", "status",
            "deployment/prometheus", "--timeout=4m"], check=True)


if __name__ == "__main__":
    main()
