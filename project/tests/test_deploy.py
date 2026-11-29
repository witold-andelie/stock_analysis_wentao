"""R5 deployment packaging: manifests parse and reference the right image / port / health path."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT.parent / ".github" / "workflows"


def _pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, ver = line.split("==")
            out[name.lower()] = ver
    return out


def test_runtime_requirements_subset_of_full_pins():
    full, rt = _pins(ROOT / "requirements.txt"), _pins(ROOT / "requirements-runtime.txt")
    assert rt and set(rt) <= set(full)
    assert all(full[k] == v for k, v in rt.items())
    for banned in ("jupyter", "nbconvert", "ipykernel", "pytest"):
        assert banned not in rt


def test_dockerfile_uses_runtime_requirements():
    assert "requirements-runtime.txt" in (ROOT / "Dockerfile").read_text()


def test_dockerfile_builds_web_app():
    """R5.1: a node stage builds web/dist; the runtime image carries only the built files."""
    text = (ROOT / "Dockerfile").read_text()
    assert "AS web" in text and "npm ci" in text and "npm run build" in text
    assert "COPY --from=web /web/dist ./web/dist" in text
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert "web/node_modules/" in ignored and "web/dist/" in ignored
    pkg = json.loads((ROOT / "web" / "package.json").read_text())
    assert {"build", "test"} <= set(pkg["scripts"]) and (ROOT / "web" / "package-lock.json").exists()
    assert all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in {**pkg["dependencies"], **pkg["devDependencies"]}.values())


def test_ci_builds_and_tests_web_app():
    wf = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    steps = " ".join(str(s.get("run", "")) for s in wf["jobs"]["web"]["steps"])
    assert "npm ci" in steps and "npm test" in steps and "npm run build" in steps
    assert wf["jobs"]["web"]["defaults"]["run"]["working-directory"] == "project/web"


def test_image_workflow():
    wf = yaml.safe_load((WORKFLOWS / "image.yml").read_text())
    on = wf.get("on") or wf[True]
    assert "workflow_dispatch" in on and on["push"]["branches"] == ["main"]
    assert on["push"]["paths"] == ["project/**"]
    pub = wf["jobs"]["publish"]
    assert pub["permissions"]["packages"] == "write"
    text = (WORKFLOWS / "image.yml").read_text()
    assert "ghcr.io/${owner}/driftrev" in text and ":latest" in text and "sha-" in text
    assert "docker/build-push-action" in text and "type=gha" in text
    assert wf["jobs"]["verify"]["needs"] == "publish"


def test_cloud_run_manifest():
    svc = yaml.safe_load((ROOT / "deploy/cloudrun/service.yaml").read_text())
    c = svc["spec"]["template"]["spec"]["containers"][0]
    assert "driftrev:latest" in c["image"]
    assert c["ports"][0]["containerPort"] == 8000
    assert c["livenessProbe"]["httpGet"]["path"] == "/health"
    names = {e["name"] for e in c["env"]}
    assert {"DRIFTREV_API_TOKEN", "SEC_USER_AGENT", "DRIFTREV_DATA_DIR"} <= names
    assert svc["spec"]["template"]["metadata"]["annotations"]["autoscaling.knative.dev/maxScale"] == "1"
    assert c["volumeMounts"][0]["mountPath"] == "/data"
    assert "30 22 * * 1-5" in (ROOT / "deploy/cloudrun/deploy.sh").read_text()


def test_fly_manifest():
    import tomllib
    fly = tomllib.loads((ROOT / "deploy/fly/fly.toml").read_text())
    assert fly["build"]["image"].endswith("/driftrev:latest")
    assert fly["http_service"]["internal_port"] == 8000
    assert fly["http_service"]["checks"][0]["path"] == "/health"
    assert fly["mounts"]["destination"] == "/data"


def test_render_manifest():
    """R5.1: free plan, no disk, read-only web app + public GET API, data synced from Run Artifacts."""
    r = yaml.safe_load((ROOT / "deploy/render/render.yaml").read_text())
    svc = r["services"][0]
    assert svc["type"] == "web" and svc["runtime"] == "image" and svc["plan"] == "free"
    assert "disk" not in svc and svc["numInstances"] == 1
    assert svc["healthCheckPath"] == "/health"
    assert svc["image"]["url"].endswith("/driftrev:latest")
    # Render does not run dockerCommand through a shell: no quoting, no ${VAR}; the port must match PORT
    cmd = svc["dockerCommand"]
    assert cmd.split()[:2] == ["uvicorn", "driftrev.api:asgi"] and not any(c in cmd for c in "'\"$")
    env = {e["key"]: e.get("value") for e in svc["envVars"] if "value" in e}
    assert cmd.split()[cmd.split().index("--port") + 1] == env.pop("PORT")
    assert env == {"DRIFTREV_DATA_DIR": "/data", "DRIFTREV_BUNDLE_SYNC": "true", "DRIFTREV_PUBLIC_READ": "true",
                   "DRIFTREV_READ_ONLY": "true", "DRIFTREV_ALLOW_ORDERS": "false", "DRIFTREV_WEB_DIR": "/app/web/dist"}
    secrets = {e["key"] for e in svc["envVars"] if e.get("sync") is False}
    assert secrets == {"DRIFTREV_GITHUB_TOKEN", "DRIFTREV_API_TOKEN"}


def test_no_secrets_committed_in_manifests():
    for p in (ROOT / "deploy").rglob("*"):
        if p.is_file():
            assert not re.search(r"(sk-|xai-)[A-Za-z0-9]{20,}", p.read_text()), p


def test_streamlit_cloud_requirements():
    """R5.1 mirror: dashboard/requirements.txt pins equal requirements.txt and cover every third-party import
    of the dashboard and of driftrev.{config,artifacts,bundle}."""
    import ast
    import sys

    full, dash = _pins(ROOT / "requirements.txt"), _pins(ROOT / "dashboard" / "requirements.txt")
    assert dash and all(full[k] == v for k, v in dash.items())
    dist = {"dotenv": "python-dotenv"}
    for path in (ROOT / "dashboard/app.py", *(ROOT / "src/driftrev" / f"{m}.py" for m in ("config", "artifacts", "bundle"))):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            for top in {n.split(".")[0] for n in names}:
                if top in sys.stdlib_module_names or top in ("driftrev", "__future__"):
                    continue
                assert dist.get(top, top) in dash, f"{path.name} imports {top}, missing from dashboard/requirements.txt"
