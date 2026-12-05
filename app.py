"""Start the local RetinaLab prediction interface."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Timer
from urllib.parse import urlsplit
import webbrowser

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import BIOMARKERS, FEATURES, ROOT, form_fields, sha256_file


WEB = ROOT / "web"
PAGES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}
CHARTS = {"/charts/confusion.png": "holdout_confusion_matrix.png",
          "/charts/comparison.png": "grouped_cv_comparison.png",
          "/charts/roc.png": "holdout_roc.png"}


class Predictor:
    def __init__(self, model_path, results_dir):
        self.status = {"ready": False, "fields": form_fields(), "model": None, "classes": [],
                       "comparison": [], "holdout": None}
        self.model = None
        self.results_dir = results_dir
        if not model_path.is_file():
            return
        checkpoint = joblib.load(model_path)
        self.model, meta = checkpoint["pipeline"], checkpoint["metadata"]
        if meta["features"] != FEATURES:
            raise ValueError("This checkpoint uses a different input schema.")
        self.status.update(ready=True, fields=meta["fields"], model=meta["model"],
                           classes=meta["classes"], comparison=meta["cv"]["comparison"])
        metrics_path = results_dir / "test_metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics["checkpoint_sha256"] == sha256_file(model_path):
                self.status["holdout"] = metrics

    def predict(self, value_map):
        if not isinstance(value_map, dict):
            raise ValueError("Send the measurements as named fields.")
        values = {}
        for field in self.status["fields"]:
            key, label = field["name"], field["label"]
            value = value_map.get(key)
            if value is None or value == "":
                values[key] = np.nan
                continue
            if field["kind"] == "category":
                if not isinstance(value, str) or value not in field["options"]:
                    raise ValueError(f"Select a valid option for {label}.")
                values[key] = value
                continue
            try:
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Enter a number for {label}.") from error
            if not math.isfinite(value) or abs(value) >= np.finfo(np.float32).max:
                raise ValueError(f"Enter a finite measurement for {label}.")
            if key in BIOMARKERS and value < 0:
                raise ValueError(f"{label} must be zero or greater.")
            values[key] = value

        if not any(pd.notna(values[key]) for key in BIOMARKERS):
            raise ValueError("Enter at least one retinal biomarker measurement.")

        row = pd.DataFrame([values], columns=FEATURES)
        probabilities = self.model.predict_proba(row)[0]
        predicted_group = self.status["classes"][int(probabilities.argmax())]
        scores = [{"group": group, "score": float(score)}
                  for group, score in zip(self.status["classes"], probabilities)]
        return {"group": predicted_group, "scores": scores,
                "provided": sum(pd.notna(value) for value in values.values())}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, predictor, **kwargs):
        self.predictor = predictor
        super().__init__(*args, **kwargs)

    def send_bytes(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, payload):
        self.send_bytes(status, json.dumps(payload, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/workspace":
            self.send_json(200, self.predictor.status)
        elif path in PAGES:
            filename, kind = PAGES[path]
            self.send_bytes(200, (WEB / filename).read_bytes(), f"{kind}; charset=utf-8")
        elif path in CHARTS:
            chart = self.predictor.results_dir / CHARTS[path]
            if chart.is_file():
                self.send_bytes(200, chart.read_bytes(), "image/png")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_error(404)
            return
        if not self.predictor.status["ready"]:
            self.send_json(503, {"error": "Train a checkpoint before running predictions."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("The measurement request is empty or too large.")
            measurements = json.loads(self.rfile.read(size))
            self.send_json(200, self.predictor.predict(measurements))
        except (ValueError, UnicodeError) as error:
            self.send_json(400, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "best_model.joblib")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    predictor = Predictor(args.model, args.results)
    handler = partial(Handler, predictor=predictor)
    with threadpool_limits(limits=4), ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"RetinaLab is running at {url} (Ctrl+C to stop).", flush=True)
        if not args.no_browser:
            open_tab = Timer(0.2, webbrowser.open, args=[url])
            open_tab.daemon = True
            open_tab.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
