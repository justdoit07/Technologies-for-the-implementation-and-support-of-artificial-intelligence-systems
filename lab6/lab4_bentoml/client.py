import json
import sys
from pathlib import Path
import requests

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:3000"
test = json.loads(Path(__file__).with_name("test.json").read_text())
for path, body in [("/metadata", {}), ("/predict", {"features": test["x"][:1]})]:
    response = requests.post(base + path, json=body, timeout=30)
    response.raise_for_status()
    print("POST", path, response.status_code, response.json())
