import csv
import json
import sys
import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests

FAST, BENTO = sys.argv[1:3]
urls = {"FastAPI": FAST, "BentoML": BENTO}
data = json.loads(Path("test.json").read_text())
out = Path("evidence")
n = len(data["x"])

def post(url, payload, session=requests):
    response = session.post(url, json=payload, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"{url}: HTTP {response.status_code}, {response.text[:400]}")
    return response.json()

def predict(name, i, session=requests):
    x = data["x"][i]
    value = post(urls[name] + "/predict",
                 {"features": [x] if name == "BentoML" else x}, session)
    if name == "BentoML":
        assert len(value) == 1
        return value[0]
    return value

def validate(answer, i):
    assert answer["class_id"] == data["pred"][i]
    assert len(answer["proba"]) == 2
    delta = max(abs(a - b) for a, b in zip(answer["proba"], data["proba"][i]))
    assert delta < 1e-10
    return delta

def sizes():
    return post(BENTO + "/batches", {})

def check_api():
    md = post(BENTO + "/metadata", {})
    assert md["n_features"] == requests.get(FAST + "/metadata", timeout=10).json()["n_features"] == 30
    assert md["model"] == Path("model/tag.txt").read_text().strip()
    for path in ["/docs", "/docs.json", "/metrics", "/readyz"]:
        response = requests.get(BENTO + path, timeout=20)
        response.raise_for_status()
        print("GET", path, response.status_code)
        if path == "/docs.json":
            schema = response.json()
            assert all("post" in schema["paths"][p] for p in ("/predict", "/metadata"))
            (out / "openapi.json").write_text(json.dumps(schema, indent=2))
    report = {"metadata": md}
    for name in urls:
        with requests.Session() as session:
            answers = [predict(name, i, session) for i in range(n)]
        errors = [validate(v, i) for i, v in enumerate(answers)]
        correct = sum(v["class_id"] == y for v, y in zip(answers, data["y"]))
        print(f"{name}: совпало с Pipeline {n}/{n}, с метками {correct}/{n}, max |Δp| = {max(errors):.2g}")
        report[name] = dict(correct=correct, checked=n, max_diff=max(errors), first=answers[:2])
    pair = post(BENTO + "/predict", {"features": data["x"][:2]})
    assert len(pair) == 2
    for i, row in enumerate(pair):
        validate(row, i)
    print("Один запрос с двумя строками, классы:", [r["class_id"] for r in pair])
    (out / "checks.json").write_text(json.dumps(report, indent=2))

# На каждый поток приходится свой HTTP-сеанс с повторным использованием соединений.
local = threading.local()
def one(args):
    name, i = args
    if not hasattr(local, "session"):
        local.session = requests.Session()
    idx = i % n
    start = time.perf_counter()
    result = predict(name, idx, local.session)
    ms = 1000 * (time.perf_counter() - start)
    validate(result, idx)
    return ms

def series(name, workers, rep, count=200):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, [(name, i) for i in range(32)]))  # прогрев
        offset = len(sizes()) if name == "BentoML" else 0
        tasks = [(name, i) for i in range(count)]
        start = time.perf_counter()
        lat = list(pool.map(one, tasks))
        duration = time.perf_counter() - start
    batches = sizes()[offset:] if name == "BentoML" else []
    if name == "BentoML":
        assert sum(batches) == count and max(batches) <= 64
    row = dict(service=name, workers=workers, repeat=rep, success=len(lat),
               seconds=duration, p50_ms=float(np.percentile(lat, 50)),
               p95_ms=float(np.percentile(lat, 95)), rps=len(lat) / duration,
               batches=batches)
    print(f"{workers:2}  {rep}   {name:7}  {len(lat):3}  {duration:6.3f}  "
          f"{row['p50_ms']:7.2f} {row['p95_ms']:7.2f} {row['rps']:8.1f}")
    return row, lat

def bench():
    rows = []
    print("Пот. №   Сервис   OK   Время,с   p50     p95    зап./с")
    with (out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["service","workers","repeat","index","test_index","ms"])
        for workers in (1, 16):
            for rep in range(1, 4):
                order = list(urls) if rep % 2 else list(reversed(urls))
                for name in order:
                    row, lat = series(name, workers, rep)
                    rows.append(row)
                    writer.writerows((name, workers, rep, j, j % n, ms) for j, ms in enumerate(lat))
    (out / "series.json").write_text(json.dumps(rows, indent=2))
    summary = []
    for workers in (1, 16):
        for name in urls:
            group = [r for r in rows if r["workers"] == workers and r["service"] == name]
            values = np.loadtxt(out / "latency.csv", delimiter=",", skiprows=1, usecols=5)
            mask = np.repeat([r in group for r in rows], [r["success"] for r in rows])
            lat = values[mask]
            elapsed = sum(r["seconds"] for r in group)
            summary.append(dict(service=name, workers=workers, success=len(lat),
                          p50=float(np.percentile(lat, 50)), p95=float(np.percentile(lat, 95)),
                          seconds=elapsed, rps=len(lat) / elapsed))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    batches = [b for r in rows if r["workers"] == 16 for b in r["batches"]]
    print("Размер пакета → число вызовов:", dict(sorted(Counter(batches).items())))
    print(f"При 16 потоках: {sum(batches)} объектов, {len(batches)} вызовов predict_proba.")
    if max(batches) == 1:
        print("В этом запуске объединения не было. Повторите при большей нагрузке.")

if __name__ == "__main__":
    if sys.argv[3] == "check":
        check_api()
    else:
        bench()
