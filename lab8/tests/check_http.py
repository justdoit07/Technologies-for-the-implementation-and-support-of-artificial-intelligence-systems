"""Проверка работающего Docker Compose. Достаточно стандартной библиотеки."""
import json, time, sys, csv
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
from urllib.parse import urlencode

opener = build_opener(ProxyHandler({}))
API = "http://127.0.0.1:8008"
PROM = "http://127.0.0.1:9098"
GRAF = "http://127.0.0.1:3008"
ROOT = Path(__file__).resolve().parents[1]


def request(url, data=None, expected=200):
    body = None if data is None else json.dumps(data).encode()
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        response = opener.open(req, timeout=90)
    except HTTPError as exc:
        response = exc
    with response:
        payload = response.read().decode()
        assert response.code == expected, (url, response.code, payload[:200])
        if "application/json" in response.headers["Content-Type"]:
            return json.loads(payload)
        return payload


def check():
    assert request(API + "/health")["model"] == "ruGPT-8"
    assert "Продолжение стихотворения" in request(API + "/")
    assert "/generate" in request(API + "/openapi.json")["paths"]
    base = dict(prompt="Над тихой рекой", lines=3, seed=18, temperature=0.8)
    a = request(API + "/generate", base)
    assert a["complete"] and len(a["continuation"].splitlines()) == 3
    assert a == request(API + "/generate", base)
    print(a["prompt"], a["continuation"], sep="\n")
    for patch in [dict(prompt="  "),dict(lines=7),dict(temperature=0),dict(seed=-1),
                  dict(prompt="я"*241),dict(lines="3"),dict(prompt="<s>"),dict(foo=True)]:
        request(API + "/generate", {**base, **patch}, 422)
    assert "poetry_duration_seconds_count" in request(API + "/metrics")
    print("Маршруты, повторяемость и 8 некорректных запросов проверены.")


def benchmark(count=24):
    records = []
    for i in range(count):
        q = dict(prompt="Над тихой рекой", lines=1 if i < count//2 else 3,
                 seed=18+i%(count//2), temperature=0.8)
        start = time.perf_counter()
        ans = request(API + "/generate", q)
        records.append(dict(lines=q["lines"], seed=q["seed"], status=200, tokens=ans["tokens"],
                            complete=ans["complete"], seconds=round(time.perf_counter()-start,5)))
        time.sleep(1)
    return records


def monitor():
    dash = request(GRAF + "/api/dashboards/uid/poetry8")["dashboard"]
    assert len(dash["panels"]) == 6
    for panel in dash["panels"]:
        expr = panel["targets"][0]["expr"]
        data = request(PROM + "/api/v1/query?" + urlencode({"query":expr}))
        series = data["data"]["result"]
        assert data["status"] == "success" and series, expr
        if panel["id"] == 1:
            assert series[0]["value"][1] == "1"
        print(panel["title"], [s["value"][1] for s in series])


if __name__ == "__main__":
    check()
    if "--load" in sys.argv:
        rows = benchmark()
        with Path("latency.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print("Записано измерений:", len(rows))
    time.sleep(12)
    monitor()
