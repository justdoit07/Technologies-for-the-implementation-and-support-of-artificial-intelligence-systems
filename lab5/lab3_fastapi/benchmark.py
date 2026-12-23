"""Реальные HTTP-запросы: 100 последовательно и 100 с concurrency=16."""
import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent


def run(url='http://127.0.0.1:8000', count=100):
    payload = json.loads((ROOT / 'examples/single.json').read_text())
    def one(i):
        t = time.perf_counter()
        r = requests.post(url + '/predict', json=payload, timeout=30)
        r.raise_for_status()
        return {'index': i, 'latency_ms': (time.perf_counter() - t) * 1000, 'status': r.status_code}
    for i in range(10):
        one(i)
    summary = []
    raw = []
    for name, workers in [('sequential', 1), ('parallel_16', 16)]:
        start = time.perf_counter()
        if workers == 1:
            values = [one(i) for i in range(count)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                values = list(ex.map(one, range(count)))
        elapsed = time.perf_counter() - start
        lat = [r['latency_ms'] for r in values]
        row = dict(mode=name, requests=count, workers=workers,
                   p50_ms=float(np.percentile(lat, 50)), p95_ms=float(np.percentile(lat, 95)),
                   elapsed_s=elapsed, requests_per_s=count/elapsed,
                   statuses=dict(Counter(r['status'] for r in values)))
        summary.append(row)
        raw += [dict(mode=name, **v) for v in values]
    logs = ROOT.parent / 'logs'
    logs.mkdir(exist_ok=True)
    (logs / 'latency.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (logs / 'latency_raw.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['mode', 'index', 'latency_ms', 'status'])
        writer.writeheader()
        writer.writerows(raw)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    run(args.url)
