"""Standard-library end-to-end checks; run from any host with Docker available."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'local-results'
CHECKS = []


def docker(*args):
    result = subprocess.run(['docker', *args], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=240)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout.strip()


def request(url, data=None, expected=200, auth=False):
    headers = {'Content-Type': 'application/json'}
    if auth:
        credentials = base64.b64encode(auth.encode('utf-8')).decode('ascii')
        headers['Authorization'] = 'Basic ' + credentials
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            code, body = response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        code, body = error.code, error.read().decode()
    assert code == expected, (url, code, body)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return body


def check(name, detail):
    CHECKS.append({'check': name, 'status': 'PASS', 'detail': detail})
    print('PASS:', name, json.dumps(detail, ensure_ascii=False), flush=True)


def sql(query):
    return docker('compose', 'exec', '-T', 'db', 'psql', '-U', 'ml', '-d', 'ml', '-At', '-c', query)


def wait_ready():
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        try:
            return request('http://localhost:8001/health')
        except (OSError, AssertionError):
            time.sleep(2)
    raise TimeoutError('API did not become ready')


def prom(expression):
    query = urllib.parse.urlencode({'query': expression})
    return request('http://localhost:9090/api/v1/query?' + query)['data']['result']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--restart', action='store_true')
    parser.add_argument('--outage', action='store_true')
    args = parser.parse_args()
    config = json.loads(docker('compose', 'config', '--format', 'json'))
    grafana = config['services']['grafana']['environment']
    login = grafana['GF_SECURITY_ADMIN_USER'] + ':' + grafana['GF_SECURITY_ADMIN_PASSWORD']
    EVIDENCE.mkdir(exist_ok=True)
    check('health', wait_ready())
    status = docker('compose', 'ps')
    (EVIDENCE / 'compose-ps.txt').write_text(status, encoding='utf-8')
    check('compose services', status)
    metadata = request('http://localhost:8001/metadata')
    assert metadata['n_features'] == 30 and metadata['variant'] == 'v1'
    check('model metadata', metadata)
    payload = json.loads((ROOT / 'example_input.json').read_text())
    before = int(sql('SELECT count(*) FROM predictions'))
    predictions = [request('http://localhost:8001/predict', payload) for _ in range(5)]
    for prediction in predictions:
        assert prediction['class_id'] in (0, 1)
        assert abs(sum(prediction['proba']) - 1) < 0.00001
    (EVIDENCE / 'prediction.json').write_text(json.dumps(predictions[0], indent=2), encoding='utf-8')
    after = int(sql('SELECT count(*) FROM predictions'))
    assert after == before + 5, (before, after)
    stored = json.loads(sql(f"SELECT json_build_object('input', input, 'output', output) FROM predictions WHERE id={predictions[0]['prediction_id']}"))
    assert stored['input'] == payload['features']
    assert stored['output']['class_id'] == predictions[0]['class_id']
    assert stored['output']['proba'] == predictions[0]['proba']
    check('five predictions persisted as JSONB', {'before': before, 'after': after, 'example': predictions[0]})
    rows = docker('compose', 'exec', '-T', 'db', 'psql', '-U', 'ml', '-d', 'ml', '-x', '-c',
                  'SELECT id, created_at, input, output FROM predictions ORDER BY id DESC LIMIT 5')
    (EVIDENCE / 'predictions.txt').write_text(rows, encoding='utf-8')
    # Give Prometheus time to scrape a baseline before generating validation errors.
    time.sleep(6)
    request('http://localhost:8001/predict', {'features': [1, 2]}, expected=422)
    request('http://localhost:8001/predict', {'features': []}, expected=422)
    assert int(sql('SELECT count(*) FROM predictions')) == after
    check('invalid requests return 422 and create no rows', {'row_count': after})
    metrics = request('http://localhost:8001/metrics')
    assert 'ml_requests_total' in metrics and 'ml_latency_seconds_bucket' in metrics
    (EVIDENCE / 'metrics.txt').write_text(metrics, encoding='utf-8')
    check('metrics exposed', ['ml_requests_total', 'ml_errors_total', 'ml_latency_seconds_bucket'])
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        targets = request('http://localhost:9090/api/v1/targets')['data']['activeTargets']
        if targets and all(t['health'] == 'up' for t in targets):
            break
        time.sleep(2)
    else:
        raise AssertionError('Prometheus target is not UP')
    check('Prometheus target UP', [{'url': t['scrapeUrl'], 'health': t['health']} for t in targets])
    time.sleep(6)
    queries = {}
    for expression in ['ml_requests_total', 'rate(ml_requests_total[1m])', 'histogram_quantile(0.95, rate(ml_latency_seconds_bucket[5m]))']:
        result = prom(expression)
        assert result and result[0]['value'][1] not in ('NaN', '+Inf', '-Inf'), (expression, result)
        queries[expression] = result
    check('three PromQL queries', queries)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        alerts = request('http://localhost:9090/api/v1/alerts')['data']['alerts']
        if any(a['labels']['alertname'] == 'MlPredictionErrors' and a['state'] == 'firing' for a in alerts):
            break
        time.sleep(2)
    else:
        raise AssertionError(('Error alert did not fire', alerts))
    check('error alert firing', alerts)
    dns = docker('compose', 'exec', '-T', 'ml-api', 'python', '-c',
                 "import socket,json; print(json.dumps({h:socket.gethostbyname(h) for h in ['db','prometheus','grafana']}))")
    network = json.loads(docker('network', 'inspect', config['networks']['ml_net']['name']))[0]
    assert len(network['Containers']) == 4
    check('Compose DNS and bridge network', {'dns': json.loads(dns), 'containers': len(network['Containers'])})
    (EVIDENCE / 'network.json').write_text(json.dumps(network, ensure_ascii=False, indent=2), encoding='utf-8')
    volume = json.loads(docker('volume', 'inspect', config['volumes']['pgdata']['name']))[0]
    check('persistent database volume', {'name': volume['Name'], 'driver': volume['Driver']})
    assert request('http://localhost:3001/api/health')['database'] == 'ok'
    dashboard = request('http://localhost:3001/api/dashboards/uid/ml-api-lab4', auth=login)
    assert dashboard['dashboard']['panels'][0]['targets'][0]['expr'] == 'rate(ml_requests_total[1m])'
    datasource = request('http://localhost:3001/api/datasources/uid/prometheus/health', auth=login)
    assert datasource['status'] == 'OK', datasource
    check('Grafana dashboard and datasource', {'dashboard': dashboard['dashboard']['title'], 'datasource': datasource})
    if args.outage:
        before_outage = int(sql('SELECT count(*) FROM predictions'))
        try:
            docker('compose', 'stop', 'db')
            request('http://localhost:8001/predict', payload, expected=503)
            request('http://localhost:8001/health', expected=503)
        finally:
            docker('compose', 'start', 'db')
        wait_ready()
        assert int(sql('SELECT count(*) FROM predictions')) == before_outage
        check('database outage returns 503 and recovers', {'rows': before_outage})
    if args.restart:
        snapshot_before = sql('SELECT count(*), coalesce(max(id), 0), md5(coalesce(string_agg(row_to_json(p)::text, \'\' ORDER BY id), \'\')) FROM predictions p')
        docker('compose', 'down')
        docker('compose', 'up', '-d', '--wait', '--wait-timeout', '120')
        wait_ready()
        snapshot_after = sql('SELECT count(*), coalesce(max(id), 0), md5(coalesce(string_agg(row_to_json(p)::text, \'\' ORDER BY id), \'\')) FROM predictions p')
        assert snapshot_before == snapshot_after, (snapshot_before, snapshot_after)
        check('data survives down and up', {'before': snapshot_before, 'after': snapshot_after})
        (EVIDENCE / 'persistence.txt').write_text('Before: ' + snapshot_before + '\nAfter:  ' + snapshot_after + '\nMATCH\n', encoding='utf-8')
    (EVIDENCE / 'checks.json').write_text(json.dumps(CHECKS, ensure_ascii=False, indent=2), encoding='utf-8')
    (EVIDENCE / 'compose-ps-final.txt').write_text(docker('compose', 'ps'), encoding='utf-8')
    print(f'Completed {len(CHECKS)} end-to-end checks.', flush=True)


if __name__ == '__main__':
    main()
