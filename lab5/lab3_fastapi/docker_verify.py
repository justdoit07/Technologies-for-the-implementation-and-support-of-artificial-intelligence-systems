"""Сборка и проверка Docker из обычного терминала. Только стандартная библиотека."""
import json
import math
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib import request, error

PROJECT = Path(__file__).resolve().parent
LOGS = PROJECT.parent / 'logs'
BASE_URL = 'http://127.0.0.1:8001'
IMAGE = 'mlp-fastapi:1.0.0'


def command(args, filename, timeout=900):
    print('>', subprocess.list2cmdline(args), flush=True)
    result = subprocess.run(args, cwd=PROJECT, capture_output=True, encoding='utf-8', errors='replace', timeout=timeout)
    text = result.stdout + result.stderr
    (LOGS / filename).write_text(text, encoding='utf-8')
    print(text, flush=True)
    if result.returncode:
        raise RuntimeError(f'{args[0]} exited with code {result.returncode}; see {filename}')
    return result.stdout.strip()


def call(route, payload=None):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = request.Request(BASE_URL + route, data=data, headers={'Content-Type': 'application/json'})
    try:
        with request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except error.HTTPError as r:
        return r.code, json.loads(r.read())


def main():
    LOGS.mkdir(exist_ok=True)
    summary = {'success': False, 'started_utc': datetime.now(timezone.utc).isoformat(), 'image': IMAGE, 'base_url': BASE_URL}
    cid = None
    try:
        if not shutil.which('docker'):
            raise RuntimeError('docker executable was not found')
        summary['docker_version'] = json.loads(command(['docker', 'version', '--format', '{{json .}}'], 'docker_version.json', 30))
        command(['docker', 'build', '--progress=plain', '-t', IMAGE, '.'], 'docker_build.log')
        summary['image_id'] = command(['docker', 'image', 'inspect', IMAGE, '--format', '{{.Id}}'], 'docker_image_id.txt', 30)
        cname = 'lab5-check-' + uuid.uuid4().hex[:8]
        cid = command(['docker', 'run', '-d', '--rm', '--name', cname, '-p', '127.0.0.1:8001:8000', IMAGE], 'docker_container_id.txt', 30)
        summary['container_id'] = cid
        for _ in range(120):
            try:
                if call('/ready')[0] == 200:
                    break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError('Container readiness timeout')
        single = json.loads((PROJECT / 'examples/single.json').read_text(encoding='utf-8'))
        batch = json.loads((PROJECT / 'examples/batch.json').read_text(encoding='utf-8'))
        checks = []
        for route, payload, expected in [('/health', None, 200), ('/ready', None, 200), ('/metadata', None, 200),
                                          ('/predict', single, 200), ('/predict/batch', batch, 200),
                                          ('/predict', {'features': [1.0]}, 422)]:
            status, body = call(route, payload)
            row = {'method': 'GET' if payload is None else 'POST', 'route': route, 'status': status, 'body': body}
            checks.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            assert status == expected, row
        assert checks[0]['body']['status'] == 'ok'
        assert checks[1]['body']['ready'] is True
        assert checks[2]['body']['n_features'] == 30
        for item in [checks[3]['body'], *checks[4]['body']['results']]:
            assert item['model_version'] == '1.0.0'
            assert len(item['proba']) == 2
            assert all(math.isfinite(p) and 0 <= p <= 1 for p in item['proba'])
            assert math.isclose(sum(item['proba']), 1.0, abs_tol=1e-8)
        assert len(checks[4]['body']['results']) == 2
        assert checks[3]['body']['class_id'] == checks[4]['body']['results'][0]['class_id']
        summary['checks'] = checks
        (LOGS / 'docker_http_results.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
        curl = shutil.which('curl.exe') or shutil.which('curl')
        if not curl:
            raise RuntimeError('curl executable was not found')
        curl_rows = []
        for route, example in [('/health', None), ('/ready', None), ('/metadata', None),
                               ('/predict', 'single'), ('/predict/batch', 'batch'), ('/predict', 'bad')]:
            args = [curl, '-sS', '-i', '--max-time', '20', BASE_URL + route]
            if example:
                args += ['-X', 'POST', '-H', 'Content-Type: application/json', '--data-binary', f'@examples/{example}.json']
            result = subprocess.run(args, cwd=PROJECT, capture_output=True, encoding='utf-8', errors='replace', timeout=30)
            if result.returncode:
                raise RuntimeError(result.stderr)
            curl_rows.append(subprocess.list2cmdline(args) + '\n' + result.stdout)
        (LOGS / 'docker_curl_requests.log').write_text('\n\n'.join(curl_rows), encoding='utf-8')
        for _ in range(60):
            health = json.loads(command(['docker', 'inspect', cid, '--format', '{{json .State.Health}}'], 'docker_healthcheck.json', 20))
            if health and health['Status'] == 'healthy':
                break
            time.sleep(1)
        else:
            raise RuntimeError('Docker HEALTHCHECK did not become healthy')
        summary['healthcheck'] = health['Status']
        summary['runtime'] = command(['docker', 'exec', cid, 'python', '-c',
                                      'import platform,sklearn,numpy; print(platform.python_version(),sklearn.__version__,numpy.__version__)'], 'docker_runtime.txt', 30)
        summary['success'] = True
    except Exception as exc:
        summary['error'] = str(exc)
        print('ERROR:', exc, flush=True)
    finally:
        if cid:
            try:
                command(['docker', 'logs', cid], 'docker_run.log', 30)
            except Exception as exc:
                summary['logs_error'] = str(exc)
            try:
                command(['docker', 'stop', cid], 'docker_stop.log', 30)
                summary['container_stopped'] = True
            except Exception as exc:
                summary['stop_error'] = str(exc)
        summary['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (LOGS / 'docker_verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
