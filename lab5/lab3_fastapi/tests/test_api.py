import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.model import ROOT


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def example():
    return json.loads((ROOT / 'examples/single.json').read_text(encoding='utf-8'))


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200 and r.json()['status'] == 'ok'


def test_ready(client):
    assert client.get('/ready').json() == {'ready': True, 'model_version': '1.0.0'}


def test_metadata(client):
    m = client.get('/metadata').json()
    assert m['n_features'] == len(m['feature_names']) == 30
    assert m['classes'] == [0, 1]


def test_predict_probabilities(client):
    r = client.post('/predict', json=example())
    assert r.status_code == 200
    d = r.json()
    assert len(d['proba']) == 2 and all(0 <= p <= 1 for p in d['proba'])
    assert sum(d['proba']) == pytest.approx(1.0)
    assert d['class_id'] == int(np.argmax(d['proba']))
    assert d['model_version'] == client.get('/metadata').json()['version']


def test_batch_shape_and_consistency(client):
    e = example()
    one = client.post('/predict', json=e).json()
    r = client.post('/predict/batch', json={'instances': [e['features']] * 2})
    assert r.status_code == 200
    results = r.json()['results']
    assert len(results) == 2
    for result in results:
        assert result['class_id'] == one['class_id']
        assert result['task'] == one['task']
        assert result['model_version'] == one['model_version']
        assert result['proba'] == pytest.approx(one['proba'], abs=1e-12)
    assert r.json()['model_version'] == one['model_version']


@pytest.mark.parametrize('payload', [{}, {'features': []}, {'features': [1]},
                                    {'features': ['abc'] * 30}, {'features': [None] * 30}])
def test_invalid_single(client, payload):
    assert client.post('/predict', json=payload).status_code == 422


@pytest.mark.parametrize('payload', [{'instances': []}, {'instances': [[]]},
                                    {'instances': [[0] * 30, [1]]}])
def test_invalid_batch(client, payload):
    assert client.post('/predict/batch', json=payload).status_code == 422


@pytest.mark.parametrize('route,raw', [('/predict', '{"features": [NaN]}'),
                                    ('/predict/batch', '{"instances": [[Infinity]]}')])
def test_nonfinite(client, route, raw):
    r = client.post(route, content=raw, headers={'content-type': 'application/json'})
    assert r.status_code == 422
    assert r.json()['detail']


def test_not_ready(client):
    svc = app.state.service
    app.state.service = None
    try:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 503
        assert client.post('/predict', json=example()).status_code == 503
    finally:
        app.state.service = svc


def test_prediction_matches_artifact(client):
    e = example()
    direct = app.state.service.pipeline.predict_proba([e['features']])[0]
    assert client.post('/predict', json=e).json()['proba'] == pytest.approx(direct)
