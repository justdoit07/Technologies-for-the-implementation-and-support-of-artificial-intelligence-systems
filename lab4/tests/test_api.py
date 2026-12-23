import unittest
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from app.main import app, REQUESTS, ERRORS


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.features = load_breast_cancer().data[0].tolist()

    def test_metadata_matches_model(self):
        data = self.client.get('/metadata').json()
        self.assertEqual(data['n_features'], 30)
        self.assertEqual(data['variant'], 'v1')

    @patch('app.db.check_connection')
    def test_health(self, check):
        self.assertEqual(self.client.get('/health').status_code, 200)
        check.assert_called_once()

    @patch('app.db.check_connection', side_effect=psycopg.OperationalError())
    def test_health_when_db_down(self, check):
        self.assertEqual(self.client.get('/health').status_code, 503)

    @patch('app.db.save_prediction', return_value=42)
    def test_prediction_saved_and_counted(self, save):
        before = REQUESTS._value.get()
        response = self.client.post('/predict', json={'features': self.features})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['prediction_id'], 42)
        self.assertAlmostEqual(sum(response.json()['proba']), 1, places=5)
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0], self.features)
        self.assertEqual(REQUESTS._value.get(), before + 1)

    @patch('app.db.save_prediction')
    def test_invalid_inputs_never_saved(self, save):
        before = REQUESTS._value.get()
        errors = ERRORS._value.get()
        for data in ({'features': [1, 2]}, {'features': []}, {'features': ['bad']}, {}, {'features': self.features, 'extra': 1}):
            self.assertEqual(self.client.post('/predict', json=data).status_code, 422)
        save.assert_not_called()
        self.assertEqual(REQUESTS._value.get(), before)
        self.assertEqual(ERRORS._value.get(), errors + 5)

    @patch('app.db.save_prediction', side_effect=psycopg.OperationalError())
    def test_storage_failure_is_not_reported_as_success(self, save):
        before = REQUESTS._value.get()
        response = self.client.post('/predict', json={'features': self.features})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(REQUESTS._value.get(), before)

    @patch('app.main.pipeline.predict_proba', side_effect=ValueError('bad model'))
    @patch('app.db.save_prediction')
    def test_inference_failure(self, save, predict):
        self.assertEqual(self.client.post('/predict', json={'features': self.features}).status_code, 500)
        save.assert_not_called()

    def test_metrics_format(self):
        response = self.client.get('/metrics')
        self.assertEqual(response.status_code, 200)
        self.assertIn('ml_latency_seconds_bucket', response.text)
        self.assertIn('text/plain', response.headers['content-type'])

    @patch('app.db.save_feedback', return_value=0)
    def test_feedback_class_zero_and_correction(self, save):
        requests, errors = REQUESTS._value.get(), ERRORS._value.get()
        for label in (0, 0, 1):
            payload = {'prediction_id': 6, 'true_label': label}
            response = self.client.post('/feedback', json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {**payload, 'class_id': 0, 'is_correct': label == 0})
            save.assert_called_with(6, label)
        self.assertEqual((REQUESTS._value.get(), ERRORS._value.get()), (requests, errors))

    @patch('app.db.save_feedback', return_value=1)
    def test_feedback_class_one(self, save):
        response = self.client.post('/feedback', json={'prediction_id': 7, 'true_label': 1})
        self.assertTrue(response.json()['is_correct'])
        save.assert_called_once_with(7, 1)

    @patch('app.db.save_feedback', return_value=None)
    def test_feedback_unknown_prediction(self, save):
        response = self.client.post('/feedback', json={'prediction_id': 999, 'true_label': 1})
        self.assertEqual(response.status_code, 404)

    @patch('app.db.save_feedback')
    def test_feedback_invalid_input(self, save):
        valid = {'prediction_id': 1, 'true_label': 0}
        cases = [{}, {'prediction_id': 1}, {'true_label': 1}, {**valid, 'extra': 1}]
        for key, values in [('prediction_id', (0, -1, 2147483648, '1', 1.5, True)),
                            ('true_label', (-1, 2, '0', 0.5, True, None))]:
            cases.extend({**valid, key: v} for v in values)
        for payload in cases:
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post('/feedback', json=payload).status_code, 422)
        save.assert_not_called()

    @patch('app.db.save_feedback', side_effect=psycopg.OperationalError())
    def test_feedback_database_failure(self, save):
        response = self.client.post('/feedback', json={'prediction_id': 6, 'true_label': 0})
        self.assertEqual(response.status_code, 503)


if __name__ == '__main__':
    unittest.main(verbosity=2)
