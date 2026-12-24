import os
from pathlib import Path
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ModelService:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get('MODEL_PATH', ROOT / 'model/model.joblib'))
        self.bundle = joblib.load(self.path)
        self.pipeline = self.bundle['pipeline']
        self.task = self.bundle['task']
        self.n_features = len(self.bundle['feature_names'])
        self.version = self.bundle['version']

    def _matrix(self, instances):
        for i, row in enumerate(instances):
            if len(row) != self.n_features:
                raise ValueError(f'instances[{i}]: expected {self.n_features} features, got {len(row)}')
        x = np.asarray(instances, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('All features must be finite')
        return x

    def predict_batch(self, instances):
        x = self._matrix(instances)
        if self.task == 'classification':
            probs = self.pipeline.predict_proba(x)
            classes = self.pipeline.classes_
            return [{'class_id': int(classes[p.argmax()]),
                     'proba': [float(v) for v in p]} for p in probs]
        return [{'prediction': float(v)} for v in self.pipeline.predict(x)]

    def predict_one(self, features):
        return self.predict_batch([features])[0]

    def metadata(self):
        return {'model': 'MLP', 'task': self.task, 'n_features': self.n_features,
                'feature_names': self.bundle['feature_names'],
                'classes': self.bundle.get('classes'),
                'target_names': self.bundle.get('target_names'),
                'variant': self.bundle['variant'], 'version': self.version,
                'model_version': self.version}
