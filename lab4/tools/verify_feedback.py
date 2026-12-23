"""Exercise /feedback in the ml-api container on the V1 test split.

Each run creates one prediction per test row. Only the current run is scored.
"""
import argparse
import time
import json
import os
from pathlib import Path

import httpx
import psycopg
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=0.0, help="seconds between examples for the Grafana demonstration")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval must be non-negative")
    x, y = load_breast_cancer(return_X_y=True)
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    query = Path(__file__).with_name("feedback_quality.sql").read_text(encoding="utf-8")
    query = query.strip().removesuffix(";") + " AND id = ANY(%s)"
    ids, correct = [], 0
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as api, \
            psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        def score():
            return db.execute(query, (ids,)).fetchone()

        for i, (values, target) in enumerate(zip(x_test, y_test)):
            if i and args.interval:
                time.sleep(args.interval)
            features = [round(float(v), 4) for v in values]
            prediction = api.post("/predict", json={"features": features}).raise_for_status().json()
            pid = prediction["prediction_id"]
            ids.append(pid)
            payload = {"prediction_id": pid, "true_label": int(target)}
            if i == 0:
                assert score() == (0, 0, None)
            elif i == 1:
                assert score()[0] == 1
                print("PASS unlabelled row excluded from accuracy")
            response = api.post("/feedback", json=payload).raise_for_status().json()
            matches = prediction["class_id"] == int(target)
            assert response == {**payload, "class_id": prediction["class_id"], "is_correct": matches}
            correct += int(matches)
            if i == 0:
                print("First input:", json.dumps(features))
                print("POST /predict 200", json.dumps(prediction))
                print("POST /feedback", json.dumps(payload))
                print("HTTP 200", json.dumps(response))
                lookup = """SELECT input, output, true_label, feedback_at FROM predictions WHERE id=%s"""
                row = db.execute(lookup, (pid,)).fetchone()
                assert row[0] == features and row[1]["class_id"] == prediction["class_id"]
                assert row[1]["proba"] == prediction["proba"]
                assert row[2] == int(target) and row[3] is not None
                assert api.post("/feedback", json=payload).raise_for_status().json() == response
                assert db.execute(lookup, (pid,)).fetchone() == row
                print("PASS repeat: unchanged label, timestamp and prediction", row[3].isoformat())
                missing = db.execute("SELECT max(id) + 1 FROM predictions").fetchone()[0]
                for bad, status in [({**payload, "prediction_id": missing}, 404),
                                    ({**payload, "true_label": 2}, 422)]:
                    check = api.post("/feedback", json=bad)
                    assert check.status_code == status, check.text
                    print("POST /feedback", json.dumps(bad), "HTTP", check.status_code)
                assert db.execute(lookup, (pid,)).fetchone() == row
                assert score()[0] == 1

        rows = db.execute(
            """SELECT id, true_label, (output->>'class_id')::int, feedback_at IS NOT NULL
               FROM predictions WHERE id = ANY(%s) ORDER BY id""", (ids,)
        ).fetchall()
        assert [r[0] for r in rows] == ids
        assert [r[1] for r in rows] == y_test.tolist() and all(r[3] for r in rows)
        labelled, hits, accuracy_pct = score()
        assert labelled == len(x_test) and hits == correct
        assert float(accuracy_pct) == round(100 * hits / labelled, 2)
        print("PASS SQL", json.dumps({"first_id": ids[0], "last_id": ids[-1],
              "labelled": labelled, "correct": hits, "errors": labelled - hits,
              "accuracy_pct": float(accuracy_pct)}))


if __name__ == "__main__":
    main()
