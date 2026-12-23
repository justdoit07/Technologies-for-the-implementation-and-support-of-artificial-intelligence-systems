-- Limit the denominator to predictions with known ground truth.
SELECT count(*) AS labelled,
       count(*) FILTER (WHERE (output->>'class_id')::int = true_label) AS correct,
       round(100 * avg(((output->>'class_id')::int = true_label)::int), 2) AS accuracy_pct
FROM predictions
WHERE true_label IS NOT NULL;
