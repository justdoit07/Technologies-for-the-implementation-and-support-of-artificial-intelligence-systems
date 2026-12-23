CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    input JSONB NOT NULL,
    output JSONB NOT NULL
);

-- A prediction remains unlabelled until the actual outcome is known.
-- The same script upgrades a database created by the original lab.
ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS true_label SMALLINT CHECK (true_label IN (0, 1)),
    ADD COLUMN IF NOT EXISTS feedback_at TIMESTAMPTZ;
