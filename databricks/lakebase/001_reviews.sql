-- FinSage analyst review workflow (Lakebase Postgres, database `finsage`).
-- Idempotent: safe to re-run. Applied by databricks/lakebase/provision.py.
--
-- analyst.reviews        current verdict per answer (one row per Genie conversation + question)
-- analyst.review_events  append-only audit trail: every save of a verdict, never updated

CREATE SCHEMA IF NOT EXISTS analyst;

CREATE TABLE IF NOT EXISTS analyst.reviews (
    id                    uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at            timestamptz NOT NULL DEFAULT now(),
    updated_at            timestamptz NOT NULL DEFAULT now(),
    reviewer              text        NOT NULL DEFAULT 'analyst',
    question              text        NOT NULL,
    question_hash         text        NOT NULL,
    answer_excerpt        text        NOT NULL DEFAULT '',
    status                text        NOT NULL CHECK (status IN ('確認済み', '要フォロー')),
    note                  text        NOT NULL DEFAULT '',
    tickers               text[]      NOT NULL DEFAULT '{}',
    fiscal_years          int[]       NOT NULL DEFAULT '{}',
    cited_chunk_ids       text[]      NOT NULL DEFAULT '{}',
    cited_filing_ids      text[]      NOT NULL DEFAULT '{}',
    sec_urls              text[]      NOT NULL DEFAULT '{}',
    genie_conversation_id text        NOT NULL,
    genie_space_id        text        NOT NULL DEFAULT '',
    revision              int         NOT NULL DEFAULT 1,
    CONSTRAINT reviews_answer_key UNIQUE (genie_conversation_id, question_hash)
);

CREATE INDEX IF NOT EXISTS reviews_status_updated_idx ON analyst.reviews (status, updated_at DESC);
CREATE INDEX IF NOT EXISTS reviews_updated_idx ON analyst.reviews (updated_at DESC);
CREATE INDEX IF NOT EXISTS reviews_tickers_gin ON analyst.reviews USING gin (tickers);

CREATE TABLE IF NOT EXISTS analyst.review_events (
    event_id    bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    review_id   uuid        NOT NULL REFERENCES analyst.reviews (id),
    created_at  timestamptz NOT NULL DEFAULT now(),
    reviewer    text        NOT NULL,
    status      text        NOT NULL,
    note        text        NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS review_events_review_idx ON analyst.review_events (review_id, created_at DESC);

-- Lakebase Change Data Feed (schema `analyst` -> Unity Catalog) needs full before/after row images.
ALTER TABLE analyst.reviews REPLICA IDENTITY FULL;
ALTER TABLE analyst.review_events REPLICA IDENTITY FULL;

COMMENT ON TABLE analyst.reviews IS
    'Analyst verdicts on FinSage Genie answers. Natural key: Genie conversation id + sha256 of the normalized question.';
COMMENT ON COLUMN analyst.reviews.status IS '確認済み = verified against the cited filings, 要フォロー = needs follow-up';
COMMENT ON TABLE analyst.review_events IS 'Append-only history of every review save (who, when, which verdict).';
