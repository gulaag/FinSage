-- Per-question results of databricks/genie/eval_genie.py: one row per (run_id, question_id).
-- The harness MERGEs on that key, so re-persisting a run is idempotent. Scorer columns are
-- NULL when the scorer does not apply to the question's category (SKIP).

CREATE TABLE IF NOT EXISTS main.finsage_gold.genie_eval_results (
  run_id                STRING    NOT NULL COMMENT 'Evaluation run identifier',
  run_ts                TIMESTAMP NOT NULL COMMENT 'Run start time (UTC)',
  space_id              STRING    NOT NULL COMMENT 'Genie space evaluated',
  question_id           STRING    NOT NULL COMMENT 'Ground-truth question id (suffix -ja for Japanese phrasings)',
  source_dataset        STRING    COMMENT 'ground_truth_v2.json or ground_test.json',
  category              STRING    COMMENT 'annual_metric, quarterly_metric, derived_ratio, comparison, filing_metadata, narrative, refusal',
  language              STRING    COMMENT 'en or ja',
  known_data_issue      STRING    COMMENT 'Set when the gold data is known to disagree with SEC for this question',
  question              STRING,
  expected              STRING    COMMENT 'Ground-truth expected answer',
  answer                STRING    COMMENT 'Genie final answer (markdown)',
  steps_json            STRING    COMMENT 'Genie steps: title, SQL, asset, status, row count, cited chunk ids',
  assets_used           ARRAY<STRING> COMMENT 'Governed assets the steps queried',
  answer_correct        BOOLEAN   COMMENT 'Category-specific correctness (value, date, refusal or judged narrative)',
  numerical_tolerance   BOOLEAN   COMMENT 'src/evaluation/scorers.py numerical_tolerance',
  derived_metric_match  BOOLEAN   COMMENT 'src/evaluation/scorers.py derived_metric_match (sign- and rounding-aware adaptation)',
  refusal_correctness   BOOLEAN   COMMENT 'src/evaluation/scorers.py refusal_correctness (+ Japanese refusal phrases)',
  grounding_ok          BOOLEAN   COMMENT 'src/evaluation/scorers.py retrieval_grounded_when_used on Genie steps',
  routing_ok            BOOLEAN   COMMENT 'Genie queried the expected governed asset (metric view, search_filings, registry)',
  steps_ok              BOOLEAN   COMMENT 'No Genie step failed and the stream ended without error',
  citation_ok           BOOLEAN   COMMENT 'Answer carries a [TICKER | FY#### | ...] citation for the right company and year',
  lineage_ok            BOOLEAN   COMMENT 'search_filings returned paragraphs that resolve to chunk_id + SEC filing for the right company',
  quote_ok              BOOLEAN   COMMENT 'Every quoted sentence in the answer appears verbatim in a returned paragraph',
  judge_ok              BOOLEAN   COMMENT 'LLM judge: narrative answer conveys the reference facts without contradiction',
  overall_pass          BOOLEAN   COMMENT 'answer_correct AND every applicable trust check',
  scorer_details        STRING    COMMENT 'JSON: rationale per scorer',
  latency_s             DOUBLE    COMMENT 'Wall time of the Genie answer, seconds',
  attempts              INT       COMMENT 'Genie calls made (retries on transient errors)',
  conversation_id       STRING,
  error                 STRING
)
USING DELTA
COMMENT 'FinSage Genie accuracy evaluation: per-question results of databricks/genie/eval_genie.py'
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
