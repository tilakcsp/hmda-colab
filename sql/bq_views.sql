-- BigQuery SQL views for Looker Studio (Phase 3, T6)
-- Dataset: example-project.hmda_audit

-- Page 1: Cohort funnel & data quality
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_cohort_funnel` AS
SELECT
  source_year,
  step,
  rows_in,
  rows_out,
  rows_excluded,
  SAFE_DIVIDE(rows_out, rows_in) AS retention_rate
FROM `example-project.hmda_audit.audit_filter_log`
WHERE group_type = 'all';

-- Page 2: Descriptive approval rates & gaps by group and year
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_disparity_by_group_year` AS
SELECT
  dimension,
  `group`,
  year,
  n,
  approval_rate,
  gap,
  gap_ci_low,
  gap_ci_high,
  air,
  size_flag,
  reference_group
FROM `example-project.hmda_audit.disparity_descriptive`;

-- Page 3: Adjusted logistic regression odds ratios (M0, M1, M2)
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_adjusted_group_or` AS
SELECT
  variant,
  model_spec,
  dimension,
  term AS group_name,
  reference_group,
  odds_ratio,
  or_ci_low,
  or_ci_high,
  p_value,
  n_group,
  n_reference
FROM `example-project.hmda_audit.adjusted_results`
WHERE term_type = 'group';

-- Page 4: Model fairness scorecard (baseline)
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_fairness_scorecard` AS
SELECT
  model,
  dimension,
  `group`,
  reference_group,
  n,
  selection_rate,
  base_rate,
  tpr,
  fnr,
  fpr,
  precision,
  dp_gap,
  eo_gap,
  false_denial_gap,
  air,
  size_flag
FROM `example-project.hmda_audit.fairness_scorecard_baseline`;

-- Page 5: Mitigation trade-offs
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_mitigation_tradeoffs` AS
SELECT *
FROM `example-project.hmda_audit.mitigation_comparison`;

-- Page 6: Scaling & cost summary
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_scaling_summary` AS
SELECT
  run_label,
  workers,
  target_rows,
  AVG(n_total) AS avg_rows,
  AVG(t_read_s) AS avg_read_s,
  AVG(t_features_s) AS avg_features_s,
  AVG(t_train_s) AS avg_train_s,
  AVG(t_eval_s) AS avg_eval_s,
  AVG(t_total_s) AS avg_total_s,
  AVG(auc) AS avg_auc,
  COUNT(*) AS repeats
FROM `example-project.hmda_audit.scaling_results`
GROUP BY run_label, workers, target_rows;

-- Page 7: Monitoring flags
CREATE OR REPLACE VIEW `example-project.hmda_audit.v_monitoring_alerts` AS
SELECT
  batch_id,
  model,
  dimension,
  `group`,
  n,
  selection_rate,
  fnr,
  dp_gap,
  false_denial_gap,
  air,
  alert_flag,
  alert_reason,
  scored_at_utc
FROM `example-project.hmda_audit.monitoring_metrics`;
