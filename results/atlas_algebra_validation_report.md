# Atlas Algebra Derivation Validation

## Scope

This validates internal coherence and controlled synthetic consequences. It does not validate literature novelty, real-world usefulness, or LLM performance.

## Results

| result | status | metric | value | threshold | interpretation |
| --- | --- | --- | ---: | ---: | --- |
| R1_lambda_as_preservation_penalty | pass | monotone_score | 1.000 | 0.950 | selected preservation rises as lambda increases; improvement=0.308; monotonic violations=0 |
| R6_diagnosis_as_inverse_creation | pass | operator_recovery_accuracy | 0.996 | 0.900 | Bayesian inverse recovers generating operator; chance=0.125 |
| R7_rhetoric_as_inverse_persuasive_generation | pass | trace_enriched_chain_recovery | 1.000 | 0.700 | trace-enriched ML recovers chains; endpoint-only recovery=0.233 |
| R15_governance_reduces_plan_entropy_more_than_token_entropy | pass | entropy_drop_gap_bits | 1.405 | 0.800 | H_plan drop=1.641 bits; H_token drop=0.235 bits |
| R5_synergy_as_chain_value_minus_additive_value | pass | separation_score | 0.990 | 0.725 | neutral near-zero rate=0.999; positive interaction detection rate=0.098 |

## Validation Notes

- Result 1 is a standard exact-penalty/Lagrangian-style formulation once preservation and value functions are defined.
- Result 6 follows from Bayes' rule if the creative operator is treated as a generative model.
- Result 7 is Result 6 lifted from a single operator to an operator sequence; computational tractability depends on search/pruning.
- Result 15 is empirically testable only after defining a plan extractor Z and a token/text entropy proxy Y.
- Result 5 is a definition of interaction surplus; it becomes substantive only when V and A are independently specified.
