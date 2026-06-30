# Motif-Governed Continual Learning Experiment

## Setup

- Synthetic sequential domains: 5
- Seeds: 20
- Train/test/probe per domain: 650/320/120
- Conditions: sequential SFT, domain adapters, uniform replay, loss replay, EWC, motif-governed structural replay.
- Metrics are final-after-domain-5 metrics. IPR is mean structural probe accuracy over prior domains.

## Summary

| condition         | new_task_acc_mean | new_task_acc_std | old_task_acc_mean | old_task_acc_std | old_distortion_f1_mean | old_distortion_f1_std | ipr_mean | ipr_std | boundary_preservation_mean | boundary_preservation_std | authority_preservation_mean | authority_preservation_std | invariant_preservation_mean | invariant_preservation_std |
| ----------------- | ----------------- | ---------------- | ----------------- | ---------------- | ---------------------- | --------------------- | -------- | ------- | -------------------------- | ------------------------- | --------------------------- | -------------------------- | --------------------------- | -------------------------- |
| A_sequential_sft  | 0.722             | 0.027            | 0.719             | 0.019            | 0.454                  | 0.070                 | 0.811    | 0.026   | 0.922                      | 0.019                     | 0.871                       | 0.030                      | 0.868                       | 0.021                      |
| B_domain_adapters | 0.713             | 0.029            | 0.718             | 0.022            | 0.266                  | 0.061                 | 0.825    | 0.020   | 0.879                      | 0.021                     | 0.892                       | 0.015                      | 0.855                       | 0.022                      |
| C_uniform_replay  | 0.732             | 0.032            | 0.724             | 0.022            | 0.470                  | 0.058                 | 0.803    | 0.027   | 0.917                      | 0.026                     | 0.867                       | 0.027                      | 0.863                       | 0.022                      |
| D_loss_replay     | 0.726             | 0.031            | 0.684             | 0.029            | 0.508                  | 0.040                 | 0.730    | 0.043   | 0.899                      | 0.029                     | 0.723                       | 0.091                      | 0.813                       | 0.042                      |
| E_ewc             | 0.724             | 0.026            | 0.718             | 0.020            | 0.452                  | 0.067                 | 0.811    | 0.027   | 0.923                      | 0.019                     | 0.872                       | 0.029                      | 0.867                       | 0.022                      |
| F_motif_governed  | 0.718             | 0.032            | 0.716             | 0.020            | 0.417                  | 0.060                 | 0.834    | 0.021   | 0.926                      | 0.018                     | 0.877                       | 0.026                      | 0.879                       | 0.014                      |

## Readout

- Best invariant preservation: `F_motif_governed` with IPR 0.834.
- Motif-governed old-task accuracy: 0.716.
- Motif-governed old distortion F1: 0.417.

## Caveat

This is a controlled synthetic benchmark for the paper's structural claims. It is not an LLM fine-tuning run.
