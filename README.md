# Continual Motifs

Synthetic validation harnesses for motif-governed continual learning and Atlas Algebra derivation checks.

## Contents

- `experiments/motif_governed_continual_learning.py`: runs a five-domain sequential continual-learning benchmark comparing sequential SFT, adapters, uniform replay, loss replay, EWC, and motif-governed replay.
- `experiments/validate_atlas_algebra_results.py`: validates five Atlas Algebra derivations in a controlled synthetic operator algebra.
- `results/`: committed result summaries and reports from the latest runs.

## Reproduce

```sh
python3 experiments/motif_governed_continual_learning.py --seeds 20
python3 experiments/validate_atlas_algebra_results.py --trials 1000
```

The experiments use `numpy`, `pandas`, `scikit-learn`, and `torch`.

## Caveat

These are controlled synthetic benchmarks. They validate internal consistency and measurable consequences of the framework assumptions; they are not LLM fine-tuning runs or claims of real-world performance.

