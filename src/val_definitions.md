# Validation Tests

All tests live in `src/validation_automl.py`. Run from the repo root:

```
python3 src/validation_automl.py
```

Each check prints `[PASS]` or `[FAIL]`. Flags at the top of the file control the slower sections: `RUN_REAL` (retrains the real model) and `RUN_ABLATIONS` (synthetic landscape, cheap).

Most tests use a **synthetic landscape** with a known optimum (tanh at B=256, F1 = 0.92), so correctness can be separated from the noise and cost of real training.

## Genetic Algorithm Edge Cases

| ID | What it tests | How it validates |
|----|---------------|------------------|
| E1a | Only activation code `11` is invalid | Enumerates all 64 x 4 bit patterns and checks `_is_valid` is False exactly when the activation code is 3 |
| E1b | Encoding covers the search space | The 192 valid patterns decode to 192 distinct configs, with integer batch sizes (multiples of 16) in [16, 1024] |
| E2a | Repair is valid and non-destructive | 3000 repaired chromosomes are valid, keep their batch-size bits, and the input is not modified |
| E2b | Repair is unbiased | Activation frequencies after repair are within 0.04 of 1/3 each |
| E3a | Age-based selection binds | No individual exceeds `max_age`, and `max_age` is actually reached |
| E3b | Population turns over gradually | Mean age is above 0 from generation 1 onward |
| E3c | Regression test for the full-replacement bug | `n_offspring = pop_size` gives mean age 0 in every generation |
| E4a | Cache works | The fitness function is never called twice for the same config, and logged `n_evals` equals real calls |
| E5a | Degenerate fitness | With all-zero fitness (every run diverged), roulette stays finite and the GA completes |

## Bayesian Optimization Edge Cases

| ID | What it tests | How it validates |
|----|---------------|------------------|
| B1a | Search space is fully reachable | All 192 configs are reachable from the continuous BO inputs via `decode_bo` |
| B1b | Bounds decode correctly | `(16, 0)` gives `(16, relu)` and `(1024, 2.999)` gives `(1024, tanh)` |
| B1c | Out-of-range inputs are clipped | `(5, -1)` and `(5000, 7)` decode to the extreme configs instead of wrapping or raising (this check caught a negative-index bug) |
| B2a | Cache and budget | Each config is trained at most once, and the count matches `n_unique_trainings` |
| B2b | Probe count | Number of probes equals `init_points + n_iter` |

## Validation Tests (Synthetic Landscape)

| ID | What it tests | How it validates |
|----|---------------|------------------|
| V1a | GA beats random search | Mean best fitness of the GA is at least that of random search given the same number of trainings (10 seeds) |
| V1b | GA accuracy | GA mean best is within 0.005 of the true optimum |
| V1c | BO beats random search | Same comparison as V1a for BO |
| V1d | BO accuracy | BO mean best is within 0.005 of the true optimum |
| V2a | Test can fail (GA) | With the objective inverted (`1 - fitness`), the returned config is at least 0.02 worse in true fitness |
| V2b | Test can fail (BO) | Same inverted-objective check for BO |

## Real-Model Tests

| ID | What it tests | How it validates |
|----|---------------|------------------|
| V3a | Seed noise is small | Std of validation F1 over 5 seeds for three configs is below 0.02 |
| V3b | Fitness is well-formed | F1 is finite and in [0, 1] across a coarse sweep (5 batch sizes x 3 activations) |
| V3c | Fitness measures convergence, not speed | Fewer than half of the runs hit the epoch cap |
| V3d | Divergence is handled | An absurd learning rate (1e6) does not crash the fitness function |

The sweep also saves `figures/v3_coarse_landscape.png` (validation F1 vs. batch size per activation).

## Ablations (Synthetic Landscape, 10 Seeds)

| Ablation | Question | Output |
|----------|----------|--------|
| `n_offspring` in {1, 3, 5, 10} | Does the age fix change solution quality or cost? | Table of mean age, best found, and unique trainings, plus `figures/a1_offspring.png` |
| Noise std in {0, 0.01, 0.03} | How do GA and BO cope with a noisy fitness? | Table of the true F1 of the config each method returns |

## Notes and Limitations

- Thresholds (0.005, 0.02, 0.04) are untuned guesses. Any change after seeing results should be stated in the report.
- 10 seeds per synthetic test is small, so small differences between methods are not conclusive.
- The synthetic landscape is smooth and unimodal, so it tests algorithm logic, not performance on the real problem.
- The real-model tests use only a coarse subset of batch sizes (16, 64, 256, 512, 1024).