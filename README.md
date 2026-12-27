# Linear Regression From Scratch
### Predicting SAT score from GPA with hand-derived gradient descent

Standardising one input column cut gradient descent from **14,898** iterations to just **5**.

This repo fits the same line twice, each time with a tuned step size:

- `src/raw_gpa_regression.py` trains on raw GPA
- `src/standardised_gpa_regression.py` trains on standardised (z-score) GPA

Both runs stop when gradient length drops below 0.001, and both are very similarto `np.polyfit`.

## Results

| | Raw GPA | Standardised GPA | `np.polyfit` |
|---|---|---|---|
| Optimal step size (alpha) | 0.0760 | 0.5050 | n/a |
| Iterations to gradient < 0.001 | 14,898 | **5** | n/a |
| Intercept (a) | 843.671 | 843.797 | 843.797 |
| Slope (b) | 300.879 | 300.841 | 300.841 |
| Test MSE | 11,541.7 | 11,540.2 | 11,540.2 |

![Fitted Line Over Student Data](figures/standardized_gpa.png)

The standardised run not only had a lower MSE than on raw values, but is also almost identical to
the value returned by polyfit.

Iteration counts are for the final training run and don't include the search for alpha (step size).
Test MSE comes from a single split with 17 test students (20%).