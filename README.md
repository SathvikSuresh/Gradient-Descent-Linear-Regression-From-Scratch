# Linear Regression From Scratch
### Predicting SAT score from GPA with hand-derived gradient descent

Standardising one input column cut gradient descent from **14,898** iterations to just **5**.

This repo fits the same line twice, each time with a tuned step size:

- `src/raw_gpa_regression.py` trains on raw GPA
- `src/standardised_gpa_regression.py` trains on standardised (z-score) GPA

Both stop when the gradient's length drops below 0.001, and both agree closely with `np.polyfit`.