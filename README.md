# Linear Regression From Scratch
### Predicting SAT Score From GPA With Hand-Derived Gradient Descent

Standardising one input column cut gradient descent from **14,898** iterations to just **5**.

This repo fits the same line twice, each time with a tuned step size:

- `src/raw_gpa_regression.py` trains on raw GPA
- `src/standardised_gpa_regression.py` trains on standardised (z-score) GPA

Both runs stop when gradient length drops below 0.001, and both are very similar to `np.polyfit`.

## Results

| | Raw GPA | Standardised GPA | `np.polyfit` |
|---|---|---|---|
| Best step size found (alpha) | 0.0760 | 0.5050 | n/a |
| Iterations to gradient < 0.001 | 14,898 | **5** | n/a |
| Intercept (a) | 843.671 | 843.797 | 843.797 |
| Slope (b) | 300.879 | 300.841 | 300.841 |
| Test MSE | 11,541.7 | 11,540.2 | 11,540.2 |

![Fitted Line Over Student Data With Unchanged X-axis](figures/raw_gpa.png)
![Fitted Line Over Student Data With Standardized X-axis](figures/standardized_gpa.png)

Both runs used the same gradient size parameter, but the standardised run landed closer to the exact
polyfit answer. The difference in test MSE is negligible.

Iteration counts are for the final training run and don't include the search for alpha (step size).
Test MSE comes from a single split with 17 test students (20% of the data).

## Impact of Standardisation
On the raw GPA, the line is rotated about x=0, which means that alpha disjointly scales a and b
since rotating also impacts the y-intercept of the functions. This makes only a very small alpha
with a large step count viable for ensuring that the b value in particular does not cause the
process to diverge. This leads to the training process taking thousands of steps.

Standardisation (z-score) scales the x-axis to represent the distance from mean, so during the
training process, b rotates the line about the average of the original x values (mu squashed to
zero) as opposed to zero, so that learning for the slope can happen simultaneously for intercept
without interference between the two.

## How Optimization Works
When attempting to find the regression, the `optimize_lin_manual_diffs` function attempts to
minimize the loss (mse) by by repeatedly subtracting alpha times the gradient from a and b with
respect to a and b. This is done iteratively until the gradient's length falls below a target or
until a step count limit is reached.

$$\frac{\partial L}{\partial a} = \frac{2}{n}\sum_{i=1}^{n}(a + bx_i - y_i) \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_{i=1}^{n}x_i(a + bx_i - y_i)$$

When trying to find the alpha value that produces the gradient target with the smallest number of
training steps, `optimize_hyper_alpha` calls `optimize_lin_manual_diffs` iteratively with an
alpha value that scales constantly by a growth rate of 7% up till it reaches 1 (selected, since
this value is high, and would lead the process to diverge) or until a run diverges. After the
process is over, the alpha value that led to the gradient target in the least number of steps is
revealed, and this can be used to train the function for this dataset.

## What I Learned
I learned the basics of gradient descent, and the importance of standardization of the inputs within
ML as a whole.

Some particular moments included:
- Using alpha = 3 for my first training run on the first regression process taught me that
  using too large of an alpha would result in divergence, since the large scalar would just keep
  recursively getting larger from the difference continuously overcorrecting by oscillating between
  opposing sides of the zero gradient.
- After I made the step size significantly smaller and optimized it with `optimize_hyper_alpha`,
  I realized that it takes quite a while for even the optimized training rate to achieve my gradient
  target. This is when I learned of how standardization of the x-axis is a normal practice for many
  similar applications. As I implemented this process, I learned that this is because a standardised
  x-axis would place the x=0 of the function, about which it rotates during training, onto the
  average x-axis value, allowing for both a and b to scale with alpha without interference.
  

## Run
1. Download `1.01. Simple linear regression.csv` from
   [this repo](https://github.com/nethajinirmal13/Training-datasets) into the main folder.
2. Install the packages and run either script:

```
pip install -r requirements.txt
python src/raw_gpa_regression.py
python src/standardised_gpa_regression.py
```