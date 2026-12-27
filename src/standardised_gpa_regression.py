"""

"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from raw_gpa_regression import optimize_hyper_alpha, optimize_lin_manual_diffs, plot_line, print_helper
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "1.01. Simple linear regression.csv"
FIG_DIR = BASE_DIR / "figures"

X_COL = "GPA"
Y_COL = "SAT"
TEST_FRAC = 0.2
SEED = 43

# create figures if it does not exist
os.makedirs(FIG_DIR, exist_ok=True)

# load data
dat = pd.read_csv(DATA_PATH)

def main():
    # load data, make training + testing data
    test = dat.sample(frac = TEST_FRAC, random_state = SEED)
    train = dat.drop(index = test.index)

    plt.figure()
    plt.scatter(dat[X_COL], dat[Y_COL], label="Students")
    """
    Same process on z-score standardized x-axis
    """
    # z score scale GPA
    train2 = train.copy()
    mu = train2[X_COL].mean() # mean
    sigma = train2[X_COL].std() # stdev

    train2[X_COL] = (train2[X_COL]-mu)/sigma # z-scoreify

    print("\n\n\n")
    print("Alpha Optimization For Normalized X-Axis:")
    least_iter = optimize_hyper_alpha(train2, X_COL, Y_COL, st_gr_vec=.001, st_step_lim=10000) # optimize for 10000
    print(f"num_iter: {least_iter[0]}\nnormalized alpha: {least_iter[1]}")

    # optimal alpha = 0.5050188016593754 with just 5 iterations - z-score standardization is no joke
    # Now, find params based on alpha
    alpha = least_iter[1] # optimal found in optimization process
    st_step_lim = 100000 # time is no object (until it diverges)
    st_gr_vec = .001 # desired minima proximity (gradient limit)

    print("\noptimize for gradient minimization with newfound alpha:")
    optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train2, X_COL, Y_COL, alpha, st_step_lim, st_gr_vec)

    # unz-scoreify a,b for plotting + displaying
    dispb = optimized_params[1] / sigma
    dispa = optimized_params[0] - optimized_params[1]*mu/sigma

    print("----------------")
    print(f"Optimized line: {dispa} + {dispb}i")
    print_helper(test, (dispa, dispb), num_iter, fin_grad_len)

    plot_line(dat[X_COL], (dispa, dispb), "Fit on standardized GPA", "purple")

    # polyfit validation
    polyfit = np.polyfit(train[X_COL], train[Y_COL], 1)
    print(f"\npolyfit: {polyfit[1]} + {polyfit[0]}i") # final comparison based on polyfit

    # plot specifications + legibility
    plt.xlim(dat[X_COL].min(), dat[X_COL].max())
    plt.xlabel(X_COL)
    plt.ylabel("SAT Score")
    plt.title("SAT Score Over GPA - Linear Regression")
    plt.legend()
    plt.savefig(FIG_DIR / "standardized_gpa.png")

if __name__=="__main__":
    main()