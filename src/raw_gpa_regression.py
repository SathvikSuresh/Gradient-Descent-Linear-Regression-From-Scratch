"""

"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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

"""
linear characterization function a + bi
params = (a,b)
"""
def lin(i, params=(1,1)):
    # num params =/= funct params
    if (len(params) != 2):
        raise Exception("# params given =/= # funct params")

    return params[0] + params[1] * i

"""
dat = dataframe to operate on
id = label for input data in frame
od = label for output data in frame
f = characterization function
params = characterization funct params

return = mse on dataset based on characterization funct
"""
def mse(dat, id, od, f, params=()):
    # id, od not in dat
    if (id not in dat.columns or od not in dat.columns):
        raise Exception("column params invalid")

    return (1 / dat[id].size) * ((f(dat[id], params) - dat[od])**2).sum()

"""
Optimizes parameters for linear funct using manually calculated differentials
to find the gradient of the loss function (mse) at any point in training data
"""
def optimize_lin_manual_diffs(dat, id, od, alpha=.0001, st_step_lim=10000, st_gr_vec = .000001, verbose=False):
    # find optimal params
    params = [1,1]

    n = dat[id].size
    da = math.inf
    db = math.inf
    it = 1
    while it <= st_step_lim and math.sqrt(da**2 + db**2) > st_gr_vec:
        # calculate gradients of loss function with respect to parameters
        da = (2/n)*(params[0] + params[1]*dat[id] - dat[od]).sum()
        db = ((2*dat[id]/n)*(params[0] + params[1]*dat[id] - dat[od])).sum()

        # very large gradient length (alpha too large, and gradient diverged)
        grad_len = math.sqrt(da**2 + db**2)
        if not math.isfinite(grad_len):
            raise OverflowError(f"diverged at step {it} with alpha={alpha}")

        # modify parameters accordingly
        params[0] = params[0] - da * alpha
        params[1] = params[1] - db * alpha

        # for tuning
        if verbose and it % 1000 == 0:
            print(it, params, mse(dat, id, od, lin, params), grad_len)
        
        it += 1

    return tuple(params), it - 1, math.sqrt(da**2 + db**2)


def optimize_hyper_alpha(dat, id, od, st_gr_vec=.1, st_step_lim=10000):
    """
    Optimize hyperparameter alpha (grad descent step size)
    """

    alpha = .001 # optimize this (small steps to begin with)
    least_iter = [math.inf, alpha]
    while (alpha <= 1):
        try:
            print("alpha = ", alpha)
            params, num_iter, fin_grad_len = optimize_lin_manual_diffs(dat, id, od, alpha, st_step_lim, st_gr_vec)
            if fin_grad_len <= st_gr_vec and num_iter < least_iter[0]:
                least_iter[0] = num_iter
                least_iter[1] = alpha
            print("----------------")
        except OverflowError:
            break

        alpha *= 1.07

    return least_iter

def plot_line(x, params, label, color):
    """Draw the line a + b*i on the given axes."""

    plt.plot(x, lin(x, params), label=label, color=color)


def print_helper(test, optimized_params, num_iter, fin_grad_len):
    print("MSE: ", mse(test, X_COL, Y_COL, lin, optimized_params)) # final mse over test data based on descent params
    print("num iterations = ", num_iter) # num iterations to find final params
    print("final gradient length = ", fin_grad_len)

def main():
    plt.figure()
    plt.scatter(dat[X_COL], dat[Y_COL], label="Students")

    # beginning funct params
    a = 1
    b = 1

    # plot funct based on arb params a,b
    plot_line(dat[X_COL], (a, b), "Starting guess (1, 1)", "red")

    # mse of funct based on params a,b
    print("Original MSE (1,1): ", mse(dat, X_COL, Y_COL, lin, params=(a,b)))

    """
    optimization
    """
    test = dat.sample(frac = TEST_FRAC, random_state = SEED)
    train = dat.drop(index = test.index)

    # testing out w/ manual diffs
    # arb descent hyperparams:
    alpha = .0001
    st_step_lim = 10000
    st_gr_vec = .001

    optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, X_COL, Y_COL, alpha, st_step_lim, st_gr_vec)
    print("----------------")
    print_helper(test, optimized_params, num_iter, fin_grad_len)

    # plot optimized function:
    plot_line(dat[X_COL], optimized_params, "alpha = .0001", "green")

    # optimize alpha based on step limit target 10000
    print("\n\n\n")
    print("Alpha Optimization Start:")
    raw_best = optimize_hyper_alpha(train, X_COL, Y_COL)
    print(f"num_iter: {raw_best[0]}\nraw alpha: {raw_best[1]}")

    """
    Time-Constrained Optimization (step-size):
    [This is done because I wasn't relying on the efficiency of using a normalized x-axis here]
    optimal alpha (step size) = 0.07595594508846369
    produces gradient .1 for this training sample after 6933 steps
    (start alpha = .001, growth rate alpha = 1.07)
    """
    print("\n\n\n")
    print("Time-Constrained Optimization (10000 steps)")

    # train with this step size (alpha)
    alpha = raw_best[1] # optimal found
    st_step_lim = 10000 # 10000 steps, like in optimization process
    st_gr_vec = .001 # desired minima proximity (gradient limit) - unconsidered

    optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, X_COL, Y_COL, alpha, st_step_lim, st_gr_vec)
    print("----------------")
    print(f"Optimized line for 10000 iterations: {optimized_params[0]} + {optimized_params[1]}i")
    print_helper(test, optimized_params, num_iter, fin_grad_len)

    plot_line(dat[X_COL], optimized_params, "Tuned alpha, 10,000 steps", "orange")

    # early attempt at optimizing for gradient accuracy - this ended up being the final optimization
    alpha = raw_best[1] # optimal found in 10000 step exercise
    st_step_lim = 100000 # time is no object (until it diverges)
    st_gr_vec = .001 # desired minima proximity (gradient limit)

    print("\noptimize for gradient minimization with newfound alpha:")
    optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, X_COL, Y_COL, alpha, st_step_lim, st_gr_vec)
    print("----------------")
    print(f"Optimized line for stop gradient <.001: {optimized_params[0]} + {optimized_params[1]}i")
    print_helper(test, optimized_params, num_iter, fin_grad_len)

    plot_line(dat[X_COL], optimized_params, "Tuned alpha, gradient < .001", "purple")

    # polyfit validation
    polyfit = np.polyfit(train[X_COL], train[Y_COL], 1)
    print(f"\npolyfit: {polyfit[1]} + {polyfit[0]}i")

    # plot 1 specifications + legibility
    plt.xlim(dat[X_COL].min(), dat[X_COL].max())
    plt.xlabel(X_COL)
    plt.ylabel("SAT Score")
    plt.title("SAT Score Over GPA - Linear Regression")
    plt.legend()
    plt.savefig(FIG_DIR / "raw_gpa.png")

if __name__=="__main__":
    main()