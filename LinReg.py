import math
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# load data
dat = pd.read_csv("1.01. Simple linear regression.csv");
# print(dat)

plt.figure()
plt.scatter(dat["GPA"], dat["SAT"])

"""
linear characterization function a + bi
params = (a,b)
"""
def lin(i, params=(1,1)):
    # num params =/= funct params
    if (len(params) != 2):
        raise Exception("# params given =/= # funct params")

    return params[0] + params[1] * i;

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

# testing
# lin(2, (1,)) - wrong params works
# mse(dat, "rar", "SAT", lin, params=(1,2)) - wrong cols works

"""
Actually doing stuff w/ methods
"""
# beginning funct params
a = 1
b = 1

# plot funct based on arb params a,b
df2 = pd.DataFrame({"GPA": dat["GPA"]})
df2["SAT"] = lin(df2["GPA"], (a, b))

plt.plot(df2["GPA"], df2["SAT"], color="red")

# mse of funct based on params a,b
print("Original MSE (1,1): ", mse(dat, "GPA", "SAT", lin, params=(a,b)))

"""
optimization - aka cool shit
"""
test = dat.sample(frac = .2, random_state = 43)
train = dat.drop(index = test.index)
# print(test)
# print("-------------")
# print(train)

"""
Optimizes parameters for linear funct using manually calculated differentials
to find the gradient of the loss function (mse) at any point in training data
"""
def optimize_lin_manual_diffs(dat, id, od, alpha=.0001, st_step_lim=10000, st_gr_vec = .000001):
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
        if it % 1000 == 0:
            print(it, params, mse(dat, id, od, lin, params), grad_len)
        
        it += 1

    return tuple(params), it - 1, math.sqrt(da**2 + db**2)

# testing out w/ manual diffs :P
# arb descent hyperparams:
alpha = .0001
st_step_lim = 10000
st_gr_vec = .001

optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, "GPA", "SAT", alpha, st_step_lim, st_gr_vec)
print("----------------")
print("MSE: ", mse(test, "GPA", "SAT", lin, optimized_params)) # final mse over test data based on descent params
print("num iterations = ", num_iter) # num iterations to find final params
print("final gradient length = ", fin_grad_len)

# plot optimized function:
df2 = pd.DataFrame({"GPA": dat["GPA"]})
df2["SAT"] = lin(df2["GPA"], optimized_params)

plt.plot(df2["GPA"], df2["SAT"], color="green")

"""
Optimize hyperparameter alpha (grad descent step size)
"""
def optimize_hyper_alpha(dat, id, od, st_gr_vec=.1, st_step_lim=10000):
    alpha = .001 # optimize this (small steps to begin with)
    least_iter = [math.inf, alpha]
    while (alpha <= 1):
        try:
            print("alpha = ", alpha)
            params, num_iter, fin_grad_len = optimize_lin_manual_diffs(dat, id, od, alpha, st_step_lim, st_gr_vec)
            if num_iter < least_iter[0]:
                least_iter[0] = num_iter
                least_iter[1] = alpha
            print("----------------")
        except OverflowError:
            break

        alpha *= 1.07

    return least_iter

# optimize alpha based on step limit target 10000
# print("\n\n\n")
# print("Alpha Optimization Start:")
# optimize_hyper_alpha(train, "GPA", "SAT")

"""
Time-Constrained Optimization (step-size):
[This is done because I wasn't relying on the efficiency of using a normalized x-axis here]
optimal alpha (step size) = 0.05794642683453349
produces the smallest gradient for this training sample after 10000 steps (0.10393866427283116)
(start alpha = .001, growth rate alpha = 1.07)
"""
print("\n\n\n")
print("Time-Constrained Optimization (10000 steps)")

# train with this step size (alpha)
alpha = 0.05794642683453349 # optimal found
st_step_lim = 10000 # 10000 steps, like in optimization process
st_gr_vec = .001 # desired minima proximity (gradient limit) - unconsidered

optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, "GPA", "SAT", alpha, st_step_lim, st_gr_vec)
print("----------------")
print(f"Optimized line for 10000 iterations: {optimized_params[0]} + {optimized_params[1]}i")
print("MSE: ", mse(test, "GPA", "SAT", lin, optimized_params))
print("num iterations = ", num_iter) # num iterations to find final params
print("final gradient length = ", fin_grad_len) # final gradient length

df2 = pd.DataFrame({"GPA": dat["GPA"]})
df2["SAT"] = lin(df2["GPA"], optimized_params)

plt.plot(df2["GPA"], df2["SAT"], color="orange")

# early attempt at optimizing for gradient accuracy - this ended up being the final optimization
alpha = 0.05794642683453349 # optimal found in 10000 step exercise
st_step_lim = 100000 # time is no object (until it diverges)
st_gr_vec = .001 # desired minima proximity (gradient limit)

print("\noptimize for gradient minimization with newfound alpha:")
optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train, "GPA", "SAT", alpha, st_step_lim, st_gr_vec)
print("----------------")
print(f"Optimized line for stop gradient <.001: {optimized_params[0]} + {optimized_params[1]}i")
print("MSE: ", mse(test, "GPA", "SAT", lin, optimized_params)) # final mse over test data based on descent params
print("num iterations = ", num_iter) # num iterations to find final params
print("final gradient length = ", fin_grad_len) # final gradient length

df2 = pd.DataFrame({"GPA": dat["GPA"]})
df2["SAT"] = lin(df2["GPA"], optimized_params)

plt.plot(df2["GPA"], df2["SAT"], color="yellow")

"""
Optimizes parameters for any funct using gradients of loss function (mse)
"""
def optimize_gen_grad(dat, id, od, f):
    # find optimal params
    params = (1,1)
    mse(dat, id, od, f, params)

    return (0,0)

# plot 1 specifications + legibility
plt.xlim(df2["GPA"].min(), df2["GPA"].max())
plt.xlabel("GPA")
plt.ylabel("SAT Score")
plt.title("SAT Score Over GPA - Linear Regression")
plt.legend(["scatter", "start params (1,1)", "alpha=.001", "10k_step_optimized_alpha=0.0579", ".001_accuracy_optimized_alpha"])
plt.savefig("figures/Pre-Standardized Optimization Process")





plt.figure()
plt.scatter(dat["GPA"], dat["SAT"])
"""
Same process on z-score standardized x-axis
"""
# z score scale GPA
train2 = train.copy()
mu = train2["GPA"].mean() # mean
sigma = train2["GPA"].std() # stdev

train2["GPA"] = (train2["GPA"]-mu)/sigma # z-scoreify
test2 = test.copy()
test2["GPA"] = (test2["GPA"]-mu)/sigma # z-scoreify


print("\n\n\n")
print("Alpha Optimization For Normalized X-Axis:")
least_iter = optimize_hyper_alpha(train2, "GPA", "SAT", st_gr_vec=.001, st_step_lim=10000) # optimize for 10000
print(f"num_iter: {least_iter[0]}\nnormalized alpha: {least_iter[1]}")

# optimal alpha = 0.5050188016593754 with just 5 iterations :o - z-score standardization is no joke
# Now, find params based on alpha
alpha = least_iter[1] # optimal found in optimization process (automatically :o)
st_step_lim = 100000 # time is no object (until it diverges)
st_gr_vec = .001 # desired minima proximity (gradient limit)

print("\noptimize for gradient minimization with newfound alpha:")
optimized_params, num_iter, fin_grad_len = optimize_lin_manual_diffs(train2, "GPA", "SAT", alpha, st_step_lim, st_gr_vec)

# unz-scoreify a,b for plotting + displaying
dispb = optimized_params[1] / sigma
dispa = optimized_params[0] - optimized_params[1]*mu/sigma

print("----------------")
print(f"Optimized line: {dispa} + {dispb}i")
print("MSE: ", mse(test, "GPA", "SAT", lin, (dispa, dispb)))
print("num iterations = ", num_iter) # num iterations to find final params
print("final gradient length = ", fin_grad_len) # final gradient length

df2 = pd.DataFrame({"GPA": dat["GPA"]})
df2["SAT"] = lin(df2["GPA"], (dispa, dispb))

plt.plot(df2["GPA"], df2["SAT"], color="yellow")

# plot specifications + legilbility
plt.xlim(df2["GPA"].min(), df2["GPA"].max())
plt.xlabel("GPA")
plt.ylabel("SAT Score")
plt.title("SAT Score Over GPA - Linear Regression")
plt.legend(["scatter", "start params (1,1)", "Optimized w/ Standardized GPA"])
plt.savefig("figures/Standardized Optimization")