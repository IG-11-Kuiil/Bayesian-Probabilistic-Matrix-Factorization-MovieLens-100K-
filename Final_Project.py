#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Bayesian Probabilistic Matrix Factorization (BPMF) on MovieLens 100k
-------------------------------------------------------------------
This script:
  1. Loads MovieLens 100k data (assumes you have downloaded and unzipped it).
  2. Preprocesses (re-index users/movies, train/test split).
  3. Defines a PyMC 3 model for BPMF.
  4. Runs inference (ADVI by default; optionally NUTS).
  5. Computes RMSE and log predictive density (LPD) on test set.
  6. (Optionally) Plots calibration curves and diagnostics.

Requirements:
  - Python 3.6+
  - numpy, pandas, scikit-learn
  - pymc3, theano, arviz
  - matplotlib (for plotting diagnostics; optional)

To run:
  1. Download MovieLens 100k from https://grouplens.org/datasets/movielens/100k/
     and unzip so that you have a file named "u.data" in a local folder.
  2. Modify `DATA_PATH` below if needed to point to your u.data location.
  3. `pip install numpy pandas scikit-learn pymc3 arviz matplotlib scipy`
  4. Run: `python bpmf_movielens.py`
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import arviz as az

def _stub(*args, **kwargs):
    return {}

for name in ("geweke", "hpd", "waic", "loo"):
    setattr(az, name, _stub)

import pymc3 as pm
import theano.tensor as tt
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. LOAD AND PREPROCESS DATA
# ------------------------------------------------------------
DATA_PATH = "u.data"

if not os.path.isfile(DATA_PATH):
    raise FileNotFoundError(
        f"MovieLens 100k data file not found at '{DATA_PATH}'."
    )

cols = ["user_id", "movie_id", "rating", "timestamp"]
df = pd.read_csv(DATA_PATH, sep="\t", names=cols, engine="python")
df = df.drop(columns=["timestamp"])

user_ids = df["user_id"].unique()
movie_ids = df["movie_id"].unique()
user_map = {orig: new for new, orig in enumerate(np.sort(user_ids))}
movie_map = {orig: new for new, orig in enumerate(np.sort(movie_ids))}

df["user_idx"] = df["user_id"].map(user_map)
df["movie_idx"] = df["movie_id"].map(movie_map)

num_users = df["user_idx"].nunique()
num_movies = df["movie_idx"].nunique()

print(f"Number of users: {num_users}")
print(f"Number of movies: {num_movies}")
print(f"Total ratings: {len(df)}")

# ------------------------------------------------------------
# 2. TRAIN/TEST SPLIT (80/20)
# ------------------------------------------------------------
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    shuffle=True,
    stratify=df["user_idx"]
)

train_users = set(train_df["user_idx"])
train_movies = set(train_df["movie_idx"])
mask = test_df["user_idx"].isin(train_users) & test_df["movie_idx"].isin(train_movies)
if not mask.all():
    test_df = test_df[mask].copy().reset_index(drop=True)

print(f"Train: {len(train_df)} ratings, Test: {len(test_df)} ratings")

train_user_idx = train_df["user_idx"].values
train_movie_idx = train_df["movie_idx"].values
train_ratings = train_df["rating"].values.astype(np.float64)

test_user_idx = test_df["user_idx"].values
test_movie_idx = test_df["movie_idx"].values
test_ratings = test_df["rating"].values.astype(np.float64)

# ------------------------------------------------------------
# 3. MODEL DEFINITION (PyMC 3)
# ------------------------------------------------------------
D = 10
alpha_lambda = 2.0
beta_lambda = 1.0
alpha_sigma = 2.0
beta_sigma = 1.0

print("\nBuilding PyMC 3 model ...")

basic_model = pm.Model()
with basic_model:
    lambda_u = pm.Gamma("lambda_u", alpha=alpha_lambda, beta=beta_lambda)
    lambda_v = pm.Gamma("lambda_v", alpha=alpha_lambda, beta=beta_lambda)
    sigma = pm.InverseGamma("sigma", alpha=alpha_sigma, beta=beta_sigma)

    U = pm.Normal("U", mu=0.0, sigma=tt.sqrt(1.0 / lambda_u), shape=(num_users, D))
    V = pm.Normal("V", mu=0.0, sigma=tt.sqrt(1.0 / lambda_v), shape=(num_movies, D))

    pred_train = tt.sum(U[train_user_idx] * V[train_movie_idx], axis=1)
    R_obs = pm.Normal("R_obs", mu=pred_train, sigma=sigma, observed=train_ratings)

    do_advi = True

    if do_advi:
        advi_fit = pm.fit(n=200_000, method="advi",
                          callbacks=[pm.callbacks.CheckParametersConvergence(tolerance=1e-4)])
        trace = advi_fit.sample(draws=2000)
        inference_style = "ADVI"
    else:
        trace = pm.sample(draws=1000, tune=1000, target_accept=0.90,
                          return_inferencedata=False)
        inference_style = "NUTS"

print(f"\nInference completed using {inference_style}.")

# ------------------------------------------------------------
# 4. POSTERIOR PREDICTIVE ON TEST SET
# ------------------------------------------------------------
print("\nComputing posterior predictive on test set ...")

posterior_U = trace["U"]
posterior_V = trace["V"]
posterior_sigma = trace["sigma"]

n_samples = posterior_sigma.shape[0]
n_test = test_ratings.shape[0]

pred_means = np.zeros(n_test, dtype=np.float64)
pred_vars = np.zeros(n_test, dtype=np.float64)

for i in range(n_test):
    u_i = test_user_idx[i]
    m_i = test_movie_idx[i]
    U_samples = posterior_U[:, u_i, :]
    V_samples = posterior_V[:, m_i, :]
    sigma_samples = posterior_sigma

    dot_samples = np.sum(U_samples * V_samples, axis=1)
    mean_dot = dot_samples.mean()
    var_dot = dot_samples.var()
    mean_sigma2 = np.mean(sigma_samples ** 2)
    pred_means[i] = mean_dot
    pred_vars[i] = var_dot + mean_sigma2

pred_means_clipped = np.clip(pred_means, 1.0, 5.0)

# ------------------------------------------------------------
# 5. EVALUATION METRICS: RMSE and LPD
# ------------------------------------------------------------
rmse = np.sqrt(mean_squared_error(test_ratings, pred_means_clipped))
print(f"Test RMSE = {rmse:.4f}")

from scipy.stats import norm

lpd_vals = norm.logpdf(test_ratings, loc=pred_means, scale=np.sqrt(pred_vars))
avg_lpd = lpd_vals.mean()
print(f"Test Average Log Predictive Density (LPD) = {avg_lpd:.4f}")

# ------------------------------------------------------------
# 6. OPTIONAL DIAGNOSTICS & PLOTS
# ------------------------------------------------------------
MAKE_PLOTS = True
if MAKE_PLOTS:
    percentiles = np.empty(n_test, dtype=np.float64)
    for i in range(n_test):
        U_samples = posterior_U[:, test_user_idx[i], :]
        V_samples = posterior_V[:, test_movie_idx[i], :]
        sigma_samples = posterior_sigma

        dot_samples = np.sum(U_samples * V_samples, axis=1)
        pp_samples = dot_samples + sigma_samples * np.random.randn(n_samples)
        percentiles[i] = np.mean(pp_samples <= test_ratings[i])

    sorted_pct = np.sort(percentiles)
    uniform = np.linspace(0, 1, n_test)
    plt.figure(figsize=(6, 6))
    plt.plot(uniform, sorted_pct, label="Empirical Calibration")
    plt.plot([0, 1], [0, 1], "k--", label="Ideal (y = x)")
    plt.xlabel("Nominal Posterior Percentile")
    plt.ylabel("Empirical Fraction ≤ True Rating")
    plt.title("Calibration Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    if do_advi:
        plt.figure()
        plt.plot(-np.array(advi_fit.hist), label="Negative ELBO")
        plt.xlabel("Iteration")
        plt.ylabel("Negative ELBO")
        plt.title("ADVI Convergence")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    az.plot_trace(trace, var_names=["sigma", "lambda_u", "lambda_v"])
    plt.tight_layout()
    plt.show()

    rnd_i = np.random.randint(n_test)
    dot_samples = np.sum(posterior_U[:, test_user_idx[rnd_i], :] *
                         posterior_V[:, test_movie_idx[rnd_i], :], axis=1)
    pp_samples = dot_samples + posterior_sigma * np.random.randn(n_samples)
    plt.figure()
    plt.hist(pp_samples, bins=50, density=True, alpha=0.7)
    plt.axvline(test_ratings[rnd_i], color="r", linestyle="--", label="True Rating")
    plt.xlabel("Rating Value")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()

print("\nDone.")
