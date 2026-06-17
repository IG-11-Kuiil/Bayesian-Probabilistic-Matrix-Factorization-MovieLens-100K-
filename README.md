# Bayesian Probabilistic Matrix Factorization (MovieLens 100K)

A team-based machine learning project implementing Bayesian Probabilistic Matrix Factorization (BPMF) for recommendation systems using the MovieLens 100K dataset.

## Project Overview

This project explores how Bayesian inference can improve collaborative filtering by learning probability distributions over latent user and movie factors rather than fixed embeddings.

The model predicts user ratings while also estimating uncertainty in those predictions.

## Team Contribution

As part of a two-person team, we worked together on:

- Data preprocessing and user/movie re-indexing
- Bayesian matrix factorization model implementation in PyMC3
- Variational inference using ADVI
- Posterior predictive evaluation
- RMSE and Log Predictive Density (LPD) analysis
- Calibration curve and convergence diagnostics

## Model Summary

The model learns:

- Latent user preference vectors
- Latent movie feature vectors
- Noise distributions
- Posterior uncertainty over predictions

Unlike standard matrix factorization, BPMF provides confidence estimates alongside recommendations.

## Results

Performance on MovieLens 100K:

- Test RMSE: **0.9302**
- Average Log Predictive Density: **-1.3314**

Results showed competitive recommendation accuracy with well-calibrated uncertainty estimates. :contentReference[oaicite:0]{index=0}

## Technical Concepts

- Bayesian Inference
- Probabilistic Matrix Factorization
- Variational Inference (ADVI)
- Collaborative Filtering
- Recommendation Systems
- Posterior Predictive Analysis

## Notes

This was developed as a university team project.  
A detailed report with methodology, equations, experiments, and evaluation is included in the repository PDF for full reference.
