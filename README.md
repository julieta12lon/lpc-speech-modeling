# LPC Speech Modeling

Course project for Stochastic Processes focused on modeling and synthesizing human speech
using Linear Predictive Coding (LPC).

## Overview
The goal of this project is to analyze and reproduce speech signals using an LPC-based
autoregressive model. The project includes:
- Estimation of LPC parameters using Yule-Walker equations
- Spectral analysis using periodograms and parametric PSD
- Pitch detection based on autocorrelation of the LPC residual
- Speech synthesis using periodic or noise excitation

## Project structure
- `TPI_G04_EJ1.py`: LPC parameter estimation and spectral analysis
- `TPI_G04_EJ2.py`: Pitch detection using LPC residual autocorrelation
- `TPI_G04_EJ3.py`: Speech synthesis and reconstruction experiments

## Key concepts
- Linear Predictive Coding (LPC)
- Speech modeling (voiced vs unvoiced sounds)
- System behavior analysis in time and frequency domains
- Data analysis and visualization using Python

## Tools
- Python
- NumPy, SciPy
- Matplotlib

This project was developed as part of an Electronic Engineering coursework at UBA.
