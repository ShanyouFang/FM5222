#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 14 22:13:15 2025

@author: kaisataipale
@secondary_author: anthropic claude sonnet 3.7
"""

# First let's look at a local level model. I want to GENERATE one and then plot it attractively.
# We'll use unobserved components from statsmodels for maximum flexibility and because it uses the names of the state space models

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.structural import UnobservedComponents

# Set visual style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 12

# Set a seed for reproducibility
np.random.seed(42)

# Simulate a local level model
# Parameters
n = 100  # number of observations
sigma_level =  0.9 # standard deviation of the level disturbance
sigma_noise = 0.01  # standard deviation of the observation noise

# Initialize arrays
level = np.zeros(n)
y = np.zeros(n)

# Initial state
level[0] = -2

# Generate the process
for t in range(1, n):
    # State equation: level[t] = level[t-1] + eta[t]
    level[t] = level[t-1] + np.random.normal(0, sigma_level)
    
# Observation equation: y[t] = level[t] + eps[t]
for t in range(n):
    y[t] = level[t] + np.random.normal(0, sigma_noise)

# Create a DataFrame for the data
dates = pd.date_range(start='2023-01-01', periods=n, freq='D')
df = pd.DataFrame({
    'date': dates,
    'observed': y,
    'true_level': level
})

#print("First few rows of the simulated data:")
#print(df.head())

# Fit the local level model using statsmodels
model = UnobservedComponents(df['observed'], level='local level')
results = model.fit()

print("\nModel Summary:")
print(results.summary())

# Get the estimated states
states = results.states.filtered

# Add the estimated level to the DataFrame
df['estimated_level'] = states  #[0] note that the LLM was wrong here


#%%
# Create a figure for plotting
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Plot the observed data and levels
axes[0].plot(df['date'], df['observed'], 'o-', markersize=4, alpha=0.7, color='#1f77b4', label='Observed data')
axes[0].plot(df['date'], df['true_level'], '-', linewidth=2, color='#d62728', label='True level')
axes[0].plot(df['date'], df['estimated_level'], '--', linewidth=2, color='#2ca02c', label='Estimated level')
axes[0].set_title('Local Level Model: Observed Data vs. True and Estimated Level', fontsize=14)
axes[0].set_ylabel('Value')
axes[0].legend()

#%%

# For the second plot, get predictions from the model instead of constructing CIs directly
# This avoids issues with accessing the covariance matrix
pred = results.get_prediction()
pred_mean = pred.predicted_mean
pred_ci = pred.conf_int(alpha=0.05)  # 95% confidence interval

# Plot the predicted values with confidence intervals
axes[1].plot(df['date'], pred_mean, '-', linewidth=2, color='#2ca02c', label='Estimated level')
axes[1].fill_between(df.loc[2:, 'date'], 
                    pred_ci.iloc[2:, 0], 
                    pred_ci.iloc[2:, 1], 
                    color='#2ca02c', alpha=0.2, label='95% CI')

axes[1].set_title('Estimated Level with 95% Confidence Interval', fontsize=14)
axes[1].set_ylabel('Value')
axes[1].set_xlabel('Date')
axes[1].legend()

plt.tight_layout()
#plt.savefig("local_level_model.pdf")
plt.show()


#%%
# Extract the estimated parameters
level_var = results.params['sigma2.level']
noise_var = results.params['sigma2.irregular']

print("\nEstimated Parameters:")
print(f"Level variance: {level_var:.4f} (True: {sigma_level**2:.4f})")
print(f"Observation noise variance: {noise_var:.4f} (True: {sigma_noise**2:.4f})")

# Calculate signal-to-noise ratio (q)
q = level_var / noise_var
print(f"Signal-to-noise ratio (q): {q:.4f}")

# One-step-ahead forecast
forecast = results.get_forecast(steps=1)
forecast_mean = forecast.predicted_mean
forecast_ci = forecast.conf_int()

print("\nOne-step-ahead forecast:", forecast_mean.values[0])
print("Forecast 95% confidence interval:", 
      [forecast_ci.values[0, 0], forecast_ci.values[0, 1]])

# Additional analysis: Calculate MAPE to evaluate model performance
df['absolute_percent_error'] = np.abs((df['true_level'] - df['estimated_level']) / df['true_level']) * 100
mape = df['absolute_percent_error'].mean()
print(f"\nMean Absolute Percentage Error (MAPE): {mape:.2f}%")

# Plot the state variance path
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df['date'], results.filtered_state_cov[0, 0, :], 'b-', linewidth=2)
ax.set_title('State Variance (Uncertainty) Over Time', fontsize=14)
ax.set_xlabel('Date')
ax.set_ylabel('Variance')
plt.tight_layout()
plt.show()



#%% Local linear model 

# I retain the text here so you can see what we already set

# Parameters
#n = 100  # number of observations
#sigma_level =   # standard deviation of the level disturbance
#sigma_noise =   # standard deviation of the observation noise
sigma_trend = 1.3

# Initialize array for trend
trend = np.zeros(n)

# Initial state for trend; level is initialized above
#level[0] = 2.2
trend[0]=0.4

# Generate the process
for t in range(1, n):
    # State equation: level[t] = level[t-1] + eta[t]
    level[t] = level[t-1] + trend[t-1] + np.random.normal(0, sigma_level)
    trend[t] = trend[t-1]+ np.random.normal(0, sigma_trend)
    
# Observation equation: y[t] = level[t] + eps[t]
for t in range(n):
    y[t] = level[t] + np.random.normal(0, sigma_noise)

# Create a DataFrame for the data
#dates = pd.date_range(start='2023-01-01', periods=n, freq='D')
df = pd.DataFrame({
    'date': dates,
    'observed': y,
    'true_level': level,
    'true_trend': trend
})

#%%
# Fit the local linear model using statsmodels
model = UnobservedComponents(df['observed'], level='local linear trend')

# model parameters for level are listed down the page on https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.structural.UnobservedComponents.html

results = model.fit()

print("\nModel Summary:")
print(results.summary())

# Get the estimated states
states = results.states.filtered

# Add the estimated level to the DataFrame
df['estimated_level'] = states['level']  
df['estimated_trend'] = states['trend']  

#%%
# Create a figure for plotting
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Plot the observed data and levels
axes[0].plot(df['date'], df['observed'], 'o-', markersize=4, alpha=0.7, color='#1f77b4', label='Observed data')
axes[0].plot(df['date'], df['true_level'], '-', linewidth=2, color='#d62728', label='True level')
axes[0].plot(df['date'], df['estimated_level'], '--', linewidth=2, color='#2ca02c', label='Estimated level')
axes[0].set_title('Local Linear Trend Model: Observed Data vs. True and Estimated Level', fontsize=14)
axes[0].set_ylabel('Value')
axes[0].legend()

#%%

# For the second plot, get predictions from the model instead of constructing CIs directly
# This avoids issues with accessing the covariance matrix
pred = results.get_prediction()
pred_mean = pred.predicted_mean
pred_ci = pred.conf_int(alpha=0.05)  # 95% confidence interval

# Plot the predicted values with confidence intervals
# I start at row index 2 to avoid NAs and wide confidence ranges
axes[1].plot(df['date'], pred_mean, '-', linewidth=2, color='#2ca02c', label='Estimated level')
axes[1].fill_between(df.loc[2:, 'date'], 
                    pred_ci.iloc[2:, 0], 
                    pred_ci.iloc[2:, 1], 
                    color='#2ca02c', alpha=0.2, label='95% CI')

axes[1].set_title('Estimated Level with 95% Confidence Interval', fontsize=14)
axes[1].set_ylabel('Value')
axes[1].set_xlabel('Date')
axes[1].legend()

plt.tight_layout()
plt.savefig("local_linear_trend.pdf")
plt.show()


