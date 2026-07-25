#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 23 14:09:34 2025

@author: kaisataipale
"""
#In[]
import pandas as pd
import numpy as np
import pandas_datareader.data as web
import datetime

import matplotlib.pyplot as plt

import statsmodels.api as sm

from statsmodels.tsa.seasonal import STL

from sklearn.linear_model import LinearRegression


# Define the time range for the data
start_date = datetime.datetime(2000, 1, 1)  # Adjust as needed
end_date = datetime.datetime.now()

# FRED series code for Retail Sales: Retail Trade (not seasonally adjusted)
fred_series_code = "MRTSSM44000USN"

# Pull the data from FRED
df = web.DataReader(fred_series_code, "fred", start_date, end_date)

# Rename the column for clarity
df.rename(columns={fred_series_code: "Retail_Trade_Retail_Sales"}, inplace=True)

# Ensure the index is datetime type (it should be by default)
df.index = pd.to_datetime(df.index)

# Display basic information about the data
print("Data Head:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
df.to_csv("output.csv")
# The resulting DataFrame 'df' is now ready for subsequent time series modeling steps.
#%% Alright. Now that we have this data, let's visualize the data 

# Create a figure with a specific size
plt.figure(figsize=(10, 6))

# Plot the time series
plt.plot(df.index, df['Retail_Trade_Retail_Sales'], label="Retail Trade Retail Sales", color='blue')

# Add title and labels to the axes
plt.title("Retail Sales: Retail Trade (FRED Data)")
plt.xlabel("Date")
plt.ylabel("Sales (in millions)")

# Add a legend for clarity
plt.legend()

# Display the plot
plt.show()
plt.savefig("retail_trade_retail_sales.jpg")

#%%

# Define SARIMA model parameters
order = (1, 1, 1)
seasonal_order = (1, 1, 1, 12)  # 12 for monthly seasonality

# Dictionary to store fitted model results for each time interval
sarima_results = {}

# Define the list of end years for the increasing time intervals
end_years = [2004, 2008, 2012, 2016, 2020, 2024]

# Loop over each end year to fit the model on the interval 2000 - end_year
for end_year in end_years:
    # Subset the data from 2000 to the specified end year
    # Ensure that the index is in datetime format and that string slicing works appropriately
    subset = df.loc['2000':str(end_year)]
    
    # Fit the SARIMA model on the subset
    model = sm.tsa.SARIMAX(
        subset,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    result = model.fit(disp=False)
    
    # Store the result using a key indicating the period
    key = f"2000-{end_year}"
    sarima_results[key] = result
    print(f"Fitted SARIMA model for period {key}")

# Now, sarima_results contains the fitted models for each time interval.
# You can use these objects later to compute error metrics or generate forecasts.

#%% Inspect first result

sarima_results['2000-2004'].summary()


#%%  Inspect second result

sarima_results['2000-2008'].summary()

#%%  Inspect third result

sarima_results['2000-2012'].summary()
#%% Before forecasting, look at model fit visually

# Loop over each SARIMA model in the dictionary
for key, result in sarima_results.items():
    # Extract the training period from the key (e.g., "2000-2004")
    start_year, end_year = key.split('-')
    
    # Subset the actual data for the training period
    actual_subset = df.loc[start_year:end_year, 'Retail_Trade_Retail_Sales']
    
    # Extract the in-sample fitted values from the SARIMA model.
    # Note: result.fittedvalues returns the model's fitted (predicted) values.
    fitted_values = result.fittedvalues
    
    # Plot actual vs. fitted values
    plt.figure(figsize=(10, 6))
    plt.plot(actual_subset.index, actual_subset, label='Actual', color='blue')
    plt.plot(fitted_values.index, fitted_values, label='Fitted', color='orange')
    plt.title(f"Fitted SARIMA Model vs Actual Data for Period {key}")
    plt.xlabel("Date")
    plt.ylabel("Retail Trade Retail Sales")
    plt.legend()
    plt.savefig("retail_trade_sarima_modelfit_{}.jpg".format(key))
    plt.show()

#%%

# Dictionary to store forecasts for each model
forecasts = {}

# Define the target forecast end date (December 2024, using month start frequency)
forecast_end = pd.Timestamp("2024-12-01")

# Loop over each fitted SARIMA model in the dictionary
for key, result in sarima_results.items():
    # Extract the training period dates from the fitted model.
    # 'row_labels' is typically a list-like of datetime values corresponding to the training data.
    training_dates = pd.to_datetime(result.data.row_labels)
    training_end = training_dates[-1]

    # Check if the training data already extends to or past the forecast end date.
    if training_end >= forecast_end:
        print(f"Model {key}: training data covers up to {training_end.date()}, skipping forecast.")
        forecasts[key] = None
        continue

    # Create a date range from the month after training_end up to forecast_end
    forecast_dates = pd.date_range(start=training_end + pd.DateOffset(months=1),
                                   end=forecast_end, freq='MS')
    steps = len(forecast_dates)
    
    # Generate forecast for the computed number of steps
    forecast_obj = result.get_forecast(steps=steps)
    forecast_values = forecast_obj.predicted_mean
    forecasts[key] = pd.Series(forecast_values, index=forecast_dates)
    
    # Plot the actual values along with the forecast for this model
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['Retail_Trade_Retail_Sales'], label='Actual', color='blue')
    plt.plot(forecast_dates, forecast_values, label=f'Forecast ({key})', color='orange')
    plt.axvline(x=training_end, color='red', linestyle='--', label='Forecast Start')
    plt.title(f"Forecast vs. Actual for SARIMA Model Trained on {key}")
    plt.xlabel("Date")
    plt.ylabel("Retail Trade Retail Sales")
    plt.legend()
    plt.savefig("retail_trade_sarima_{}.jpg".format(key))
    plt.show()
    
#%% Let's look at SMAPE and RMSE. Define clean functions first:


# Define functions for RMSE and SMAPE
def rmse(y_true, y_pred):
    """Compute the Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def smape(y_true, y_pred):
    """Compute the Symmetric Mean Absolute Percentage Error."""
    # Avoid division by zero by adding a tiny value (epsilon) if necessary
    epsilon = 1e-10
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + epsilon))

#%% Then select a model and assess
# Select one model from the dictionary, e.g., "2000-2004"
model_key = "2000-2016"

# Ensure that a forecast exists for the chosen model.
if forecasts[model_key] is None:
    print(f"No forecast available for model {model_key} because its training data already extends through the forecast horizon.")
else:
    # Retrieve the forecasted series from the stored forecasts dictionary.
    forecast_series = forecasts[model_key]
    
    # Extract the corresponding actual values from the DataFrame.
    # Make sure that the actual data covers the entire forecast period.
    actual_series = df.loc[forecast_series.index, 'Retail_Trade_Retail_Sales']
    
    # Compute RMSE and SMAPE.
    model_rmse = rmse(actual_series, forecast_series)
    model_smape = smape(actual_series, forecast_series)
    
    print(f"RMSE for model {model_key}: {model_rmse:.2f}")
    print(f"SMAPE for model {model_key}: {model_smape:.2f}%")

#%% Is it fair to look at the whole time for the forecast? 
# What if we look at a truncated time period, say before 2020?


# Ensure that a forecast exists for the chosen model.
if forecasts[model_key] is None:
    print(f"No forecast available for model {model_key} because its training data already extends through the forecast horizon.")
else:
    # Retrieve the forecasted series from the stored forecasts dictionary.
    forecast_series = forecasts[model_key]
    truncated_series = forecast_series[pd.to_datetime(forecast_series.index) <= pd.to_datetime('2020-01-01')]
    
    # Extract the corresponding actual values from the DataFrame.
    # Make sure that the actual data covers the entire forecast period.
    actual_series = df.loc[truncated_series.index, 'Retail_Trade_Retail_Sales']
    
    # Compute RMSE and SMAPE.
    model_rmse = rmse(actual_series, forecast_series)
    model_smape = smape(actual_series, forecast_series)
    
    print(f"RMSE for model {model_key}: {model_rmse:.2f}")
    print(f"SMAPE for model {model_key}: {model_smape:.2f}%")

#%% Now look at STL for retail sales


# Define a dictionary to store the STL decomposition results
stl_results = {}

# Define the end years for the rolling intervals
end_years = [2004, 2008, 2012, 2016, 2020, 2024]

# Loop over each end year and perform STL decomposition on the interval 2000-end_year
for end_year in end_years:
    # Subset the data from 2000 up to the current end year
    subset = df.loc['2000':str(end_year)]
    
    # Apply STL with a seasonal period of 12 (for monthly data)
    stl = STL(subset, period=12)
    result = stl.fit()
    
    # Store the result in the dictionary with a key indicating the time interval
    key = f"2000-{end_year}"
    stl_results[key] = result
    print(f"Fitted STL for period {key}")
    
    # Optional: Plot the decomposition for this interval
    fig = result.plot()
    plt.suptitle(f"STL Decomposition for period {key}")
    plt.savefig("retail_trade_stl_{}.jpg".format(key))
    plt.show()

#%% The STL method in statsmodels doesn't forecast -- it is a decomposition method


# Dictionary to store forecast series from STL decompositions
stl_forecasts = {}

# Define the forecast end date (December 2024, using month-start frequency)
forecast_end = pd.Timestamp("2024-12-01")

for key, result in stl_results.items():
    # Get the training period from the STL decomposition.
    # Use the trend component; drop NaNs if present at the boundaries.
    training_trend = result.trend.dropna()
    training_end = training_trend.index[-1]
    
    # Define the forecast period: from the month after training_end to forecast_end.
    forecast_dates = pd.date_range(start=training_end + pd.DateOffset(months=1), 
                                   end=forecast_end, freq='MS')
    n_forecast = len(forecast_dates)
    
    # ----- Forecasting the Trend Component -----
    # Convert the training trend dates to a numeric variable (e.g., number of days since start).
    X_train = np.array([(dt - training_trend.index[0]).days for dt in training_trend.index]).reshape(-1, 1)
    y_train = training_trend.values
    # Fit a simple linear regression to the trend component.
    lr_model = LinearRegression().fit(X_train, y_train)
    
    # Prepare numeric predictor for the forecast period.
    X_forecast = np.array([(dt - training_trend.index[0]).days for dt in forecast_dates]).reshape(-1, 1)
    trend_forecast = lr_model.predict(X_forecast)
    
    # ----- Forecasting the Seasonal Component -----
    # Compute the average seasonal effect by month from the training period.
    seasonal_training = result.seasonal
    seasonal_by_month = seasonal_training.groupby(seasonal_training.index.month).mean()
    
    # For each forecast date, assign the average seasonal effect corresponding to its month.
    seasonal_forecast = forecast_dates.to_series().apply(lambda d: seasonal_by_month[d.month]).values
    
    # ----- Combine Trend and Seasonal Forecasts -----
    forecast_values = trend_forecast + seasonal_forecast
    forecast_series = pd.Series(forecast_values, index=forecast_dates)
    stl_forecasts[key] = forecast_series
    
    # ----- Plotting the Forecast vs. Actual Data -----
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['Retail_Trade_Retail_Sales'], label="Actual Data", color='blue')
    plt.plot(forecast_series.index, forecast_series, label=f"Forecast ({key})", color='orange')
    plt.axvline(x=training_end, color='red', linestyle='--', label="Forecast Start")
    plt.title(f"STL Forecast vs Actual for period {key}")
    plt.xlabel("Date")
    plt.ylabel("Retail Trade Retail Sales")
    plt.legend()
    plt.savefig("retail_trade_stl_forecast_{}.jpg".format(key))
    plt.show()


#%% Alright. 




