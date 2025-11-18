"""
ARIMA-based Anomaly Detection
Uses Auto-Regressive Integrated Moving Average model to forecast
time series values and flag anomalies outside confidence bounds.

Author: Dinesh Dumka
"""

from pandas import read_csv
from matplotlib import pyplot
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
series = read_csv('merged-dataset-with-noise-and-seasonal(datetime).csv', header=0, index_col=0)
series.plot()
pyplot.show()

# Rolling statistics
rolmean = series.rolling(window=100).mean()
rolstd = series.rolling(window=100).std()
rolmean.plot()
pyplot.show()
rolstd.plot()
pyplot.show()

print(series.head())

# ACF and PACF plots
plot_acf(series)
plot_pacf(series, lags=500)
pyplot.show()

# Train-test split
X = series.values
size = int(len(X) * 0.33)
train, test = X[0:size], X[size:len(X)]
history = [x for x in X]
print(len(history))

predictions = []
u_clvl = []
l_clvl = []
std_err = []
anomaly = []

# Walk-forward forecasting
for t in range(len(test)):
    print("Forecasting: ", (t + 1) * 100 / len(test), "% complete...")
    model = ARIMA(history, order=(0, 1, 1))
    model_fit = model.fit()
    output = model_fit.forecast()
    yhat = output[0]
    predictions.append(yhat)
    obs = test[t]
    history.append(obs)

    # Get forecast confidence interval
    forecast_result = model_fit.get_forecast()
    conf = forecast_result.conf_int()
    u_clvl.append(conf[0][1])
    l_clvl.append(conf[0][0])
    se = forecast_result.se_mean[0]
    std_err.append(se)

# Detect anomalies beyond confidence bounds
for i in range(len(test)):
    if test[i] > (u_clvl[i] + 2 * std_err[i]) or test[i] < (l_clvl[i] - 2 * std_err[i]):
        anomaly.append(test[i])
    else:
        anomaly.append(np.NaN)

# Plot results
pyplot.plot(test, label='Actual')
pyplot.plot(anomaly, marker='.', linestyle='', color='red', label='Anomaly')
pyplot.plot(predictions, color='orange', label='Predicted')
pyplot.legend()
pyplot.show()
