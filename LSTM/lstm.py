"""
LSTM Model Architecture
Builds and compiles an LSTM neural network for time series
forecasting with point-by-point prediction.

Author: Dinesh Dumka
"""

import os
import math
import numpy as np
from numpy import newaxis
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential, load_model
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_squared_error as mse

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


def build_model(layers):
    """Build and compile an LSTM model."""
    model = Sequential()
    model.add(LSTM(units=50, input_shape=(layers[1], 1)))
    model.add(Dropout(0.5))
    model.add(Dense(1))
    model.compile(loss="mse", optimizer="adam")
    return model


def predict_point_by_point(model, x_test, y_test, x_train, y_train):
    """Predict each timestep one step ahead using the latest true data."""
    predicted_data = []
    for i in range(len(x_test)):
        data = x_test[i].reshape(1, x_test[i].shape[0], 1)
        x_train = np.append(x_train, data, axis=0)
        x_train = np.delete(x_train, 0, 0)
        y_train = np.append(y_train, y_test[i])
        y_train = np.delete(y_train, 0, 0)
        predicted = model.predict(data)[0][0]
        predicted_data.append(predicted)
        print(i)
    return predicted_data
