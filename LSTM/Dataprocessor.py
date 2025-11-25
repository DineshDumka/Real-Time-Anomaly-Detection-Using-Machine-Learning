"""
Data Processor
Handles loading, windowing, and normalizing time series data
for LSTM model training and testing.

Author: Dinesh Dumka
"""

import pandas as pd
import numpy as np
from numpy import newaxis
import warnings
warnings.filterwarnings("ignore")
from sklearn import preprocessing


class Dataloader:
    def __init__(self, window_size, filename, column):
        df = pd.read_csv(filename)
        df = pd.DataFrame(df[column])
        isplit = round(len(df) * 0.25)
        self.data_train = df.get(column).values[:isplit]
        self.data_test = df.get(column).values[isplit:]
        self.len_train = len(self.data_train)
        self.len_test = len(self.data_test)
        self.window_size = window_size

    def normalise(self, window_data):
        """Normalize a data window using MinMaxScaler."""
        window_data = window_data.reshape(-1, 1)
        scaler = preprocessing.MinMaxScaler()
        return scaler.fit_transform(window_data)

    def get_train_data(self):
        """Generate windowed training data."""
        data_x = []
        data_y = []
        for i in range(self.len_train - self.window_size):
            window = self.data_train[i:i + self.window_size + 1]
            normalised_window = self.normalise(window)
            x = normalised_window[:-1]
            y = normalised_window[-1]
            data_x.append(x)
            data_y.append(y)
        data_x = np.array(data_x)
        data_y = np.array(data_y)
        return data_x.reshape(data_x.shape[0], data_x.shape[1], 1), data_y

    def get_test_data(self):
        """Generate windowed test data."""
        data_x = []
        data_y = []
        for i in range(self.len_test - self.window_size):
            window = self.data_test[i:i + self.window_size + 1]
            normalised_window = self.normalise(window)
            x = normalised_window[:-1]
            y = normalised_window[-1]
            data_x.append(x)
            data_y.append(y[0])
        return data_x, data_y
