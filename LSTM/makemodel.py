"""
LSTM Model Training
Loads the dataset, builds the LSTM model, trains it, and saves the weights.

Author: Dinesh Dumka
"""

from Dataprocessor import Dataloader
import lstm
from matplotlib import pyplot
from sklearn.metrics import mean_squared_error as mse
import warnings
warnings.filterwarnings("ignore")

seq_len = 400
data = Dataloader(seq_len, 'merged-dataset-with-noise-and-seasonal(datetime).csv', 'Value')
x_train, y_train = data.get_train_data()

epochs = 15

model = lstm.build_model([1, 50, 100, 1])

model.fit(
    x_train,
    y_train,
    batch_size=32,
    epochs=epochs,
    validation_split=0.05
)

model.save("lstm.h5")

print("\n[Model] Model Trained and saved")
