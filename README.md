# Real-Time Anomaly Detection Using Machine Learning

Detecting anomalies in network traffic time-series data in real time using three ML approaches — **ARIMA**, **LSTM**, and **HTM**.

## Overview

This project builds a custom time-series dataset that simulates network packet flow (with trends, seasonality, noise, and injected anomalies) and then applies three different forecasting models to detect anomalous data points:

- **ARIMA** — Statistical forecasting with confidence intervals
- **LSTM** — Deep learning based sequence prediction (Keras/TensorFlow)
- **HTM** — Hierarchical Temporal Memory using NuPIC

## Project Structure

```
├── Dataset-Synthesis/    # Synthetic dataset generation
│   └── synthesize.py
├── ARIMA/                # ARIMA model implementation
│   └── arima.py
├── LSTM/                 # LSTM model (train + predict)
│   ├── lstm.py
│   ├── Dataprocessor.py
│   ├── makemodel.py
│   └── predict.py
├── HTM/                  # HTM model implementation
│   ├── htm.py
│   └── processdata.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## How to Run

**1. Generate the dataset:**
```bash
cd Dataset-Synthesis
python synthesize.py
```

**2. ARIMA model:**
```bash
cd ARIMA
python arima.py
```

**3. LSTM model:**
```bash
cd LSTM
python makemodel.py    # train
python predict.py      # predict & detect anomalies
```

**4. HTM model:**
```bash
cd HTM
python processdata.py
```

## Tech Stack

Python · NumPy · Pandas · Matplotlib · Scikit-learn · Keras · TensorFlow · Statsmodels · NuPIC

## Author

**Dinesh Dumka**
