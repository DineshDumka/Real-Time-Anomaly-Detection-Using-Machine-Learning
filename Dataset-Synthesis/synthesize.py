"""
Dataset Synthesis Module
Generates a custom univariate time series dataset simulating network packet flow
with trends, seasonality, noise, and injected anomalies.

Author: Dinesh Dumka
"""

import math
import csv
import datetime
import pandas as pd
import matplotlib.pyplot as plt
import random as rd

print("Initialising")

# --- Generate sinusoidal trend ---
l = []
x = 0
count = 1
while count <= 10000:
    l.append(2 * math.sin(count * x))
    x = 2 * math.pi * 25 / 10000
    count += 1

plt.plot(l)
plt.show()

with open('sine-dataset.csv', 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    for val in l:
        csvwriter.writerow([val])

print("Sine data write complete")

# --- Generate exponential trend ---
l = []
x = -1
count = 1
while count <= 10000:
    n = math.exp(x)
    l.append(n)
    x = x + 4.0 / 10000
    count += 1

plt.plot(l)
plt.show()

with open('exp-dataset.csv', 'w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    for val in l:
        csvwriter.writerow([val])

print("Exponential trend write complete")

# --- Merge sine + exponential ---
df1 = pd.read_csv("sine-dataset.csv", header=None)
df2 = pd.read_csv("exp-dataset.csv", header=None)
df1.columns = ["Value"]
df2.columns = ["Value"]
df_add = df1.add(df2, fill_value=0)
df_add.to_csv("merged-dataset.csv")

df_add.plot(y="Value")
plt.show()

print("Merging the two trends completed")

# --- Inject seasonal spikes ---
start = rd.randint(0, 1000)
for i in range(0, 6):
    for j in range(start, start + 400):
        df_add.loc[j, "Value"] = df_add["Value"][j] + 5
    start = start + 1500

df_add.plot(y="Value")
plt.show()

print("Seasonal trends incorporated")

# --- Add random noise ---
for i in df_add.index:
    j = rd.randint(0, 7)
    if j == 0:
        df_add.loc[i, "Value"] = df_add["Value"][i] + rd.randint(0, 4)
    if j == 1:
        df_add.loc[i, "Value"] = df_add["Value"][i] + rd.randint(0, 7)
    if j == 2:
        df_add.loc[i, "Value"] = df_add["Value"][i] - rd.randint(0, 5)

df_add.plot(y="Value")
plt.show()
df_add.to_csv("merged-dataset-with-noise-and-seasonal.csv")

# --- Inject point anomalies ---
for i in range(0, 40):
    j = rd.randint(4000, 10000)
    flag = rd.randint(0, 3)
    if flag == 1:
        df_add.loc[j, "Value"] = df_add["Value"][j] + rd.randint(20, 25)
    if flag == 2:
        df_add.loc[j, "Value"] = df_add["Value"][j] - rd.randint(20, 25)

df_add.plot(y="Value")
plt.show()
df_add.to_csv("merged-dataset-with-noise-seasonal-anomaly.csv")

# --- Add datetime index ---
dt_list = []
dt = datetime.datetime(2019, 1, 1)
for i in df_add.index:
    dt_list.append(dt)
    dt = dt + datetime.timedelta(minutes=1)

dt_values = pd.Series(dt_list)
df_add_datetime = df_add
df_add_datetime.insert(loc=0, column="Datetime", value=dt_values)
df_add_datetime.to_csv("merged-dataset-with-noise-and-seasonal(datetime).csv", index=False)

print("Dataset building finished")
