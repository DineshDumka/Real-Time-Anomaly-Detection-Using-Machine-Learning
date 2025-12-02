"""
HTM Data Processor
Feeds CSV data into the HTM model for anomaly detection.

Author: Dinesh Dumka
"""

from htm import buildmodel
import csv

newmodel = buildmodel()
inputFile = open("anomalies.csv", "r")
csvReader = csv.reader(inputFile)
next(csvReader)
next(csvReader)

for row in csvReader:
    newmodel.processdata(row)
