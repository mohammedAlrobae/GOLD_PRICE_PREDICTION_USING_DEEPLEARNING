# Gold Price Prediction using Deep Learning

This project demonstrates the use of **Deep Learning models** to predict daily gold prices. The main goal is to explore and compare different sequential models—**SimpleRNN, GRU, and LSTM**—for forecasting financial time series data.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Dependencies](#dependencies)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Models & Training](#models--training)
- [Results](#results)
- [Next Steps](#next-steps)
- [License](#license)

---

## Project Overview
The objective of this project is to:
- Predict the next day’s gold price based on historical prices and market features.
- Compare performance of **SimpleRNN**, **GRU**, and **LSTM** models.
- Evaluate models using **Mean Squared Error (MSE)** and **R² Score**.
- Provide insights into the effectiveness of different sequential models for time-series prediction.

---

## Dataset
The dataset used is `Gold Price.csv` and contains historical gold prices with the following columns:

- **Date**: Trading day
- **Price**: Closing price
- **Open**: Opening price
- **High**: Highest price
- **Low**: Lowest price
- **Volume**: Trading volume

**Steps performed on the data:**
1. Sorted by date.
2. Normalized using **MinMaxScaler**.
3. Created sequences with a window size of 60 days to predict the next day price.
4. Split into **train (80%)**, **validation (10%)**, and **test (10%)** sets.

---

## Dependencies
Make sure to install the following Python packages:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow
