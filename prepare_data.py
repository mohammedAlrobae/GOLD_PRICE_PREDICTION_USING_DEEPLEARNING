import pandas as pd
import numpy as np
from sklearn.preprocessing import  MinMaxScaler 


def load_data(filepath):
    """
    loadind CSV and show some details 
    """
    data = pd.read_csv(filepath)
    data['Date'] = pd.to_datetime(data['Date'])
    data = data.sort_values('Date')  #asc sorting 
    data.reset_index(drop=True, inplace=True)
    print(data.head())
    print(data.info())
    return data

def scale_data(data, feature_columns=['Price', 'Open', 'High', 'Low', 'Volume']):
    """
    Normalizing the features using Min-Max Scaling
    """
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(data[feature_columns])
    return scaled_features, scaler


def create_sequences(scaled_data, window_size=60):

    # window_size: number of past days (rows , samples ...)
  
    X, y = [], []
    for i in range(len(scaled_data) - window_size):

        # Take 'window_size' consecutive days as input

        X.append(scaled_data[i:i+window_size])

        # The target is the next day's price  (price column)

        y.append(scaled_data[i+window_size, 0])
    
    # Convert lists to numpy arrays
    return np.array(X), np.array(y)


def split_data(X, y, train_size=0.8, val_size=0.1):

    num_samples = len(X)
    
    # Calculate indices for splitting
    train_end = int(num_samples * train_size)
    val_end = int(num_samples * (train_size + val_size))
    
    # Split the data (no shuffling for time series)
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    
    return X_train, X_val, X_test, y_train, y_val, y_test
