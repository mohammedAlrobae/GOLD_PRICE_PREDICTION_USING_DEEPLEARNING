# in the terminal you have to write  : python .\main.py

# after run the main you have to wait 2-4 minutes to  start the training

import matplotlib.pyplot as plt
from prepare_data import load_data, scale_data, create_sequences, split_data
from model_layers import build_simple_rnn, build_lstm, build_gru
from train_test_model import train_model, test_model

# ========== 1. Load Data ==========
data = load_data('Gold Price.csv')

# Plot Time Series
plt.figure(figsize=(12, 6))
plt.plot(data['Date'], data['Price'], color='gold', label='Gold Price')
plt.title("Daily Gold Price (Time Series)", fontsize=16)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Price", fontsize=12)
plt.legend()
plt.grid(True)
plt.show()

# ========== 2. Scale Data ==========
scaled_data, scaler = scale_data(data)

# ========== 3. Create Sequences ==========
X, y = create_sequences(scaled_data, window_size=60)

# ========== 4. Split Data =========
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

# Input shape for models
input_shape = (X_train.shape[1], X_train.shape[2])

# ========== 5. Build Models ==========
models = {
    "SimpleRNN": build_simple_rnn(input_shape),
    "GRU": build_gru(input_shape),
    "LSTM": build_lstm(input_shape)
}

# ========== 6 & 7. Train and Test Models ==========
results = {} 

for name, model in models.items():
    print(f"\n=== Training {name} ===")
    model, history = train_model(
        model,
        X_train, y_train,
        X_val, y_val,
        model_name=f"{name.lower()}_best.h5",
        epochs=70,
        batch_size=32,
        patience=15
    )


    print(f"\n--- Testing {name} ---")
    mse, r2 = test_model(model, X_test, y_test, model_name=name, save_plot=True)
    
  
    results[name] = {"MSE": mse, "R2": r2}

# ========== 8. Compare Results ==========
print("\n=== Comparison ===")
for name, metrics in results.items():
    print(f"{name}: MSE={metrics['MSE']:.4f}, R2={metrics['R2']:.4f}")

