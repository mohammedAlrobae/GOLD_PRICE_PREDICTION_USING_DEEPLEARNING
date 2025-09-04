import tensorflow as tf
import os
from sklearn.metrics import mean_squared_error ,r2_score
import matplotlib.pyplot as plt

def train_model(model, X_train, y_train, X_test, y_test,
                model_name="best_model.h5",
                epochs=-1,
                batch_size=-1,
                patience=-1):
   

    # Ensure save directories exist
    os.makedirs("saved_models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    save_path = os.path.join("saved_models", model_name)
    plot_path = os.path.join("plots", f"{model_name.split('.')[0]}_training.png")

    # EarlyStopping to prevent overfitting
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True
    )
    # Reduce learning rate when validation loss stops improving
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=5,
    min_lr=1e-5,
    verbose=1
)
    # Save the best model during training
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=save_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # Train the model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, checkpoint, reduce_lr],
        verbose=1
    )

    print(f"Best model saved at: {save_path}")

    # ================= Visualization =================
    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot Training vs Validation Loss 
    ax.plot(history.history["loss"], label="Train Loss", color="blue")
    ax.plot(history.history["val_loss"], label="Validation Loss", color="orange")

    # Formatting
    ax.set_title(f"Training vs Validation Loss: {model_name.split('_')[0]}")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True)

    # Show & Save
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.show()

    print(f"Training plot saved at: {plot_path}")


    return model, history




def test_model(model, X_test, y_test, model_name="Model", save_plot=True):
  

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate MSE and R²
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Test MSE: {mse}")
    print(f"Test R² Score: {r2}")

    # Plot predictions vs true values
    plt.figure(figsize=(12, 6))
    plt.plot(y_test, label="True Price", color="blue")
    plt.plot(y_pred, label="Predicted Price", color="orange")
    plt.title(f"{model_name} Predictions vs True Prices")
    plt.xlabel("Time Steps")
    plt.ylabel("Scaled Price")
    plt.legend()
    plt.grid(True)

    if save_plot:
        os.makedirs("results_plots", exist_ok=True)
        plot_path = os.path.join("results_plots", f"{model_name}_predictions.png")
        plt.savefig(plot_path)
        print(f"Prediction plot saved at: {plot_path}")

    plt.show()

    return mse, r2
