from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout , SimpleRNN , GRU , Input
from tensorflow.keras.optimizers import Adam



def build_simple_rnn(input_shape):
  
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(SimpleRNN(100, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(SimpleRNN(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(25, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')

    return model



def build_gru(input_shape):
   
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(GRU(100, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(GRU(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(25, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    
    return model




def build_lstm(input_shape):
 
    model = Sequential()
    model.add(Input(shape=input_shape))
    # First LSTM layer with 100 units, returns sequences for next LSTM
    model.add(LSTM(100, return_sequences=True))
    model.add(Dropout(0.2))  # Dropout to prevent overfitting
    
    # Second LSTM layer with 50 units, returns only last output
    model.add(LSTM(50, return_sequences=False))
    model.add(Dropout(0.2))
    
    # Dense layer after LSTM to improve representation
    model.add(Dense(25, activation='relu'))
    
    # Output layer predicting next day's price
    model.add(Dense(1))
    
    # Compile model with Adam optimizer and mean squared error loss
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    
    return model
