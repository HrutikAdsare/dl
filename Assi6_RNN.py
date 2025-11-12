import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. Load IMDB dataset (already preprocessed)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=10000)

# 2. Pad sequences to the same length
x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=200)
x_test = tf.keras.preprocessing.sequence.pad_sequences(x_test, maxlen=200)

# 3. Build Simple RNN model
model = models.Sequential([
    layers.Embedding(input_dim=10000, output_dim=64, input_length=200),
    layers.SimpleRNN(64),                # <-- RNN layer (instead of LSTM)
    layers.Dense(1, activation='sigmoid')
])

# 4. Compile model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 5. Train model
history = model.fit(x_train, y_train, epochs=3, batch_size=128, validation_split=0.1, verbose=1)

# 6. Evaluate model
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

# 7. Plot Accuracy
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Simple RNN Accuracy Curve")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
