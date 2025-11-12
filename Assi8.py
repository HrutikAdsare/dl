import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import TensorBoard

# 1️⃣ Load and preprocess data
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1,28*28).astype('float32') / 255.0
x_test = x_test.reshape(-1,28*28).astype('float32') / 255.0

# 2️⃣ Build a simple dense model
def build_model():
    model = models.Sequential([
        layers.Dense(64, activation='relu', input_shape=(784,)),
        layers.Dense(10, activation='softmax')
    ])
    return model

# 3️⃣ Hyperparameters to test
learning_rates = [0.001, 0.0001]
batch_sizes = [32, 64]

for lr in learning_rates:
    for batch in batch_sizes:
        print(f"🔹 Training with lr={lr}, batch={batch}")

        model = build_model()
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        
        log_dir = f"logs/lr{lr}_b{batch}"
        tensorboard_cb = TensorBoard(log_dir=log_dir)

        model.fit(x_train, y_train,
                  epochs=3,
                  batch_size=batch,
                  validation_data=(x_test, y_test),
                  callbacks=[tensorboard_cb],
                  verbose=1)

# 4️⃣ View in TensorBoard
# %tensorboard --logdir logs
