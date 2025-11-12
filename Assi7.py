import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Load Pretrained Model (VGG16)
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(150,150,3))

# 2. Freeze the base model
for layer in base_model.layers:
    layer.trainable = False

# 3. Add your own classifier
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # binary classification
])

# 4. Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 5. Prepare Data
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = train_datagen.flow_from_directory(
    r'C:\Users\Asus\OneDrive\Desktop\Deep Learning Lab\animals',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    r'C:\Users\Asus\OneDrive\Desktop\Deep Learning Lab\animals',
    target_size=(150,150),
    batch_size=16,
    class_mode='binary',
    subset='validation'
)

# 6. Train the model
model.fit(train_data, epochs=3, validation_data=val_data)

# 7. Fine-tune (unfreeze last few layers)
for layer in base_model.layers[-4:]:
    layer.trainable = True

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(train_data, epochs=2, validation_data=val_data)

# 8. Evaluate
loss, acc = model.evaluate(val_data)
print(f"✅ Validation Accuracy: {acc*100:.2f}%")
