import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- 1. ROBUST PATH CONFIGURATION (MOVED TO TOP) ---
# We define paths first so we don't get "File Not Found" errors later
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level (..), then into 'dataset', then 'Train'
# IMPORTANT: Check if your folder is named 'Train' or 'train' in your file explorer!
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'dataset', 'Train') 
ASSETS_DIR = os.path.join(SCRIPT_DIR, '..', 'assets')

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5

# --- 2. DATA PREPROCESSING ---
# Fixed missing commas and duplicate validation_split
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,          # Added comma
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    validation_split=0.2      # Removed the duplicate 'True' line
)

print(f"Loading training data from: {DATA_DIR}")

train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

print("Loading validation data...")

val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE), # Added comma
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# --- 3. TRANSFER LEARNING ---

# Base Model
base_model = MobileNetV2(
    weights="imagenet", 
    include_top=False, 
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# Custom Head
x = base_model.output
x = GlobalAveragePooling2D()(x)     # Fixed Name (was GlobalAveragePooling)
x = Dense(128, activation="relu")(x) # Fixed Logic: Added (x) to connect the layer
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- 4. TRAINING ---
print("STARTING TRAINING...")
model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    epochs=EPOCHS
)

# --- 5. EXPORT ---
print("Exporting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Create assets folder if it doesn't exist
if not os.path.exists(ASSETS_DIR):
    os.makedirs(ASSETS_DIR) # Fixed typo: makedir -> makedirs

save_path = os.path.join(ASSETS_DIR, 'mask_model.tflite')

with open(save_path, 'wb') as f:
    f.write(tflite_model)
    
print(f'Success! Model saved to {save_path}')
print(f"Class Indices: {train_generator.class_indices}")
