import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

labels = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

model_filepath = "cifar10_model.keras"

FORCE_TRAINING = False


(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()


x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

if FORCE_TRAINING or not os.path.exists(model_filepath):

    # Data augmentation
    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1)
    ])

    # CNN architecture
    model = models.Sequential([

        layers.Input(shape=(32, 32, 3)),

        augmentation,

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),

        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Callbacks
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )

    # Train
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=60,
        batch_size=64,
        callbacks=[early_stop, reduce_lr]
    )

    # Save model
    model.save(model_filepath)

    print("Training completed!")

else:
    model = tf.keras.models.load_model(model_filepath)

# Evaluate on test data
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Predict an image
img = 1

pred = model.predict(x_test[img:img+1], verbose=0)

predicted_class = np.argmax(pred[0])
actual_class = y_test[img][0]

plt.imshow(x_test[img])
plt.title(
    f"Actual: {labels[actual_class]}\n"
    f"Predicted: {labels[predicted_class]} "
    f"({np.max(pred[0]) * 100:.2f}%)"
)
plt.axis("off")
plt.show()
