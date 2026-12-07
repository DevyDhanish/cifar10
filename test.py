from PIL import Image
import numpy as np
import tensorflow as tf

img = Image.open(" ").convert("RGB")

labels = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

img = img.resize((32, 32))

img_array = np.array(img, dtype=np.float32) / 255.0   # normalizing

img_array = np.expand_dims(img_array, axis=0)   # making it (1, 32, 32, 3)

model = tf.keras.models.load_model("cifar10_model.keras")

prediction = model.predict(img_array)

predicted_class = np.argmax(prediction[0])

print(labels[predicted_class])
print("Confidence:", np.max(prediction[0]) * 100, "%")