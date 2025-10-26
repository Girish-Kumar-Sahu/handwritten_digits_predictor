import joblib
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Load the saved model
model = joblib.load("mnist_mlp_model.pkl")

# Load and preprocess image
img = Image.open("img.png").convert('L').resize((28, 28))
img_array = np.array(img)

# Invert + Normalize
img_array = 255 - img_array
img_array = img_array / 255.0
img_array = img_array.reshape(1, -1)

# Predict
prediction = model.predict(img_array)
print("Predicted digit:", prediction[0])

# Show result
plt.imshow(img, cmap='gray')
plt.title(f"Predicted: {prediction[0]}")
plt.axis('off')
plt.show()
