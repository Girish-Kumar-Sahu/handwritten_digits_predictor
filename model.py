from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
import joblib

# Load MNIST
X, y = fetch_openml('mnist_784', version=1, return_X_y=True)
X = X / 255.0  # Normalize

# Train model
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50, verbose=True)
model.fit(X, y)

# Save model to file
joblib.dump(model, "mnist_mlp_model.pkl")

print("Model saved successfully as mnist_mlp_model.pkl")
