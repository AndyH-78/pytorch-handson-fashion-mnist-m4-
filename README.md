# 👕 Fashion-MNIST Classification with PyTorch & MPS

A hands-on Deep Learning project exploring image classification using **PyTorch** on Apple Silicon hardware (M4 Max). This project implements a **Convolutional Neural Network (CNN)** to classify fashion items from the Fashion-MNIST dataset, achieving ~91% accuracy.

It includes a training pipeline, a CLI inference tool, and an interactive web interface.

## 🚀 Features

*   **Apple Silicon Optimization:** Utilizes Metal Performance Shaders (`mps`) for hardware-accelerated training on Mac (M1/M2/M3/M4).
*   **CNN Architecture:** Implements a custom Convolutional Neural Network from scratch.
*   **Modern Tooling:** Uses `uv` for fast Python package and environment management.
*   **Interactive Demo:** Includes a **Gradio** web app to test the model with uploaded images or drawings.

## 📂 Project Structure

Here is an overview of the files in this repository:

| File | Description |
| :--- | :--- |
| **`model.py`** | Defines the Neural Network architecture (CNN). This is the "blueprint" used by all other scripts. |
| **`main.py`** | The training script. It downloads data, trains the model over multiple epochs, tracks loss/accuracy, and saves the weights to `model.pth`. |
| **`app.py`** | A web application using **Gradio**. Allows users to upload images or draw sketches to test the AI in the browser. |
| **`predict.py`** | A simple CLI script that loads the trained model, picks a random test image, and displays the prediction using Matplotlib. |
| **`model.pth`** | (Generated) The saved model weights after training. |
| **`pyproject.toml`** | Configuration file for dependencies and the Python environment (managed by `uv`). |

## 🛠️ Setup & Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

1.  **Clone the repository** (if applicable):
    ```bash
    git clone <your-repo-url>
    cd pytorch-handson
    ```

2.  **Install dependencies**:
    `uv` will automatically create the virtual environment and install locked versions.
    ```bash
    uv sync
    ```

## 🏃‍♂️ Usage

### 1. Train the Model
Train the CNN on the Fashion-MNIST dataset. On an M4 Max, this takes only a few seconds per epoch.
```bash
uv run main.py

utput: Saves the trained weights to model.pth.

2. Interactive Web Demo
Launch the Gradio interface to test the model with your own images.

code
Bash
uv run app.py
Open the local URL displayed in the terminal (e.g., http://127.0.0.1:7860).

3. Quick Prediction Test
Run a quick test on a random sample from the test dataset.

code
Bash
uv run predict.py
🧠 Model Architecture
The model is a Convolutional Neural Network (CNN) consisting of:

2 Convolutional Blocks: Each with Conv2d, ReLU activation, and MaxPool2d.
Classifier Head: Flatten layer, fully connected Dense layers, and Dropout (to prevent overfitting).
Input: 28x28 Grayscale images.
Output: Probabilities for 10 classes (T-Shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot).
Created as a hands-on learning project.