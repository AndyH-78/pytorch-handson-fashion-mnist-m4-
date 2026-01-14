import torch
from torch import nn
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
from model import NeuralNetwork

# 1. Die Hardware wählen
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 2. Die Labels (für schöne Textausgabe)
labels_map = {
    0: "T-Shirt", 1: "Hose", 2: "Pullover", 3: "Kleid", 4: "Mantel",
    5: "Sandale", 6: "Hemd", 7: "Sneaker", 8: "Tasche", 9: "Stiefel",
}

# 3. Der Bauplan (Muss exakt gleich sein wie beim Training!)
# ---------------------------------------------------------
# NEUES MODELL: CNN (Convolutional Neural Network)
# ---------------------------------------------------------
# jetzt in "from model import NeuralNetwork"

model = NeuralNetwork().to(device)

def predict():
    # --- A. Testdaten laden (wir brauchen nur ein Bild) ---
    test_data = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=ToTensor()
    )

    # --- B. Das Modell wiederherstellen ---
    print("Lade Modell von 'model.pth'...")
    model = NeuralNetwork().to(device)
    
    # Hier laden wir die gespeicherten Gewichte in das Modell
    model.load_state_dict(torch.load("model.pth", weights_only=True))
    
    # WICHTIG: In den Eval-Modus schalten (deaktiviert Dropout etc.)
    model.eval()

    # --- C. Ein zufälliges Bild aussuchen ---
    sample_idx = torch.randint(len(test_data), size=(1,)).item()
    img, label = test_data[sample_idx]

    # Das Bild muss auf den Chip (MPS) und braucht eine Extra-Dimension für den Batch
    # Aus Form (1, 28, 28) wird (1, 1, 28, 28)
    img_tensor = img.unsqueeze(0).to(device)

    # --- D. Vorhersage ---
    with torch.no_grad(): # Kein Lernen, nur Rechnen
        pred = model(img_tensor)
        
        # Welches Neuron hat am lautesten geschrien? (Höchster Wert)
        predicted_idx = pred.argmax(1).item()
        confidence = pred.softmax(1).max().item() * 100 # Wie sicher ist sich das Netz?

    # --- E. Ergebnis anzeigen ---
    expected = labels_map[label]
    predicted = labels_map[predicted_idx]
    
    print(f"\n-----------------------------")
    print(f"Echtes Label: {expected}")
    print(f"KI Vorhersage: {predicted}")
    print(f"Sicherheit: {confidence:.2f}%")
    print(f"-----------------------------")

    # Bild plotten
    plt.title(f"KI sagt: {predicted} ({confidence:.0f}%) | Echt: {expected}")
    plt.imshow(img.squeeze(), cmap="gray")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    predict()