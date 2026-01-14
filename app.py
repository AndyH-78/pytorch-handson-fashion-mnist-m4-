import torch
import gradio as gr
from torchvision import transforms
from model import NeuralNetwork # Wir importieren unser ausgelagertes Modell

# 1. Setup
device = "mps" if torch.backends.mps.is_available() else "cpu"
LABELS = ["T-Shirt", "Hose", "Pullover", "Kleid", "Mantel",
          "Sandale", "Hemd", "Sneaker", "Tasche", "Stiefel"]

# 2. Modell laden
model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device, weights_only=True))
model.eval()

# 3. Die "Transformations-Pipeline" für echte Bilder
# Wenn du ein Bild hochlädst, müssen wir es so machen wie die Trainingsdaten:
transform_pipeline = transforms.Compose([
    transforms.ToPILImage(),    # Sicherstellen, dass es ein Bild ist
    transforms.Grayscale(num_output_channels=1), # Farbe weg (RGB -> Grau)
    transforms.Resize((28, 28)), # Auf 28x28 Pixel schrumpfen
    transforms.ToTensor(),       # In Zahlen umwandeln
])

# 4. Die Vorhersage-Funktion für die Web-App
def predict_image(img):
    if img is None:
        return None
    
    # Bild vorbereiten
    img_tensor = transform_pipeline(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred = model(img_tensor)
        # Softmax macht aus den Logits schöne Wahrscheinlichkeiten (0 bis 1)
        probabilities = torch.nn.functional.softmax(pred[0], dim=0)
    
    # Gradio erwartet ein Dictionary {Label: Wahrscheinlichkeit}
    return {LABELS[i]: float(probabilities[i]) for i in range(10)}

# 5. Die Benutzeroberfläche bauen
interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy", image_mode="L"), # L = Grayscale Input
    outputs=gr.Label(num_top_classes=3),
    title="Mein Fashion-MNIST KI Modell",
    description="Lade ein Bild eines Kleidungsstücks hoch (oder male eins), und die KI auf deinem M4 Max rät, was es ist."
)

if __name__ == "__main__":
    interface.launch()