import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from model import NeuralNetwork

# ---------------------------------------------------------
# KONFIGURATION
# ---------------------------------------------------------
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 10  # Wir gönnen uns 10 Runden, dein Mac schafft das locker

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Nutze Hardware: {device}")

# ---------------------------------------------------------
# DATEN
# ---------------------------------------------------------
training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=ToTensor()
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=BATCH_SIZE)

# ---------------------------------------------------------
# NEUES MODELL: CNN (Convolutional Neural Network)
# ---------------------------------------------------------
# jetzt in "import from model import NeuralNetwork"

model = NeuralNetwork().to(device)

# ---------------------------------------------------------
# TRAINING
# ---------------------------------------------------------
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) # Adam ist oft besser als SGD

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * BATCH_SIZE + len(X)
            print(f"Loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test_loop(dataloader, model, loss_fn):
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

if __name__ == "__main__":
    print(f"Starte CNN Training auf {device}...")
    for t in range(EPOCHS):
        print(f"Epoch {t+1}\n-------------------------------")
        train_loop(train_dataloader, model, loss_fn, optimizer)
        test_loop(test_dataloader, model, loss_fn)
    
    torch.save(model.state_dict(), "model.pth")
    print("Neues CNN-Modell gespeichert.")