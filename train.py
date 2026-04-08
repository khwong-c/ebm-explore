import torch
import torch.optim as optim
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from ebm_model import EBM, langevin_dynamics
import matplotlib.pyplot as plt

def train_ebm(batch_size=64, epochs=10, lr=1e-3, ldr_step_size=0.01, ldr_steps=10):
    # 1. Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data Preparation (MNIST)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1)) # Flatten for MLP
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 3. Model Initialization
    # MNIST is 28x28 = 784
    input_dim = 784
    hidden_dim = 512
    model = EBM(input_dim, hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"Starting EBM training. Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 4. Training Loop
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            optimizer.zero_grad()

            # --- Positive Phase (Real Data) ---
            # We want to minimize energy for real data: E(x_real)
            energy_pos = model(data)
            loss_pos = energy_pos.mean()

            # --- Negative Phase (Generated Data via Langevin Dynamics) ---
            # Start Langevin from the real data (Contrastive Divergence style)
            x_fake = langevin_dynamics(model, data, step_size=ldr_step_size, num_steps=ldr_steps)
            energy_neg = model(x_fake)
            loss_neg = -energy_neg.mean()

            # --- Total Loss ---
            # Loss = E(x_real) - E(x_fake)
            loss = loss_pos + loss_neg
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        print(f"==> Epoch {epoch+1} Average Loss: {avg_loss:.4f}")

    # 5. Save model
    torch.save(model.state_dict(), "ebm_mnist.pth")
    print("Training complete. Model saved to ebm_mnist.pth")

if __name__ == "__main__":
    train_ebm()
