import torch
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from ebm_model import EBM
import matplotlib.pyplot as plt
import os

def evaluate_ebm(model_path="ebm_mnist.pth", num_samples_per_digit=1):
    # 1. Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data Preparation (MNIST Test Set)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.view(-1)) # Flatten for MLP
    ])

    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    # 3. Model Initialization
    input_dim = 784
    hidden_dim = 512
    model = EBM(input_dim, hidden_dim).to(device)

    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found. Please run train.py first.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Model loaded from {model_path}")

    # 4. Selection Logic: Find samples for every digit (0-9)
    samples_to_eval = []
    digits_found = set()

    for i in range(len(test_dataset)):
        img, label = test_dataset[i]
        if label not in digits_found:
            samples_to_eval.append((img, label))
            digits_found.add(label)
            if len(digits_found) == 10:
                break

    print(f"Found {len(samples_to_eval)} samples to evaluate (one for each digit).")

    # 5. Evaluation and Visualization
    # We will use a 3x5 grid to accommodate 10 digits + 5 corrupted samples
    plt.figure(figsize=(15, 8))

    # Combine real samples and corrupted samples
    all_samples = []

    # Add the 10 real digits
    for img_tensor, label in samples_to_eval:
        all_samples.append((img_tensor, label, "Real"))

    # Generate 5 corrupted samples
    for i in range(5):
        # Start with a base (e.g., a random blank or zero image)
        corrupted_img = torch.zeros((784,))

        # Add noise component
        noise_intensity = 0.5 * (i + 1) / 5.0 # Increasing noise
        corrupted_img += torch.randn_like(corrupted_img) * noise_intensity

        # Add stripes component
        # Create vertical stripes
        stripes = torch.zeros((784,))
        for col in range(0, 28, 2):
            stripe_indices = torch.arange(col, col + 1) + torch.arange(0, 28) * 28
            corrupted_img[stripe_indices] += 0.5

        all_samples.append((corrupted_img, -1, f"Corrupted {i+1}"))

    for idx, (img_tensor, label, type_label) in enumerate(all_samples):
        # Prepare input
        input_data = img_tensor.unsqueeze(0).to(device) # Add batch dimension

        # Compute Energy
        with torch.no_grad():
            energy_val = model(input_data).item()

        # Reshape for visualization (1, 784) -> (28, 28)
        img_viz = img_tensor.view(28, 28).cpu()

        # Plotting (3 rows, 5 columns)
        plt.subplot(3, 5, idx + 1)
        plt.imshow(img_viz, cmap='gray')
        title = f"{type_label}\nL: {label if label != -1 else 'N/A'}\nE: {energy_val:.4f}"
        plt.title(title, fontsize=9)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig("evaluation_results.png")
    print("Evaluation complete. Results saved to evaluation_results.png")
    plt.show()

if __name__ == "__main__":
    # I will fix the logic error in the script during the write process.
    evaluate_ebm()
