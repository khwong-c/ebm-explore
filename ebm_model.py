import torch
import torch.nn as nn
import torch.nn.functional as F

class EBM(nn.Module):
    """
    A simple Energy-Based Model using a Neural Network as the energy function.
    """
    def __init__(self, input_dim, hidden_dim=256):
        super(EBM, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        """
        Computes the energy E(x) for a given input x.
        """
        # Flatten input if it's an image (e.g., MNIST)
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)

def langevin_dynamics(model, x_start, step_size, num_steps, epsilon=1e-4):
    """
    Performs Stochastic Gradient Langevin Dynamics (SGLD) to sample from the EBM.

    Args:
        model: The EBM model.
        x_start: The starting point for the Langevin chain (usually a real data sample).
        step_size: The step size (learning rate) for the Langevin update.
        num_latent_steps: Number of Langevin steps to take.
        epsilon: Noise scale.

    Returns:
        The final sample after num_steps.
    """
    x = x_start.clone().detach().requires_grad_(True)

    for _ in range(num_steps):
        # Compute energy and its gradient w.r.t. x
        energy = model(x)
        grad = torch.autograd.grad(energy.sum(), x, create_graph=True)[0]

        # Langevin update: x = x - step_size * grad + noise
        noise = torch.randn_like(x) * epsilon
        x = x - step_size * grad + noise
        x = x.detach().requires_grad_(True)

    return x
