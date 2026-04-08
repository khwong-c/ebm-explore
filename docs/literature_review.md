# Literature Review: Energy-Based Models (EBMs)

Energy-Based Models are a class of generative models that define a probability distribution $p_{\theta}(x)$ via an unnormalized energy function $E_{\theta}(x)$. The probability density is given by the Gibbs distribution:
$$p_{\theta}(x) = \frac{e^{-E_{\theta}(x)}}{Z(\theta)}$$
where $Z(\theta) = \int e^{-E_{\theta}(x)} dx$ is the **partition function**.

#### 1. The Fundamental Challenge: The Partition Function
The primary difficulty in training EBMs is that $Z(\theta)$ is usually intractable because it requires integrating over the entire input space. This makes direct maximum likelihood estimation (MLE) impossible.

#### 2. Key Training Algorithms
To bypass $0(Z(\theta))$, several algorithms have been developed:
* **Contrastive Divergence (CD):** Popularized by Hinton, CD approximates the gradient of the log-likelihood by using a short MCMC chain.
* **Stochastic Gradient Langevin Dynamics (SGLD):** A form of Langevin Dynamics that uses the gradient of the energy function to perform sampling. In deep EBMs, this is often used during the training loop to generate "negative" samples (samples from the model distribution) to contrast against "positive" samples (real data).
* **Score Matching:** Instead of modeling the density, this method models the **score function** $\nabla_x \log p_{\theta}(x) = -\nabla_x E_{\theta}(x)$. This avoids $Z(\theta)$ entirely because the gradient of the log-partition function $\nabla_x \log Z(\theta)$ is zero.
* **Noise Contrastive Estimation (NCE):** This transforms the density estimation problem into a binary classification problem: distinguishing real data from a known noise distribution.

#### 3. Modern Deep EBMs
Modern architectures (like those by Du & Mordatch, 2016) use deep neural networks (CNNs or MLPs) as the energy function $E_{\theta}(x)$ and rely on Langevin Dynamics to sample from the model during training.
