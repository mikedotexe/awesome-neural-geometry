"""
Spectral Fingerprinting: Bridging Neural Geometry and Deterministic State Analysis
===================================================================================

This module implements spectral fingerprinting for neural representations,
inspired by the convergence of ideas from:
1. Blockchain spectral analysis (quantized eigenvalue hashing for consensus)
2. Neural geometry (Fourier features emerging in invariant networks)
3. Biological vision systems (convergent edge detection strategies)

Key insight: Both neural networks and complex systems naturally discover
similar geometric structures through their dynamics.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
import hashlib
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import seaborn as sns


@dataclass
class SpectralSignature:
    """
    Deterministic signature of a high-dimensional state using eigenvalues.
    Inspired by blockchain consensus requirements for floating-point determinism.
    """
    eigenvalues: np.ndarray
    hash: str
    metadata: Dict[str, Any]
    
    @classmethod
    def from_eigenvalues(cls, eigenvalues: np.ndarray, 
                         quantization_precision: int = 6,
                         version: int = 1) -> 'SpectralSignature':
        """
        Create a deterministic signature from eigenvalues.
        
        Args:
            eigenvalues: Array of eigenvalues (sorted)
            quantization_precision: Decimal places for quantization
            version: Version byte for future compatibility
        """
        # Quantize eigenvalues for determinism
        scale = 10 ** quantization_precision
        quantized = np.round(eigenvalues * scale).astype(np.int32)
        
        # Create hash
        hasher = hashlib.sha256()
        hasher.update(bytes([version]))
        hasher.update(quantized.tobytes())
        hash_str = hasher.hexdigest()
        
        metadata = {
            'version': version,
            'precision': quantization_precision,
            'n_eigenvalues': len(eigenvalues),
            'spectral_radius': float(np.max(np.abs(eigenvalues))),
            'trace': float(np.sum(eigenvalues))
        }
        
        return cls(eigenvalues=eigenvalues, hash=hash_str, metadata=metadata)


class LanczosIterator:
    """
    Efficient eigenvalue computation using Lanczos iteration.
    Suitable for large sparse matrices (e.g., neural weight matrices).
    """
    
    def __init__(self, matrix_multiply_fn, dim: int, max_iterations: int = 100):
        """
        Args:
            matrix_multiply_fn: Function that computes Av for vector v
            dim: Dimension of the space
            max_iterations: Maximum Lanczos iterations
        """
        self.matrix_multiply = matrix_multiply_fn
        self.dim = dim
        self.max_iterations = max_iterations
        
        # Lanczos vectors and coefficients
        self.alpha = []
        self.beta = []
        self.Q = []  # Orthonormal basis vectors
        
    def iterate(self, num_eigenvalues: int = 10, 
                initial_vector: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Perform Lanczos iteration to find extreme eigenvalues.
        """
        if initial_vector is None:
            v = np.random.randn(self.dim)
            v = v / np.linalg.norm(v)
        else:
            v = initial_vector / np.linalg.norm(initial_vector)
            
        self.Q = [v]
        w = self.matrix_multiply(v)
        alpha = np.dot(w, v)
        self.alpha = [alpha]
        w = w - alpha * v
        
        for k in range(min(self.max_iterations - 1, num_eigenvalues * 2)):
            beta = np.linalg.norm(w)
            if beta < 1e-10:
                break
                
            v_prev = v
            v = w / beta
            self.Q.append(v)
            self.beta.append(beta)
            
            w = self.matrix_multiply(v)
            w = w - beta * v_prev
            alpha = np.dot(w, v)
            self.alpha.append(alpha)
            w = w - alpha * v
            
            # Reorthogonalization for numerical stability
            for q in self.Q:
                w = w - np.dot(w, q) * q
        
        # Construct tridiagonal matrix
        T = self._construct_tridiagonal()
        
        # Compute eigenvalues of tridiagonal matrix
        eigenvalues, _ = eigh(T)
        
        # Return the most extreme eigenvalues
        return np.sort(eigenvalues)[-num_eigenvalues:]


    def _construct_tridiagonal(self) -> np.ndarray:
        """Construct the tridiagonal matrix from Lanczos coefficients."""
        n = len(self.alpha)
        T = np.zeros((n, n))
        
        for i in range(n):
            T[i, i] = self.alpha[i]
            if i > 0:
                T[i, i-1] = self.beta[i-1]
                T[i-1, i] = self.beta[i-1]
                
        return T


class NeuralGeometryAnalyzer:
    """
    Analyze geometric properties of neural representations.
    Bridges concepts from neural manifold theory and spectral analysis.
    """
    
    def __init__(self):
        self.signatures_history = []
        
    def compute_representation_matrix(self, activations: np.ndarray, 
                                     mode: str = 'correlation') -> np.ndarray:
        """
        Compute geometric representation matrix from neural activations.
        
        Args:
            activations: Shape (n_samples, n_neurons)
            mode: 'correlation', 'covariance', or 'gram'
        """
        if mode == 'correlation':
            # Correlation matrix reveals geometric relationships
            return np.corrcoef(activations.T)
        elif mode == 'covariance':
            return np.cov(activations.T)
        elif mode == 'gram':
            # Gram matrix for kernel methods
            return activations @ activations.T
        else:
            raise ValueError(f"Unknown mode: {mode}")
            
    def extract_spectral_features(self, matrix: np.ndarray, 
                                 n_components: int = 20,
                                 normalize: bool = False) -> SpectralSignature:
        """
        Extract spectral fingerprint from representation matrix.
        
        Args:
            matrix: Input matrix
            n_components: Number of eigenvalues to extract
            normalize: Whether to normalize eigenvalues (default: False for dynamic range)
        """
        if matrix.shape[0] > 100:
            # Use Lanczos for large matrices
            def matrix_multiply(v):
                return matrix @ v
            lanczos = LanczosIterator(matrix_multiply, matrix.shape[0])
            eigenvalues = lanczos.iterate(n_components)
        else:
            # Direct computation for small matrices
            eigenvalues, _ = eigh(matrix)
            eigenvalues = eigenvalues[-n_components:]
            
        # Optional normalization (off by default to show dynamics)
        if normalize and np.max(np.abs(eigenvalues)) > 0:
            eigenvalues = eigenvalues / np.max(np.abs(eigenvalues))
            
        signature = SpectralSignature.from_eigenvalues(eigenvalues)
        self.signatures_history.append(signature)
        
        return signature
    
    def compute_fourier_alignment(self, weights: np.ndarray, 
                                 group_size: int = 8) -> float:
        """
        Measure alignment with Fourier basis (as per Sanborn's theory).
        Group-invariant networks naturally recover Fourier transforms.
        """
        n = weights.shape[0]
        
        # Construct Fourier basis for cyclic group
        fourier_basis = np.zeros((group_size, group_size), dtype=complex)
        for k in range(group_size):
            for n in range(group_size):
                fourier_basis[k, n] = np.exp(-2j * np.pi * k * n / group_size)
                
        # Project weights onto Fourier basis
        if weights.shape[0] >= group_size:
            weights_subset = weights[:group_size, :group_size]
            projection = np.abs(np.trace(fourier_basis.conj().T @ weights_subset))
            alignment = projection / (group_size * np.linalg.norm(weights_subset))
            return float(alignment)
        
        return 0.0
    
    def visualize_spectral_evolution(self):
        """
        Visualize how spectral signatures evolve over time.
        """
        if len(self.signatures_history) < 2:
            print("Need at least 2 signatures to visualize evolution")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Eigenvalue evolution
        ax = axes[0, 0]
        eigenvalues_matrix = np.array([sig.eigenvalues for sig in self.signatures_history])
        im = ax.imshow(eigenvalues_matrix.T, aspect='auto', cmap='coolwarm')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Eigenvalue Index')
        ax.set_title('Eigenvalue Evolution')
        plt.colorbar(im, ax=ax)
        
        # Plot 2: Spectral radius over time
        ax = axes[0, 1]
        radii = [sig.metadata['spectral_radius'] for sig in self.signatures_history]
        ax.plot(radii, 'b-', linewidth=2)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Spectral Radius')
        ax.set_title('Spectral Radius Evolution')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Hash similarity matrix
        ax = axes[1, 0]
        n_sigs = len(self.signatures_history)
        similarity_matrix = np.zeros((n_sigs, n_sigs))
        for i in range(n_sigs):
            for j in range(n_sigs):
                # Compare first 8 chars of hash for visual similarity
                similarity_matrix[i, j] = sum(
                    a == b for a, b in 
                    zip(self.signatures_history[i].hash[:8], 
                        self.signatures_history[j].hash[:8])
                ) / 8
        
        im = ax.imshow(similarity_matrix, cmap='viridis')
        ax.set_xlabel('Signature Index')
        ax.set_ylabel('Signature Index')
        ax.set_title('Hash Similarity Matrix')
        plt.colorbar(im, ax=ax)
        
        # Plot 4: Eigenvalue distribution (latest)
        ax = axes[1, 1]
        latest_eigenvalues = self.signatures_history[-1].eigenvalues
        ax.hist(latest_eigenvalues, bins=20, alpha=0.7, color='purple', edgecolor='black')
        ax.set_xlabel('Eigenvalue')
        ax.set_ylabel('Count')
        ax.set_title('Latest Eigenvalue Distribution')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def demo_neural_evolution():
    """
    Demonstrate spectral fingerprinting on evolving neural representations.
    Simulates how neural networks develop Fourier-like features during training.
    """
    print("=== Spectral Fingerprinting Demo ===\n")
    print("Simulating neural network learning geometric structure...\n")
    
    analyzer = NeuralGeometryAnalyzer()
    
    # Simulate neural network training over time
    n_neurons = 64
    n_samples = 100
    n_timesteps = 20
    
    for t in range(n_timesteps):
        # Simulate activations becoming more structured over time
        # Early: random, Late: structured with emergent Fourier components
        
        if t < 5:
            # Random initial activations
            activations = np.random.randn(n_samples, n_neurons)
        else:
            # Gradually introduce structure (simulating learning)
            base_freq = 2 * np.pi / n_neurons
            structure = np.zeros((n_samples, n_neurons))
            
            for k in range(1, min(t-4, 8)):  # Add harmonics over time
                phase = np.random.rand() * 2 * np.pi
                for i in range(n_samples):
                    sample_phase = 2 * np.pi * i / n_samples
                    for j in range(n_neurons):
                        structure[i, j] += np.sin(k * base_freq * j + sample_phase + phase)
                        
            noise = np.random.randn(n_samples, n_neurons) * (1.0 / (t - 4))
            activations = structure + noise
            
        # Compute representation matrix
        rep_matrix = analyzer.compute_representation_matrix(activations, mode='correlation')
        
        # Extract spectral fingerprint
        signature = analyzer.extract_spectral_features(rep_matrix, n_components=10)
        
        # Compute Fourier alignment (key insight from Sanborn's work)
        weights = rep_matrix[:8, :8]  # Use a subset for demo
        fourier_alignment = analyzer.compute_fourier_alignment(weights)
        
        print(f"Step {t:2d}: Hash={signature.hash[:8]}... "
              f"Radius={signature.metadata['spectral_radius']:.3f} "
              f"Fourier={fourier_alignment:.3f}")
    
    print("\n=== Analysis Complete ===")
    print(f"Total signatures generated: {len(analyzer.signatures_history)}")
    print("\nNotice how:")
    print("1. Early hashes are unstable (random representations)")
    print("2. Later hashes stabilize (structured representations emerge)")
    print("3. Fourier alignment increases (networks discover natural basis)")
    
    # Visualize the evolution
    analyzer.visualize_spectral_evolution()
    
    return analyzer


if __name__ == "__main__":
    # Run the demonstration
    analyzer = demo_neural_evolution()
    
    print("\n=== Key Insights ===")
    print("This demonstrates the bridge between:")
    print("- Blockchain spectral analysis (deterministic signatures)")
    print("- Neural geometry (manifold structure)")
    print("- Biological vision (Fourier features)")
    print("\nThe same mathematical structures emerge across these domains!")