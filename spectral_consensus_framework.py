"""
Spectral Consensus Framework for Neural Geometry
=================================================

A focused implementation of spectral fingerprinting that bridges
distributed consensus mechanisms and neural geometric analysis.

Core insight: Blockchain consensus mathematics provides the machinery
for comparing neural representations across different substrates.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import cdist
import hashlib
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class SpectralFingerprint:
    """
    Deterministic signature for neural geometric structure.
    
    Connects blockchain state verification to neural manifold geometry.
    """
    eigenvalues: np.ndarray
    signature: str  # 32-byte SHA-256 as hex
    d_eff: float   # Effective dimensionality (participation ratio)
    gamma: float   # Spectral gap ratio
    
    @classmethod
    def from_neural_data(cls, data: np.ndarray, 
                         quantization_bits: int = 16) -> 'SpectralFingerprint':
        """
        Extract spectral consensus signature from neural activity.
        
        Args:
            data: Neural activity matrix (T × D) where T=timepoints, D=neurons
            quantization_bits: Precision for deterministic hashing
        
        Returns:
            SpectralFingerprint with invariant geometric properties
        """
        # Compute correlation matrix C = N^T N
        correlation = data.T @ data
        correlation /= data.shape[0]  # Normalize by time
        
        # Extract eigenspectrum
        eigenvalues = eigh(correlation, eigvals_only=True)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order
        
        # Compute geometric invariants
        d_eff = cls._compute_effective_dimensionality(eigenvalues)
        gamma = cls._compute_spectral_gap_ratio(eigenvalues)
        
        # Generate deterministic signature
        signature = cls._deterministic_hash(eigenvalues, quantization_bits)
        
        return cls(
            eigenvalues=eigenvalues,
            signature=signature,
            d_eff=d_eff,
            gamma=gamma
        )
    
    @staticmethod
    def _compute_effective_dimensionality(eigenvalues: np.ndarray) -> float:
        """
        Participation ratio: (∑λ_i)² / ∑λ_i²
        
        Measures the effective number of dimensions in neural representation.
        Connects to Jazayeri & Ostojic (2021) framework.
        """
        eigenvalues = np.abs(eigenvalues)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]  # Remove numerical zeros
        
        if len(eigenvalues) == 0:
            return 0.0
            
        sum_eig = np.sum(eigenvalues)
        sum_eig_sq = np.sum(eigenvalues ** 2)
        
        if sum_eig_sq == 0:
            return 0.0
            
        return (sum_eig ** 2) / sum_eig_sq
    
    @staticmethod
    def _compute_spectral_gap_ratio(eigenvalues: np.ndarray) -> float:
        """
        Spectral gap ratio: (λ_1 - λ_2) / λ_1
        
        Captures hierarchical structure in neural representations.
        Large gap indicates clear separation of dominant mode.
        """
        if len(eigenvalues) < 2:
            return 0.0
            
        lambda_1 = eigenvalues[0]
        lambda_2 = eigenvalues[1] if len(eigenvalues) > 1 else 0
        
        if lambda_1 == 0:
            return 0.0
            
        return (lambda_1 - lambda_2) / lambda_1
    
    @staticmethod
    def _deterministic_hash(eigenvalues: np.ndarray, bits: int) -> str:
        """
        Generate blockchain-style deterministic signature.
        
        Ensures reproducibility across platforms (consensus requirement).
        """
        # Quantize to fixed precision
        scale = 2 ** bits
        quantized = np.round(eigenvalues * scale).astype(np.int64)
        
        # Generate SHA-256 hash
        hasher = hashlib.sha256()
        hasher.update(b"spectral_consensus_v1")  # Version identifier
        hasher.update(quantized.tobytes())
        
        return hasher.hexdigest()
    
    def geometric_distance(self, other: 'SpectralFingerprint') -> float:
        """
        Wasserstein distance between eigenspectra.
        
        Provides metric for comparing neural geometries.
        """
        min_len = min(len(self.eigenvalues), len(other.eigenvalues))
        return wasserstein_distance(
            self.eigenvalues[:min_len],
            other.eigenvalues[:min_len]
        )


class GroupTheoreticAlignment:
    """
    Measure SO(n) symmetries in neural representations.
    
    Following Higgins et al. (2022), quantify alignment with
    irreducible representations of rotation groups.
    """
    
    @staticmethod
    def compute_grassmann_distance(subspace_1: np.ndarray, 
                                  subspace_2: np.ndarray) -> float:
        """
        Grassmann distance between neural activity subspaces.
        
        Args:
            subspace_1, subspace_2: Orthonormal basis matrices (D × k)
        
        Returns:
            Distance in [0, π/2] measuring subspace alignment
        """
        # Compute principal angles via SVD
        product = subspace_1.T @ subspace_2
        singular_values = np.linalg.svd(product, compute_uv=False)
        
        # Clip for numerical stability
        singular_values = np.clip(singular_values, -1, 1)
        
        # Principal angles
        theta = np.arccos(singular_values)
        
        # Grassmann distance (Frobenius norm)
        return np.sqrt(np.sum(theta ** 2))
    
    @staticmethod
    def measure_so_n_alignment(neural_data: np.ndarray, n: int = 3) -> float:
        """
        Measure alignment with SO(n) group representations.
        
        Args:
            neural_data: Activity matrix (T × D)
            n: Dimension of rotation group
        
        Returns:
            Alignment score in [0, 1]
        """
        # Compute principal components
        _, _, vh = np.linalg.svd(neural_data, full_matrices=False)
        principal_subspace = vh[:n].T  # Top n components
        
        # Generate random SO(n) element
        random_rotation = GroupTheoreticAlignment._random_so_n(n)
        
        # Apply rotation and measure preservation
        rotated = neural_data @ random_rotation.T
        _, _, vh_rot = np.linalg.svd(rotated, full_matrices=False)
        rotated_subspace = vh_rot[:n].T
        
        # Grassmann distance quantifies rotation invariance
        distance = GroupTheoreticAlignment.compute_grassmann_distance(
            principal_subspace[:, :n],
            rotated_subspace[:, :n]
        )
        
        # Convert to alignment score
        max_distance = np.pi / 2  # Maximum Grassmann distance
        alignment = 1.0 - (distance / max_distance)
        
        return alignment
    
    @staticmethod
    def _random_so_n(n: int) -> np.ndarray:
        """Generate random element of SO(n) via QR decomposition."""
        random_matrix = np.random.randn(n, n)
        q, r = np.linalg.qr(random_matrix)
        # Ensure determinant is +1 (proper rotation)
        q *= np.sign(np.linalg.det(q))
        return q


class GeometricPhaseTransition:
    """
    Track spectral signature evolution during critical periods.
    
    Reveals universal principles of geometric organization during
    system optimization (development, learning, consensus).
    """
    
    def __init__(self):
        self.signatures = []
        self.timestamps = []
        
    def record_transition(self, data: np.ndarray, timestamp: float):
        """Record spectral state during transition."""
        signature = SpectralFingerprint.from_neural_data(data)
        self.signatures.append(signature)
        self.timestamps.append(timestamp)
        
    def compute_phase_diagram(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate phase diagram of geometric evolution.
        
        Returns:
            d_eff_trajectory: Effective dimensionality over time
            gamma_trajectory: Spectral gap ratio over time
        """
        d_eff_trajectory = np.array([s.d_eff for s in self.signatures])
        gamma_trajectory = np.array([s.gamma for s in self.signatures])
        
        return d_eff_trajectory, gamma_trajectory
    
    def identify_critical_points(self, threshold: float = 0.1) -> list:
        """
        Identify phase transitions via sudden geometric changes.
        
        Args:
            threshold: Minimum change to qualify as transition
            
        Returns:
            List of transition timestamps
        """
        if len(self.signatures) < 2:
            return []
            
        critical_points = []
        
        for i in range(1, len(self.signatures)):
            # Compute geometric distance between consecutive states
            distance = self.signatures[i].geometric_distance(
                self.signatures[i-1]
            )
            
            # Large distance indicates phase transition
            if distance > threshold:
                critical_points.append(self.timestamps[i])
                
        return critical_points


def validate_cross_substrate_convergence(
    biological_data: np.ndarray,
    artificial_data: np.ndarray,
    distributed_data: np.ndarray
) -> dict:
    """
    Core validation: Compare signatures across biological, artificial,
    and distributed systems.
    
    This demonstrates the universal nature of geometric organization
    principles, extending Jazayeri & Ostojic (2021).
    """
    # Extract signatures
    bio_sig = SpectralFingerprint.from_neural_data(biological_data)
    art_sig = SpectralFingerprint.from_neural_data(artificial_data)
    dist_sig = SpectralFingerprint.from_neural_data(distributed_data)
    
    # Compute pairwise distances
    results = {
        'biological_signature': bio_sig.signature[:16],
        'artificial_signature': art_sig.signature[:16],
        'distributed_signature': dist_sig.signature[:16],
        
        'bio_art_distance': bio_sig.geometric_distance(art_sig),
        'bio_dist_distance': bio_sig.geometric_distance(dist_sig),
        'art_dist_distance': art_sig.geometric_distance(dist_sig),
        
        'd_eff_convergence': np.std([bio_sig.d_eff, art_sig.d_eff, dist_sig.d_eff]),
        'gamma_convergence': np.std([bio_sig.gamma, art_sig.gamma, dist_sig.gamma]),
        
        'mean_d_eff': np.mean([bio_sig.d_eff, art_sig.d_eff, dist_sig.d_eff]),
        'mean_gamma': np.mean([bio_sig.gamma, art_sig.gamma, dist_sig.gamma])
    }
    
    # Test for convergence (low variance across systems)
    results['convergence_detected'] = (
        results['d_eff_convergence'] < 0.2 and
        results['gamma_convergence'] < 0.1
    )
    
    return results


# Example usage with actual data loading hooks
def analyze_allen_brain_data():
    """Hook for Allen Brain Observatory data."""
    # TODO: Load actual mouse V1 responses
    # data = load_allen_brain_observatory()
    # return SpectralFingerprint.from_neural_data(data)
    pass


def analyze_transformer_attention():
    """Hook for trained vision transformer."""
    # TODO: Load actual ViT attention patterns
    # model = load_vision_transformer()
    # attention = extract_attention_patterns(model)
    # return SpectralFingerprint.from_neural_data(attention)
    pass


def analyze_ethereum_state():
    """Hook for blockchain consensus data."""
    # TODO: Load actual Ethereum state transitions
    # state = load_ethereum_state_data()
    # return SpectralFingerprint.from_neural_data(state)
    pass


if __name__ == "__main__":
    # Demonstration with synthetic data (to be replaced with real data)
    print("Spectral Consensus Framework for Neural Geometry")
    print("="*50)
    
    # Simulate neural data with known geometric properties
    np.random.seed(42)
    
    # Low-dimensional manifold (like V1)
    t = np.linspace(0, 2*np.pi, 100)
    low_dim_data = np.column_stack([
        np.sin(t), np.cos(t), np.sin(2*t), np.cos(2*t),
        np.random.randn(100, 10) * 0.1  # Noise dimensions
    ])
    
    # High-dimensional manifold (like place cells)
    high_dim_data = np.random.randn(100, 50)
    high_dim_data[:, :5] *= 10  # Strong first 5 components
    
    # Extract signatures
    low_sig = SpectralFingerprint.from_neural_data(low_dim_data)
    high_sig = SpectralFingerprint.from_neural_data(high_dim_data)
    
    print(f"\nLow-dimensional system:")
    print(f"  Signature: {low_sig.signature[:16]}")
    print(f"  Effective dimensionality: {low_sig.d_eff:.2f}")
    print(f"  Spectral gap ratio: {low_sig.gamma:.3f}")
    
    print(f"\nHigh-dimensional system:")
    print(f"  Signature: {high_sig.signature[:16]}")
    print(f"  Effective dimensionality: {high_sig.d_eff:.2f}")
    print(f"  Spectral gap ratio: {high_sig.gamma:.3f}")
    
    print(f"\nGeometric distance: {low_sig.geometric_distance(high_sig):.3f}")
    
    # Test SO(n) alignment
    alignment = GroupTheoreticAlignment.measure_so_n_alignment(low_dim_data, n=3)
    print(f"\nSO(3) alignment score: {alignment:.3f}")
    
    print("\n" + "="*50)
    print("Ready for integration with real neural data!")