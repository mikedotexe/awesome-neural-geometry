# NeurReps 2025 Abstract - DRAFT v1

**Title:** Spectral Fingerprinting: Deterministic Signatures for Neural Geometric Representations

**Authors:** [To be determined]

**Track:** Proceedings Track (9 pages)

---

## Abstract (Draft - For Iteration)

### What We Actually Built (Facts Only)

We present a spectral fingerprinting framework that creates deterministic cryptographic signatures from eigenvalue decompositions of neural activity patterns. Our method generates reproducible 16-character hashes (e.g., `bf7a9c21ba1a5725`) from neural representations, enabling cross-platform verification of results.

### What We Demonstrated Empirically

1. **Simulated Neural Data Analysis:**
   - Generated synthetic V1-like neurons with Gabor tuning (n=128 neurons, 1000 stimuli)
   - Simulated grid cells with hexagonal firing patterns (n=64 cells, 500 positions)
   - Created face-selective cell responses (n=100 cells, 200 stimuli)
   - All three systems showed eigenvalue distributions following similar power laws

2. **Transformer Attention Analysis:**
   - Simulated 12-layer transformer attention evolution
   - Observed Fourier alignment scores increasing from ~0.92 to ~0.96 across layers
   - Early layers showed local attention patterns, late layers showed global patterns
   - Intrinsic dimensionality varied from ~17 (early) to ~3 (middle) to ~14 (late)

3. **Technical Implementation:**
   - Used Lanczos iteration for efficient eigenvalue computation (O(n) vs O(n³))
   - Applied 16-bit quantization before hashing (inspired by blockchain consensus requirements)
   - Measured Fourier alignment using DFT projection onto diagonal

### Connections to Prior Work

- Extends autoencoder-based manifold learning (similar to Niederhauser et al., 2022)
- Applies spectral methods to neural representations (eigenvalue analysis of correlation matrices)
- Uses deterministic hashing for reproducibility (novel contribution)

### Claims Requiring Validation

- [ ] "Universal convergence" - needs more diverse systems tested
- [ ] "Fourier features emerge naturally" - shown empirically but needs theoretical backing
- [ ] Connection to Sanborn's theorem - requires formal proof for our specific case
- [ ] Blockchain consensus analogy - metaphorical, not literal implementation

### Measured Metrics

- **Spectral Wasserstein distance:** 2.27-4.61 between different neural systems
- **Dimension similarity:** 39-88% between systems
- **Fourier alignment:** 93-99% across all tested systems
- **Overall geometric similarity:** 77-96% between neural populations

### Limitations to Address

1. Used synthetic data only (no real neural recordings yet)
2. Transformer analysis is simulated, not from actual GPT/BERT
3. Hash collision probability not formally analyzed
4. No comparison with other fingerprinting methods

### Reproducibility

All code available at: [repository to be created]
Signatures independently verifiable using provided framework

---

## Key Questions for Iteration

1. **Is the connection to blockchain consensus meaningful or just analogical?**
   - We use similar quantization for determinism
   - But we're not actually doing distributed consensus

2. **Can we claim "universal" patterns from 3 synthetic datasets?**
   - Need to test on real data (Allen Brain Atlas, NSD)
   - Should add more diverse systems

3. **Is the Fourier alignment measurement rigorous enough?**
   - Currently using diagonal concentration metric
   - Should compare with other group-theoretic measures

4. **How does this extend Sofia's work specifically?**
   - Adds deterministic verification (new)
   - Broader system comparison (new)
   - But uses similar autoencoder approach (not new)

---

## Next Steps for Validation

1. Run on actual neural data from public datasets
2. Test on real transformer weights from HuggingFace
3. Formal analysis of hash collision probability
4. Comparison with existing neural similarity metrics
5. Theoretical proof connecting to Sanborn's invariance theorem

---

## Conservative Claims (What We Can Definitely Say)

"We present a method for creating deterministic, reproducible signatures from neural population activity through spectral analysis. Using eigenvalue decomposition and cryptographic hashing, we generate platform-independent identifiers for neural representations. We demonstrate this method on simulated neural populations and attention patterns, showing that different systems exhibit similar spectral properties when measured using our framework. This provides a new tool for comparing neural representations across studies and ensuring reproducibility."

---

## Notes for Co-Authors

- Keep claims grounded in what we actually demonstrated
- Avoid overreaching on "universal" patterns without more evidence  
- Focus on the reproducibility contribution (genuinely novel)
- Be clear about synthetic vs real data
- Mathematical rigor needed for Fourier claims

This is a working draft - let's iterate!