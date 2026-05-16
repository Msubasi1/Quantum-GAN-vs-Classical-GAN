# Quantum-Assisted GAN vs Classical GAN on CIFAR-10

A hybrid Quantum-Assisted Generative Adversarial Network (QGAN) that replaces the classical generator with parameterized quantum variational circuits, evaluated against a classical DCGAN baseline on CIFAR-10. The study sweeps three quantum circuit widths — 4, 6, and 8 qubits — and measures the effect of superposition and entanglement on generated-image quality (FID, Inception Score).

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-1.0+-6929C4?logo=qiskit&logoColor=white)
![IBM Quantum](https://img.shields.io/badge/IBM%20Quantum-runtime-052FAD?logo=ibm&logoColor=white)
![CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Motivation

Classical GANs suffer from training instability and limited diversity in generated samples, especially on high-dimensional image data. Quantum computing offers properties — superposition, entanglement, interference — that, in principle, let a generator explore a richer latent space with fewer trainable parameters. This project builds a hybrid generator (quantum) + classical discriminator architecture and tests three concrete questions:

1. Does sampling latent vectors from a parameterized quantum circuit beat a Gaussian prior?
2. How does scaling qubit count (4 → 6 → 8) affect output quality?
3. Where does additional quantum width pay off, and where does it backfire?

## Approach

The QGAN uses a **hybrid architecture**:

- **Generator** — Quantum variational circuit emits a probability distribution; the distribution is read out via measurement counts and projected to a noise vector, which feeds a small classical MLP that produces the 32×32×3 image.
- **Discriminator** — Classical CNN with spectral normalization, BatchNorm, LeakyReLU, and a final Sigmoid. Held constant across all four models so any quality delta is attributable to the generator.

Three quantum circuit configurations are evaluated:

| Circuit | Gates                                                              | State space          |
|---------|--------------------------------------------------------------------|----------------------|
| 4-qubit | H × 4, CNOT cascade, R<sub>x</sub>/R<sub>y</sub>/R<sub>z</sub>, S/T/Sdg, cross-CNOT | 2⁴ = 16 basis states |
| 6-qubit | H × 6, paired CNOT, full R-rotation set, T/S/Tdg, controlled SWAP  | 2⁶ = 64 basis states |
| 8-qubit | H × 8, controlled-phase, CNOT, R<sub>y</sub> cascade, Toffoli (CCX), controlled SWAP | 2⁸ = 256 basis states |

Circuits are simulated on **Qiskit Aer** (local). The code also includes an optional path to run on an **IBM Quantum** backend (`ibm_sherbrooke`) via `qiskit-ibm-runtime` — credentials live in environment variables, not in the notebook.

Training procedure (all four models):

- 50 epochs, batch size 64, Adam optimizer
- Generator LR = 5e-5, Discriminator LR = 1e-4 (β₁=0.5, β₂=0.999)
- BCE loss with label smoothing (real=0.9, fake=0.1)
- Spectral normalization + gradient clipping on D
- Gaussian noise injection on real images to slow D convergence

## Dataset

| Item              | Value                  |
|-------------------|------------------------|
| Dataset           | CIFAR-10 (50k train + 10k test) |
| Image size        | 32 × 32 × 3            |
| Normalization     | per-channel [-1, 1]    |
| Latent dimension  | 100 (classical), 32 (quantum) |

## Results

### Quantitative — FID and Inception Score on CIFAR-10 after 50 epochs

| Model         | Configuration | **FID ↓** | **IS ↑** |
|---------------|---------------|-----------|----------|
| Classical GAN | Traditional   | 0.49      | 4.49     |
| QGAN          | 4-qubit       | 0.45      | 5.85     |
| **QGAN**      | **6-qubit**   | **0.32**  | 6.12     |
| QGAN          | 8-qubit       | 0.78      | **6.35** |

### Key findings

- **6-qubit is the sweet spot.** Lowest FID (0.32, −35% vs classical) and a strong IS (6.12). Enough quantum width to model dependencies without the optimization difficulties of the 8-qubit circuit.
- **All QGAN configurations beat classical IS** by a wide margin (5.85–6.35 vs 4.49) — entanglement directly improves *diversity*.
- **8-qubit improves diversity but hurts fidelity.** IS keeps climbing (6.35) but FID jumps to 0.78. More qubits = deeper circuit = harder to train within 50 epochs.
- **4-qubit is already competitive.** Even the smallest QGAN matches the classical FID (0.45 vs 0.49) while having ~30% the trainable parameters of the classical generator.
- **The discriminator was held constant**, so every delta in this table is attributable to the generator.

### Qualitative comparison

| Classical GAN | 4-qubit QGAN |
|---|---|
| ![Classical](figures/classical_gan_results.png) | ![4-qubit](figures/4qubit_qgan_results.png) |

| 6-qubit QGAN | 8-qubit QGAN |
|---|---|
| ![6-qubit](figures/6qubit_qgan_results.png) | ![8-qubit](figures/8qubit_qgan_results.png) |

The classical GAN outputs are blurry with visible artifacts and limited diversity. Output quality scales monotonically with qubit count — the 8-qubit QGAN produces the most visually convincing samples despite its higher FID, consistent with its higher Inception Score.

### Limitations

- **Hardware cost.** Quantum circuit simulation dominates training time; running on real IBM Quantum hardware adds queue latency and noise that is not characterized here.
- **Fixed 50 epochs** for fair comparison — longer training would likely improve both models.
- **Single dataset** (CIFAR-10); higher-resolution datasets like CelebA or ImageNet are out of scope on a simulator.
- **Hand-designed circuits.** Architecture search over quantum circuits is left to future work.

## Installation

```bash
git clone https://github.com/Msubasi1/Quantum-GAN-vs-Classical-GAN.git
cd Quantum-GAN-vs-Classical-GAN

pip install -r requirements.txt
```

A CUDA GPU is recommended for the classical pipeline but not required (the quantum circuits run on CPU via Aer).

### Optional: run circuits on real IBM Quantum hardware

1. Create an account at [quantum.ibm.com](https://quantum.ibm.com/) and copy your API token.
2. Save it once via the SDK (do **not** check this into the notebook):

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(channel="ibm_quantum", token="<your-token>", overwrite=True)
```

3. Uncomment the "Remote Backend Connection" cell in the notebook and switch the transpilation target to `service.backend("ibm_sherbrooke")` (or any other available backend).

## Usage

```bash
jupyter notebook notebooks/CMP784_QGAN_vs_ClassicalGAN.ipynb
```

The notebook is organized as:

1. **Pre-visualization** — CIFAR-10 sample inspection, normalization plot
2. **Environmental setup** — Dependencies, Quiche import, dataset loaders
3. **Shared Discriminator** — Classical CNN used by every model
4. **Classical GAN** — Baseline DCGAN with ConvTranspose generator + 50-epoch training + FID/IS evaluation
5. **Quantum circuits** — 4, 6, 8 qubit circuit definitions and visualizations
6. **Quantum-to-noise** — Measurement counts → latent vector
7. **QGAN training loop** — Three runs with the three quantum configurations
8. **Evaluation** — FID + Inception Score
9. **Overall comparison** — Final table + plots

## Project structure

```
Quantum-GAN-vs-Classical-GAN/
├── notebooks/
│   └── CMP784_QGAN_vs_ClassicalGAN.ipynb   # End-to-end pipeline
├── figures/                                # Real vs generated images per model
│   ├── classical_gan_results.png
│   ├── 4qubit_qgan_results.png
│   ├── 6qubit_qgan_results.png
│   └── 8qubit_qgan_results.png
├── docs/
│   └── CMP784_Final_Paper.pdf              # Full project report
├── requirements.txt
├── LICENSE
└── README.md
```

## References

1. X. Yang et al. *iHQGAN: A Lightweight Invertible Hybrid Quantum-Classical GAN for Unsupervised Image-to-Image Translation.* arXiv:2411.13920, Nov 2024.
2. S. Y. Chang et al. *Latent Style-based Quantum GAN for High-Quality Image Generation.* arXiv:2406.02668, Jun 2024.
3. D. Silver et al. *OrganiQ: Mitigating Classical Resource Bottlenecks of Quantum GANs on NISQ-Era Machines.* arXiv:2409.19823, Sep 2024.
4. A. M. Thomas, S. T. Jose. *VAE-QWGAN: Improving Quantum GANs for High Resolution Image Generation.* arXiv:2409.10339, Sep 2024.
5. R. Shu et al. *Variational Quantum Circuits Enhanced GAN.* arXiv:2402.01791, Feb 2024.
6. S. Nokhwal et al. *Quantum GANs: Bridging Classical and Quantum Realms.* arXiv:2312.09939, Dec 2023.
7. C. Strynar, R. M. Rajapakse. *Finding Optimal Training Parameters for Quantum GANs.* arXiv:2310.19117, Oct 2023.
8. D. Silver et al. *MosaiQ: Quantum GANs for Image Generation on NISQ Computers.* arXiv:2308.11096, Aug 2023.
9. A. O'Dwyer Boyle, R. Nikandish. *A Hybrid Quantum-Classical GAN for Near-Term Quantum Processors.* arXiv:2307.03269, Jul 2023.
10. S. L. Tsang et al. *Hybrid Quantum-Classical GAN for High Resolution Image Generation.* arXiv:2212.11614, Dec 2022.
11. T. A. Ngo et al. *A Survey of Recent Advances in Quantum GANs.* Electronics, 12(4):856, 2023.
12. C. Zoufal. *Generative Quantum Machine Learning.* arXiv:2111.12738, Nov 2021.
13. X. Gao et al. *Enhancing Generative Models via Quantum Correlations.* arXiv:2101.08354, Jan 2021.

## Citation

Full methodology, hyperparameter details, and analysis are in [`docs/CMP784_Final_Paper.pdf`](docs/CMP784_Final_Paper.pdf).

```
Subasi, M. (2025). Quantum-Assisted Generative Adversarial Networks
in Image Recognition. CMP784 Deep Learning, Hacettepe University.
```

## Author

**Muhammet Subasi** — Hacettepe University, Department of Computer Engineering
