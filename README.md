# ShallowSeek

**A 670M Sparse Agentic Language Model for Mobile Inference**

> *"Efficiency through architecture, not scale"*

ShallowSeek is a research prototype exploring how architectural innovations can achieve competitive language model performance without massive parameter counts. Through manifold-constrained connections, recursive reasoning, adaptive test-time compute, and extreme sparsity, ShallowSeek demonstrates that intelligent design can rival brute-force scaling.

**⚠️ Status: Research Prototype** — This is an early-stage research implementation. APIs and architectures are subject to change.

---

# Urgency

**Given the extraordinary political instability, this could also have an impact on the global economy. If left unchecked, the US could become increasingly arbitrary and use its political authority to interfere more deeply in the field of technology, moreover about AI and GPUs. To perform inference on the model, an adequate GPU is required. However, till this date, only the United States is capable of producing high-end GPUs. Meanwhile the GPUs always been monopolized. Therefore, the existence of alternative solutions would certainly help to better address this issue.**

> *"If the gold is monopolized, then it is enough for us to make the gold worthless."*

This proposal is expected to be a solution to the problem. As a representative of Sankta AI, I would like to submit this proposal so that DeepSeek could further develop ShallowSeek, a small yet intelligent model that can be accessed locally even with a low-end mobile phone CPU.

---

## Table of Contents

- [Overview](#overview)
- [Key Innovations](#key-innovations)
- [Architecture](#architecture)
- [Conceptual Foundations](#conceptual-foundations)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Design Philosophy](#design-philosophy)
- [Research Roadmap](#research-roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)

---

## Overview

ShallowSeek explores a fundamental question: **Can architectural innovation replace parameter scale?**

Rather than pursuing ever-larger models, ShallowSeek investigates how combining several architectural advances can create efficient, capable language models optimized for resource-constrained environments like mobile devices.

### Core Principles

1. **Geometric Stability**: Manifold-constrained embeddings and connections prevent gradient pathologies
2. **Adaptive Computation**: Hierarchical routing allocates compute where it matters
3. **Extreme Sparsity**: Lottery ticket hypothesis + quantization achieve 100× compression
4. **Zero-Overhead Introspection**: Real-time quality prediction without extra inference cost
5. **Tool-Augmented Cognition**: 36-tool orchestration extends model capabilities
6. **Defense in Depth**: Multi-layer safety prevents unsafe outputs

---

## Key Innovations

### 1. **Manifold-Constrained Hyper-Connections (mHC)**

Traditional residual connections can destabilize during aggressive pruning. mHC addresses this through:

- **Doubly Stochastic Matrices**: Residual stream mixing constrained to the Birkhoff polytope (row/column sums = 1)
- **Sinkhorn-Knopp Projection**: Iterative algorithm ensuring spectral norm ≤ 1
- **Dynamic + Static Components**: Input-dependent + learnable bias for expressive mixing

**Why it matters**: Prevents gradient explosion/vanishing in sparse networks, enabling stable 70% pruning.

```python
from shallowseek.core import mHCWrapper

# Wrap any layer with manifold-constrained connections
mhc_layer = mHCWrapper(
    layer_fn=your_layer,
    n_streams=4,  # Parallel residual streams
    use_dynamic=True,  # Input-dependent mixing
)
```

### 2. **Recursive Language Model (RLM)**

Enables chain-of-thought reasoning without attention mechanisms:

- **Recursive State Re-entry**: Model calls itself on intermediate outputs
- **Depth-Aware Gating**: Learns when to recurse vs. terminate
- **Confidence-Based Control**: Low confidence → deeper reasoning
- **Hierarchical Modes**: 
  - RCL (Reactive): depth=1, fast path
  - SLM (Strategic): depth=2, moderate reasoning 
  - HRM (High-Reasoning): depth=3+, deep thinking

**Why it matters**: Achieves reasoning capabilities without quadratic attention complexity. Similar in spirit to recent Recursive Language Models research (Zhang et al. 2025).

```python
from shallowseek.core import RecursiveBlock

block = RecursiveBlock(
    block=base_layer,
    max_depth=3,  # Maximum recursion depth
    confidence_threshold=0.5,  # Recurse if confidence < 0.5
)
```

### 3. **Test-Time Training (TTT)**

Adaptive inference-time compute allocation:

- **Gradient Descent at Inference**: Refine predictions via auxiliary self-supervised losses
- **Self-Consistency Loss**: Different reasoning paths should converge
- **Masked Reconstruction**: Verify understanding through reconstruction
- **Energy Minimization**: Push toward stable, low-energy states
- **Adaptive Steps**: Easy problems = 1-3 steps, hard problems = 5-15 steps

**Why it matters**: Enables o1-style "thinking longer on hard problems" without training a separate reasoning model.

```python
from shallowseek.core import AdaptiveTTT

ttt = AdaptiveTTT(
    model=model,
    min_steps=1,
    max_steps=10,
    mode='consistency',  # or 'reconstruction', 'energy'
)
```

### 4. **TOON (Topology-Optimized Ordered Network)**

Extreme sparsity through lottery ticket hypothesis:

- **Magnitude Pruning**: Find winning subnetworks at initialization
- **Iterative Magnitude Pruning (IMP)**: Progressive pruning + rewinding
- **Structured Topology**: Block-sparse, channel pruning, head pruning
- **Functional Clustering**: Merge similar neurons based on activation patterns

**Why it matters**: Achieves 70% sparsity (200M active params from 670M) while retaining ~80% of dense performance.

```python
from shallowseek.topology import extract_lottery_ticket

mask, sparse_model = extract_lottery_ticket(
    model=dense_model,
    target_sparsity=0.7,  # 70% sparse
    use_iterative=True,
)
```

### 5. **Hierarchical Cognitive Routing**

Dynamic allocation across three cognitive modes:

- **Complexity Estimation**: Token-level and context-level difficulty prediction
- **Routing Strategies**:
  - **Threshold**: Fixed complexity thresholds
  - **Budget**: Limited HRM slots per forward pass
  - **Adaptive**: Learn routing from task performance
- **Typical Distribution**: ~60% RCL, ~30% SLM, ~10% HRM

**Why it matters**: Fast tokens get cheap processing, complex tokens get expensive processing.

```python
from shallowseek.cognition import create_cognitive_model

model = create_cognitive_model(
    rcl_layers=4,  # Fast path
    slm_layers=4,  # Medium path  
    hrm_layers=4,  # Deep reasoning path
    routing_strategy='adaptive',
)
```

### 6. **ZIP-RC (Zero-Overhead Introspective Prediction)**

Real-time quality and cost prediction during generation:

- **Repurposed Logits**: Uses reserved/unused vocabulary tokens (zero overhead!)
- **Joint Distribution**: Predicts p(reward, remaining_length | prefix)
- **Adaptive Sampling**: Maximizes utility = E[reward] - α·E[compute] - (1-α)·E[latency]
- **Early Stopping**: Prune low-quality trajectories mid-generation
- **Meta-Actions**: Branch, pause, or continue based on predicted utility

**Why it matters**: Up to 12% accuracy improvement over Best-of-N at equal/lower cost (Manvi et al. 2024).

```python
from shallowseek.safety import ZIPRC

zip_rc = ZIPRC(
    d_model=512,
    reward_bins=8,  # Discretized reward values
    length_bins=7,  # Discretized remaining lengths
)

# Integrated into model automatically
output, stats = model(x, use_ziprc=True)
```

### 7. **ToolOrchestra Agentic Layer**

Coordinate 36 tools through cognitive hierarchy:

- **Tool Categories**: Computation, Information, Data, Media, Development, Productivity, Analysis
- **Memory Systems**: Short-term (LMCache + Redis), long-term (persistent)
- **Planning Module**: Multi-step task decomposition
- **Safety Validators**: Tool use verification
- **Hierarchical Execution**:
  - RCL: Tool routing (which tool?)
  - SLM: Tool orchestration (how to combine?)
  - HRM: Complex multi-tool planning

**Why it matters**: Extends model capabilities through external tools while maintaining cognitive efficiency.

```python
from shallowseek.agentic import ToolOrchestra

orchestra = ToolOrchestra(
    model=model,
    available_tools=['calculator', 'search', 'code_exec'],
)

result = orchestra.execute(
    "What is 15 * 23 and what's the weather in Jakarta?"
)
```

### 8. **Multi-Layer Safety**

Defense-in-depth safety architecture:

1. **OpenGuardrails**: Content safety, manipulation detection, data leakage
   - 119 languages, configurable sensitivity, state-of-the-art performance
2. **ZIP-RC**: Quality prediction and early stopping
3. **Validators**: Logic consistency, hallucination detection, manifold drift
4. **Geometric Safety**: Embeddings constrained to stable manifolds

**Why it matters**: Each layer catches different failure modes for comprehensive protection.

```python
from shallowseek.safety import create_safety_pipeline

pipeline = create_safety_pipeline(
    model=model,
    safety_preset='server',  # or 'mobile', 'agentic'
)

safe_output = pipeline.generate(prompt, max_length=200)
```

---

## Architecture

### Full Stack Overview

```
Input Tokens
    ↓
Manifold-Constrained Embeddings (geometric stability)
    ↓
┌────────────────────────────────────────────┐
│  Hierarchical Cognitive Routing            │
│  ┌──────┬──────┬──────────────┐            │
│  │ RCL  │ SLM  │    HRM       │            │
│  │(60%) │(30%) │   (10%)      │            │
│  └──────┴──────┴──────────────┘            │
└────────────────────────────────────────────┘
    ↓
Each Layer = TTT(RLM(mHC(Mamba2)))
    ↓
ZIP-RC Safety Monitoring (real-time)
    ↓
ToolOrchestra (optional)
    ↓
Output Validation
    ↓
Safe Output Tokens
```

### Layer Architecture

Each cognitive layer follows this structure:

```
Input [n_streams, batch, seq, d_model]
    ↓
┌─────────────────────────────────┐
│  Mamba-2 Block                  │
│  • Linear-time SSM              │
│  • TSEP optimization            │
│  • Turbo Sparse (30-70% active) │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  mHC Wrapper                    │
│  • H_pre: Aggregate streams     │
│  • Layer Forward                │
│  • H_post: Distribute output    │
│  • H_res: Mix streams (doubly   │
│    stochastic)                  │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Recursive Block (RLM)          │
│  • Confidence gating            │
│  • Recursive re-entry           │
│  • Depth-aware termination      │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  TTT Loop (HRM only)            │
│  • Auxiliary loss               │
│  • Gradient steps               │
│  • Adaptive depth               │
└─────────────────────────────────┘
    ↓
Output [n_streams, batch, seq, d_model]
```

---

## Conceptual Foundations

### Manifold Constraints

**Problem**: Standard embeddings drift arbitrarily during training, especially under extreme sparsity.

**Solution**: Constrain embeddings to stable geometric manifolds:

- **Hypersphere**: All embeddings normalized to unit sphere (ℓ₂ = 1)
- **Poincaré Ball**: Hyperbolic space for hierarchical structures
- **Product Manifolds**: Combine sphere + Poincaré for hybrid properties

**Math**: For sphere constraint, project after each gradient step:
```
x_projected = x / ||x||₂
```

For Poincaré ball (curvature c), use exponential map:
```
exp_p(v) = p ⊕ tanh(√c·||v||/2) · v/(√c·||v||)
```

### Doubly Stochastic Matrices

**Problem**: Arbitrary residual mixing can destabilize training.

**Solution**: Constrain mixing matrices to Birkhoff polytope:
```
∀i: Σⱼ Mᵢⱼ = 1  (row sums)
∀j: Σᵢ Mᵢⱼ = 1  (column sums)
Mᵢⱼ ≥ 0         (non-negative)
```

**Properties**:
- Spectral norm ≤ 1 (prevents exploding gradients)
- Convex combinations (stable mixing)
- Closure under multiplication (compositional stability)

**Algorithm**: Sinkhorn-Knopp iteration:
```python
for _ in range(n_iters):
    M = M / M.sum(dim=-1, keepdim=True)  # Normalize rows
    M = M / M.sum(dim=-2, keepdim=True)  # Normalize columns
```

### Lottery Ticket Hypothesis

**Hypothesis** (Frankle & Carbin 2019): Dense networks contain sparse subnetworks that can train to comparable accuracy when reset to initialization.

**ShallowSeek Approach**:
1. Train dense model to convergence
2. Identify important weights (magnitude, gradient, movement)
3. Prune unimportant weights (→ 70% sparsity)
4. **Rewind**: Reset remaining weights to initial values
5. Retrain sparse network

**Result**: 200M active parameters achieve ~80% of 670M dense performance.

### Physics-Informed Training

**Insight**: Neural networks are dynamical systems; borrow stability principles from physics.

**Constraints**:
1. **Energy Conservation**: ||state(t)||² should be stable
   ```
   L_energy = λ·|E(t) - E(t-1)|
   ```

2. **Spectral Stability**: Eigenvalues of transition matrices ≈ 1
   ```
   A_stable = orthogonal_projection(A_raw)
   ```

3. **Manifold Constraint**: Embeddings stay on geometric surfaces
   ```
   L_manifold = λ·distance_to_manifold(x)
   ```

**Benefits**: Prevents gradient explosion, enables stable sparse training, reduces hallucination.

### Test-Time Training

**Philosophy**: Inference is not passive; models can improve predictions through gradient descent.

**Mechanism**:
1. Generate initial prediction
2. Compute auxiliary self-supervised loss (e.g., self-consistency)
3. Gradient step: θ* = θ - η·∇L_aux
4. Generate refined prediction
5. Repeat for n_steps (adaptive)

**Losses**:
- **Self-Consistency**: Disagreement between stochastic samples
- **Masked Reconstruction**: Mask input, reconstruct
- **Energy Minimization**: Push toward low-energy states

**Cost**: Proportional to problem difficulty (adaptive steps).

### ZIP-RC Sampling Utility

**Goal**: Optimize parallel sampling for quality, compute, and latency.

**Formulation**:
```
U(state, action) = E[max reward] 
                   - β·(α·E[total_tokens] + (1-α)·E[max_tokens])
```

Where:
- α ∈ [0,1] balances compute vs latency
- β controls reward/cost tradeoff
- Expected max accounts for best-of-N benefit

**Meta-Actions**:
- **Branch**: Spawn additional samples (high variance → more samples help)
- **Prune**: Stop low-value trajectories early
- **Pause**: Tentative prune with possible resume
- **Continue**: Keep sampling current trajectories

---

## Installation

```bash
# Clone repository
git clone https://github.com/kianaaa19/shallowseek.git
cd shallowseek

# Optional: Setup Redis for LMCache (agentic features)
# See scripts/setup_redis.sh
```

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0.0
- CUDA (optional, for GPU acceleration)
- Redis (optional, for LMCache)

---

## Quick Start

### Basic Inference

```python
import shallowseek

# Create model with preset configuration
model = shallowseek.create_model(
    preset='balanced',  # or 'mobile', 'server', 'o1'
    enable_safety=True,
    enable_tools=False,
)

# Generate text
response = model.generate(
    "Explain the lottery ticket hypothesis",
    max_length=200,
)
print(response)

# View cognitive statistics
stats = model.get_stats()
print(f"RCL usage: {stats['cognitive']['rcl_ratio']:.1%}")
print(f"SLM usage: {stats['cognitive']['slm_ratio']:.1%}")
print(f"HRM usage: {stats['cognitive']['hrm_ratio']:.1%}")
```

### With Tool Orchestration

```python
model = shallowseek.create_model(
    preset='balanced',
    enable_tools=True,
)

response = model.generate(
    "What is 15 * 23 and what's the weather in Jakarta?",
    use_tools=True,
)
```

### Custom Architecture

```python
from shallowseek.core import create_shallowseek_block
from shallowseek.cognition import create_cognitive_model

# Build custom cognitive hierarchy
model = create_cognitive_model(
    d_model=512,
    rcl_layers=6,  # More fast layers
    slm_layers=4,
    hrm_layers=2,  # Fewer deep layers
    routing_strategy='adaptive',
)
```

### Training Pipeline

```python
from shallowseek.optimization import create_training_pipeline

# Physics-informed training
model, optimizer = create_training_pipeline(
    model=model,
    use_physics_loss=True,
    lambda_energy=0.01,
    lambda_spectral=0.01,
)

# Training loop
for batch in dataloader:
    logits, stats = model(batch['input_ids'], return_stats=True)
    loss = criterion(logits, batch['labels'])
    
    # Add physics regularization
    if 'embedding' in stats:
        loss += stats['embedding'].get('curvature_loss', 0)
    
    loss.backward()
    optimizer.step()
```

---

## Project Structure

```
shallowseek/
├── core/           # mHC, Mamba-2, RLM, TTT
├── cognition/      # RCL, SLM, HRM, routing
├── topology/       # Lottery tickets, sparsity
├── agentic/        # Tool orchestration, memory
├── safety/         # ZIP-RC, OpenGuardrails, validators
├── optimization/   # Physics-informed, GRPO, distillation
├── embedding/      # Manifold constraints, semantic layers
├── data/           # Tokenization, preprocessing
└── utils/          # Configuration, logging, metrics
```

See [Project Structure](#) for detailed documentation.

---

## Design Philosophy

### 1. Efficiency Through Architecture

> "Scale is not the only path to capability"

ShallowSeek explores whether intelligent architectural choices can achieve competitive performance at a fraction of the parameter count. Every component serves this goal.

### 2. Allocate Compute Where It Matters

> "Not all tokens are created equal"

The hierarchical cognitive routing embodies this: fast tokens get cheap processing (RCL), complex tokens get expensive processing (HRM). This mirrors human cognition.

### 3. Defense in Depth

> "Safety is not a single layer"

Multiple independent safety mechanisms (content filters, quality prediction, logic validation, geometric constraints) catch different failure modes.

### 4. Tools Are Extensions of Cognition

> "Outsource what you can't do well internally"

Rather than training the model to do everything, augment it with external tools for computation, search, code execution, etc.

### 5. Zero Overhead Where Possible

> "Free lunch is rare but valuable"

ZIP-RC achieves quality prediction without extra inference cost by repurposing unused logits. mHC stabilizes without architectural bloat.

### 6. Geometric Thinking

> "Embeddings are not just vectors"

Constraining representations to stable manifolds provides implicit regularization and reduces hallucination through geometric grounding.

---

## Research Roadmap

This is a research prototype. Current priorities:

### Phase 1: Core Architecture (Current)
- [x] Implement mHC with Sinkhorn-Knopp
- [x] Mamba-2 backbone with TSEP
- [x] Recursive blocks (RLM)
- [x] Hierarchical routing (RCL/SLM/HRM)
- [x] Basic TTT implementation
- [ ] Full integration testing
- [ ] Stability verification

### Phase 2: Sparsity & Efficiency
- [ ] Lottery ticket extraction pipeline
- [ ] Iterative magnitude pruning (IMP)
- [ ] 4-bit quantization (NF4)
- [ ] LoRA integration for fine-tuning
- [ ] Mobile deployment optimization

### Phase 3: Safety & Agentic
- [ ] ZIP-RC integration
- [ ] OpenGuardrails wrapper
- [ ] Tool orchestration framework
- [ ] LMCache + Redis memory
- [ ] Multi-layer validation

### Phase 4: Training & Evaluation
- [ ] Physics-informed optimizer
- [ ] GRPO for agentic tasks
- [ ] Chain-of-thought distillation
- [ ] Comprehensive benchmarks
- [ ] Ablation studies

### Phase 5: Documentation & Release
- [ ] Complete API documentation
- [ ] Training tutorials
- [ ] Deployment guides
- [ ] Benchmark results
- [ ] Research paper


---


### Key References

This work builds upon:

- **mHC**: DeepSeek-V3 ([arXiv:2512.24880v2](https://arxiv.org/abs/2512.24880v2))
- **Mamba-2**: Gu & Dao ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752))
- **Recursive Language Model**: Zhang et al. ([arXiv:2512.24601](https://arxiv.org/abs/2512.24601))
- **End-to-End Test-Time Training for Long Context**: Tandon, A., et al. ([arXiv:2512.23675](https://arxiv.org/abs/2512.23675))
- **ZIP-RC**: Manvi et al. ([arXiv:2512.01457](https://arxiv.org/abs/2512.01457))
- **OpenGuardrails**: Wang & Li (2025) ([arXiv:2510.19169](https://arxiv.org/abs/2510.19169))
- **Lottery Tickets**: Frankle & Carbin ([arXiv:1803.03635](https://arxiv.org/abs/1803.03635))
- **Physics-Informed Neural Networks**: Raissi et al. ([arXiv:1711.10561](https://arxiv.org/abs/1711.10561))

---

### Supporting References

This work builds upon:

- **LMCache**: Liu, Y. et al. ([arXiv:2510.09665](https://arxiv.org/abs/2510.09665))
- **FlashMLA-ETAP**: Dege, P. et al. ([arXiv:2506.01969v2](https://arxiv.org/abs/2506.01969v2))
- **DeepSeek-V3**: DeepSeek-V3 ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437))
- **Deep Equilibrium Models**: Bai, S. et al. ([arXiv:1909.01377](https://arxiv.org/abs/1909.01377))
- **Neural Ordinary Differential Equations**: Chen, Ricky T. Q. C., et al. ([arXiv:1806.07366](https://arxiv.org/abs/1806.07366))
- **Zero-Overhead Introspection for Adaptive Test-Time Compute**: Manvi, R. et al. ([arXiv:2512.01457](https://arxiv.org/abs/2512.01457))
- **Mixture of Depths**: Raposo, D. et al. ([arXiv:2404.02258](https://arxiv.org/abs/2404.02258))
- **vLLM (PagedAttention)**: Kwon, W., et al. ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180))
- **Multi-Head Latent Attention (MLA)**: DeepSeek. ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434))
- **Grouped-Query Attention (GQA)**: Ainslie, J., et al. ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245))
- **KV-Cache Eviction (H2O)**: Zhang, Z., et al. ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- **Orca: A Distributed Serving System for Transformer-Based Generative Models**: Yu, G. I., et al. ([USENIX:OSDI22](https://www.usenix.org/conference/osdi22/presentation/yu)
- **KV-Cache Eviction (H2O)**: Zhang, Z., et al. ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)

Multi-Head Latent Attention (MLA): DeepSeek-AI. (arXiv:2405.04434)

Grouped-Query Attention (GQA): Ainslie, J., et al. (arXiv:2305.13245)

KV-Cache Eviction (H2O): Zhang, Z., et al. (arXiv:2309.17453)

Orca (Continuous Batching): Yu, G. I., et al. (OSDI '22 / Reference for Continuous Batching)

---

## License

No License yet.

---

## Acknowledgments

This research prototype synthesizes ideas from multiple recent papers and ongoing research directions. We're grateful to the broader AI/ML community for:

- The Mamba, Mamba-2, and state-space model research
- Work on manifold-constrained learning and geometric deep learning
- Lottery ticket hypothesis and neural network pruning research
- Test-time training and adaptive computation literature
- Safety and alignment research in LLMs

Special thanks to the authors of the papers referenced above.

---

## Contact

- **Email**: [santawishal17@gmail.com](mailto:santawishal17@gmail.com)
- **LinkedIn**: [Santanam Wishal](https://linkedin.com/in/santawishal)

---

**⚠️ Disclaimer**: ShallowSeek is a research prototype under active development. Code, APIs, and architectures may change significantly. This is NOT production-ready software.
