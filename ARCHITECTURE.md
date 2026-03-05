shallowseek/
│
├── README.md                          # Overview, quickstart, philosophy
├── ARCHITECTURE.md                    # Deep technical doc
├── LICENSE                            # Apache 2.0 recommended
├── requirements.txt / pyproject.toml  # Dependencies
├── setup.py                           # Installation
│
├── docs/                              # Documentation
│   ├── paper/                         # LaTeX paper drafts
│   │   ├── main.tex
│   │   └── figures/
│   ├── theory/                        # Math foundations
│   │   ├── manifold_constraints.md
│   │   ├── lottery_ticket.md
│   │   └── physics_optimizer.md
│   ├── training.md                    # Training recipes
│   └── deployment.md                  # Inference, quantization
│
├── shallowseek/                       # Main package
│   │
│   ├── __init__.py
│   │
│   ├── core/                          # Core components
│   │   ├── __init__.py
│   │   ├── mhc.py                     # Manifold-Constrained Hyper-Connections
│   │   ├── mamba2.py                  # Modified Mamba-2 backbone
│   │   ├── rlm.py                     # Recursive Language Model
│   │   └── ttt.py                     # Test-Time Training (E2E)
│   │
│   ├── cognition/                     # Hierarchical cognition
│   │   ├── __init__.py
│   │   ├── rcl.py                     # Reactive Cognition Layer
│   │   ├── slm.py                     # Strategic Language Module
│   │   ├── hrm.py                     # High-Reasoning Module
│   │   └── routing.py                 # Dynamic routing logic
│   │
│   ├── topology/                      # TOON - Sparse topology
│   │   ├── __init__.py
│   │   ├── lottery_ticket.py          # Pruning implementation
│   │   ├── topology_mask.py           # Structured sparsity
│   │   └── clusters.py                # Functional clustering
│   │
│   ├── agentic/                       # Agentic orchestration
│   │   ├── __init__.py
│   │   ├── tool_orchestra.py          # ToolOchestra controller
│   │   ├── lmcache.py                 # Redis integration for SLM
│   │   ├── memory.py                  # Long-term memory
│   │   └── tools/                     # Tool interfaces
│   │       ├── calculator.py
│   │       ├── search.py
│   │       └── code_exec.py and 33 other tools. We could prioritize this last.
│   │
│   ├── safety/                        # Safety & anti-hallucination
│   │   ├── __init__.py
│   │   ├── zip_rc.py                  # Zero-overhead introspection
│   │   ├── openguardrails.py          # Integration wrapper
│   │   └── validators.py              # Logic consistency checks
│   │
│   ├── optimization/                  # Training & optimization
│   │   ├── __init__.py
│   │   ├── physics_optimizer.py       # Physics-informed loss
│   │   ├── grpo.py                    # Group Relative Policy Optimization
│   │   ├── distillation.py            # CoT distillation
│   │   └── quantization.py            # Native 4-bit training
│   │
│   ├── embedding/                     # Semantic geometry
│   │   ├── __init__.py
│   │   ├── manifold_embed.py          # Constrained embeddings
│   │   └── semantic_layers.py         # Multi-layer semantic projection
│   │
│   ├── inference/                     # Inference engine
│   │   ├── __init__.py
│   │   ├── engine.py                  # Main inference loop
│   │   ├── kv_compression.py          # MLA-like state compression
│   │   └── batching.py                # Efficient batching
│   │
│   ├── data/                          # Data processing
│   │   ├── __init__.py
│   │   ├── tokenizer.py               # Custom tokenizer
│   │   ├── preprocessor.py            # Context engineering
│   │   └── datasets.py                # Dataset loaders
│   │
│   └── utils/                         # Utilities
│       ├── __init__.py
│       ├── config.py                  # Configuration management
│       ├── logging.py                 # Logging setup
│       └── metrics.py                 # Evaluation metrics
│
├── experiments/                       # Experimental scripts
│   ├── train_dense.py                 # Dense model training
│   ├── extract_ticket.py              # Lottery ticket extraction
│   ├── train_pruned.py                # Pruned model training
│   ├── agentic_finetuning.py          # GRPO + tool training
│   └── benchmarks/                    # Benchmark scripts
│       ├── reasoning.py               # GSM8K, MATH, etc.
│       ├── safety.py                  # ToxicChat, etc.
│       └── agentic.py                 # Tool use benchmarks
│
├── configs/                           # Configuration files
│   ├── model/                         # Model configs
│   │   ├── shallowseek_670m.yaml
│   │   └── shallowseek_3b.yaml        # Ablation: larger variant
│   ├── training/                      # Training configs
│   │   ├── dense_pretrain.yaml
│   │   ├── lottery_extraction.yaml
│   │   └── agentic_tuning.yaml
│   └── deployment/                    # Deployment configs
│       ├── onnx_export.yaml
│       └── quantized_4bit.yaml
│
├── tests/                             # Unit tests
│   ├── test_mhc.py
│   ├── test_mamba2.py
│   ├── test_rlm.py
│   ├── test_routing.py
│   ├── test_zip_rc.py
│   └── integration/                   # Integration tests
│       └── test_full_pipeline.py
│
├── scripts/                           # Helper scripts
│   ├── download_weights.sh            # Download pretrained weights
│   ├── setup_redis.sh                 # Redis setup for LMCache
│   ├── convert_checkpoint.py          # Checkpoint conversion
│   └── benchmark.sh                   # Automated benchmarking
│
├── pretrained/                        # Pretrained weights (gitignore)
│   └── .gitkeep
│
├── examples/                          # Usage examples
│   ├── basic_inference.py
│   ├── agentic_task.py                # Multi-step reasoning + tools
│   ├── safe_generation.py             # With OpenGuardrails
│   └── notebooks/                     # Jupyter notebooks
│       ├── architecture_walkthrough.ipynb
│       └── pruning_visualization.ipynb
│
└── benchmarks/                        # Benchmark results
    ├── results/                       # JSON/CSV results
    └── analysis/                      # Analysis notebooks
