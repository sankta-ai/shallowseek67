"""
Semantic Layering - Multi-Level Token Representations
======================================================

Implements multi-layer semantic projection as described in ShallowSeek architecture.

Instead of flat embeddings, tokens are projected into hierarchical semantic layers:

Level 0: Lexical     - Word/subword surface form
Level 1: Conceptual  - Entity, action, relation
Level 2: Logical     - Causality, entailment, implication
Level 3: Agentic     - Goal, tool affordance, action primitives

Architecture:
    Token → Base Embedding → [Lexical | Conceptual | Logical | Agentic] → Fusion

Each layer captures different aspects of meaning, enabling:
- Compositional understanding
- Multi-hop reasoning
- Tool grounding
- Abstract reasoning

Mathematical Framework:
    Given token t, compute layered representation:

    e_lexical = φ_lex(t)
    e_conceptual = φ_concept(e_lexical)
    e_logical = φ_logic(e_conceptual)
    e_agentic = φ_agent(e_logical)

    Final embedding: e = Fusion([e_lexical, e_conceptual, e_logical, e_agentic])

References:
- Compositional Semantics
- Hierarchical Representations in NLP
- Tool Learning: arXiv:2304.08354
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List, Literal
import math


# ============================================================================
# Semantic Layer Base
# ============================================================================

class SemanticLayer(nn.Module):
    """
    Base class for semantic projection layers.

    Each semantic layer transforms representations to capture
    a specific aspect of meaning.
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_input = d_input
        self.d_output = d_output
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project to semantic layer.

        Args:
            x: Input [batch, seq_len, d_input]

        Returns:
            Projected representation [batch, seq_len, d_output]
        """
        raise NotImplementedError


# ============================================================================
# Level 0: Lexical Layer
# ============================================================================

class LexicalLayer(SemanticLayer):
    """
    Lexical layer: Surface form representation.

    Captures:
    - Morphology (word structure)
    - Orthography (spelling patterns)
    - Phonology (sound patterns, if applicable)

    This is the most basic semantic level - directly from embeddings.
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        use_subword_composition: bool = True,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_input: Input dimension (base embedding)
            d_output: Output dimension
            use_subword_composition: Enable character/subword composition
            dropout: Dropout probability
        """
        super().__init__(d_input, d_output, dropout)
        self.use_subword_composition = use_subword_composition

        # Simple projection (lexical is mostly identity-like)
        self.projection = nn.Sequential(
            nn.Linear(d_input, d_output),
            nn.LayerNorm(d_output),
            nn.GELU(),
            self.dropout,
        )

        # Optional: character-level composition
        if use_subword_composition:
            self.char_composition = nn.LSTM(
                input_size=d_output // 4,
                hidden_size=d_output // 4,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lexical projection.

        Args:
            x: Base embeddings [batch, seq_len, d_input]

        Returns:
            Lexical representations [batch, seq_len, d_output]
        """
        # Basic projection
        lexical = self.projection(x)

        # Optional subword composition (if we had character info)
        # For now, this is a placeholder

        return lexical


# ============================================================================
# Level 1: Conceptual Layer
# ============================================================================

class ConceptualLayer(SemanticLayer):
    """
    Conceptual layer: Entity, action, relation extraction.

    Captures:
    - Named entities (person, place, organization)
    - Actions/verbs (events, processes)
    - Relations (spatial, temporal, semantic)
    - Attributes (properties, states)

    Uses attention to aggregate lexical info into concepts.
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        n_concept_types: int = 4,  # Entity, action, relation, attribute
        dropout: float = 0.1,
    ):
        """
        Args:
            d_input: Input dimension
            d_output: Output dimension
            n_concept_types: Number of concept type queries
            dropout: Dropout probability
        """
        super().__init__(d_input, d_output, dropout)
        self.n_concept_types = n_concept_types

        # Concept type queries (learnable)
        self.concept_queries = nn.Parameter(
            torch.randn(n_concept_types, d_output)
        )

        # Cross-attention: query = concept type, key/value = lexical
        self.concept_attention = nn.MultiheadAttention(
            embed_dim=d_output,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )

        # Input projection
        self.input_proj = nn.Linear(d_input, d_output)

        # Output composition
        self.output_proj = nn.Sequential(
            nn.Linear(d_output * n_concept_types, d_output),
            nn.LayerNorm(d_output),
            nn.GELU(),
            self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Conceptual projection via cross-attention.

        Args:
            x: Lexical representations [batch, seq_len, d_input]

        Returns:
            Conceptual representations [batch, seq_len, d_output]
        """
        batch, seq_len, _ = x.shape

        # Project input
        x_proj = self.input_proj(x)  # [batch, seq_len, d_output]

        # Expand concept queries for batch
        queries = self.concept_queries.unsqueeze(0).expand(
            batch, -1, -1
        )  # [batch, n_concept_types, d_output]

        # Cross-attention: extract concepts from lexical
        concepts, _ = self.concept_attention(
            query=queries,
            key=x_proj,
            value=x_proj,
        )  # [batch, n_concept_types, d_output]

        # Broadcast concepts to all positions and compose
        # Each position gets all concept types
        concepts_expanded = concepts.unsqueeze(1).expand(
            -1, seq_len, -1, -1
        )  # [batch, seq_len, n_concept_types, d_output]

        # Flatten and project
        concepts_flat = concepts_expanded.reshape(
            batch, seq_len, -1
        )  # [batch, seq_len, n_concept_types * d_output]

        conceptual = self.output_proj(concepts_flat)

        return conceptual


# ============================================================================
# Level 2: Logical Layer
# ============================================================================

class LogicalLayer(SemanticLayer):
    """
    Logical layer: Causality, entailment, implication.

    Captures:
    - Causal relations (X causes Y)
    - Entailment (X implies Y)
    - Contradiction (X contradicts Y)
    - Temporal ordering (before, after, during)

    Uses graph reasoning over conceptual representations.
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        n_relation_types: int = 3,  # Causal, entailment, temporal
        n_reasoning_steps: int = 2,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_input: Input dimension
            d_output: Output dimension
            n_relation_types: Number of logical relation types
            n_reasoning_steps: Number of reasoning iterations
            dropout: Dropout probability
        """
        super().__init__(d_input, d_output, dropout)
        self.n_relation_types = n_relation_types
        self.n_reasoning_steps = n_reasoning_steps

        # Input projection
        self.input_proj = nn.Linear(d_input, d_output)

        # Relation extractors (one per type)
        self.relation_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_output * 2, d_output),
                nn.ReLU(),
                nn.Linear(d_output, 1),
                nn.Sigmoid(),
            )
            for _ in range(n_relation_types)
        ])

        # Message passing for reasoning
        self.message_net = nn.Linear(d_output * 2, d_output)
        self.update_net = nn.GRUCell(d_output, d_output)

        # Output
        self.output_norm = nn.LayerNorm(d_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Logical reasoning via relation extraction and message passing.

        Args:
            x: Conceptual representations [batch, seq_len, d_input]

        Returns:
            Logical representations [batch, seq_len, d_output]
        """
        batch, seq_len, _ = x.shape

        # Project
        h = self.input_proj(x)  # [batch, seq_len, d_output]

        # Extract pairwise relations
        relations = []
        for rel_net in self.relation_nets:
            # Pairwise combinations
            h_i = h.unsqueeze(2)  # [batch, seq_len, 1, d_output]
            h_j = h.unsqueeze(1)  # [batch, 1, seq_len, d_output]

            # Concatenate pairs
            h_pairs = torch.cat([
                h_i.expand(-1, -1, seq_len, -1),
                h_j.expand(-1, seq_len, -1, -1),
            ], dim=-1)  # [batch, seq_len, seq_len, 2*d_output]

            # Compute relation scores
            rel_scores = rel_net(h_pairs).squeeze(-1)  # [batch, seq_len, seq_len]
            relations.append(rel_scores)

        # Stack relations
        relation_matrix = torch.stack(relations, dim=1)  # [batch, n_rel, seq_len, seq_len]

        # Message passing for reasoning
        for step in range(self.n_reasoning_steps):
            # Aggregate messages from neighbors (weighted by relations)
            messages = []
            for r in range(self.n_relation_types):
                # Weighted sum of neighbors
                weights = relation_matrix[:, r, :, :]  # [batch, seq_len, seq_len]
                neighbor_h = torch.bmm(weights, h)  # [batch, seq_len, d_output]
                messages.append(neighbor_h)

            # Combine messages
            combined_msg = torch.stack(messages).mean(dim=0)  # [batch, seq_len, d_output]

            # Update node representations
            h_flat = h.reshape(-1, h.shape[-1])
            msg_flat = combined_msg.reshape(-1, combined_msg.shape[-1])
            h_new_flat = self.update_net(msg_flat, h_flat)
            h = h_new_flat.reshape(batch, seq_len, -1)

        # Output
        logical = self.output_norm(h)

        return logical


# ============================================================================
# Level 3: Agentic Layer
# ============================================================================

class AgenticLayer(SemanticLayer):
    """
    Agentic layer: Goal, tool affordance, action primitives.

    Captures:
    - Goals and intentions
    - Tool affordances (what tools can do)
    - Action primitives (executable operations)
    - Planning states

    This layer grounds language in actions and tools.
    """

    def __init__(
        self,
        d_input: int,
        d_output: int,
        n_tool_types: int = 8,  # Common tool categories
        n_action_primitives: int = 16,
        dropout: float = 0.1,
    ):
        """
        Args:
            d_input: Input dimension
            d_output: Output dimension
            n_tool_types: Number of tool categories
            n_action_primitives: Number of basic actions
            dropout: Dropout probability
        """
        super().__init__(d_input, d_output, dropout)
        self.n_tool_types = n_tool_types
        self.n_action_primitives = n_action_primitives

        # Input projection
        self.input_proj = nn.Linear(d_input, d_output)

        # Tool affordance detector
        self.tool_detector = nn.Sequential(
            nn.Linear(d_output, d_output // 2),
            nn.ReLU(),
            nn.Linear(d_output // 2, n_tool_types),
        )

        # Action primitive classifier
        self.action_classifier = nn.Sequential(
            nn.Linear(d_output, d_output // 2),
            nn.ReLU(),
            nn.Linear(d_output // 2, n_action_primitives),
        )

        # Goal extractor (via attention pooling)
        self.goal_query = nn.Parameter(torch.randn(1, d_output))
        self.goal_attention = nn.MultiheadAttention(
            embed_dim=d_output,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(d_output + n_tool_types + n_action_primitives, d_output),
            nn.LayerNorm(d_output),
            nn.GELU(),
            self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Agentic projection.

        Args:
            x: Logical representations [batch, seq_len, d_input]

        Returns:
            Agentic representations [batch, seq_len, d_output]
        """
        batch, seq_len, _ = x.shape

        # Project
        h = self.input_proj(x)  # [batch, seq_len, d_output]

        # Detect tool affordances
        tool_scores = self.tool_detector(h)  # [batch, seq_len, n_tool_types]
        tool_probs = torch.sigmoid(tool_scores)

        # Classify action primitives
        action_scores = self.action_classifier(h)  # [batch, seq_len, n_action_primitives]
        action_probs = torch.softmax(action_scores, dim=-1)

        # Extract goal (via attention pooling)
        goal_query = self.goal_query.expand(batch, 1, -1)
        goal_repr, _ = self.goal_attention(
            query=goal_query,
            key=h,
            value=h,
        )  # [batch, 1, d_output]

        # Broadcast goal to all positions
        goal_broadcast = goal_repr.expand(-1, seq_len, -1)

        # Fuse all components
        combined = torch.cat([
            goal_broadcast,
            tool_probs,
            action_probs,
        ], dim=-1)

        agentic = self.fusion(combined)

        return agentic


# ============================================================================
# Multi-Layer Semantic Fusion
# ============================================================================

class SemanticLayerFusion(nn.Module):
    """
    Fuse multi-layer semantic representations.

    Combines lexical, conceptual, logical, and agentic layers
    into final token embeddings.

    Fusion strategies:
    - Concatenation + projection
    - Weighted sum (learnable weights)
    - Attention-based fusion
    """

    def __init__(
        self,
        d_model: int,
        fusion_strategy: Literal['concat', 'weighted', 'attention'] = 'attention',
        dropout: float = 0.1,
    ):
        """
        Args:
            d_model: Model dimension (same for all layers)
            fusion_strategy: How to fuse layers
            dropout: Dropout probability
        """
        super().__init__()
        self.d_model = d_model
        self.fusion_strategy = fusion_strategy
        self.n_layers = 4  # Lexical, conceptual, logical, agentic

        if fusion_strategy == 'concat':
            # Concatenate all layers, then project
            self.fusion = nn.Sequential(
                nn.Linear(d_model * self.n_layers, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif fusion_strategy == 'weighted':
            # Learnable weights for each layer
            self.layer_weights = nn.Parameter(
                torch.ones(self.n_layers) / self.n_layers
            )
        elif fusion_strategy == 'attention':
            # Attention over layers
            self.layer_attention = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=4,
                dropout=dropout,
                batch_first=True,
            )
            self.query_proj = nn.Linear(d_model * self.n_layers, d_model)

    def forward(
        self,
        lexical: torch.Tensor,
        conceptual: torch.Tensor,
        logical: torch.Tensor,
        agentic: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse semantic layers.

        Args:
            lexical: [batch, seq_len, d_model]
            conceptual: [batch, seq_len, d_model]
            logical: [batch, seq_len, d_model]
            agentic: [batch, seq_len, d_model]

        Returns:
            Fused representation [batch, seq_len, d_model]
        """
        if self.fusion_strategy == 'concat':
            # Concatenate and project
            combined = torch.cat([lexical, conceptual, logical, agentic], dim=-1)
            fused = self.fusion(combined)

        elif self.fusion_strategy == 'weighted':
            # Weighted sum
            weights = F.softmax(self.layer_weights, dim=0)
            fused = (
                weights[0] * lexical +
                weights[1] * conceptual +
                weights[2] * logical +
                weights[3] * agentic
            )

        elif self.fusion_strategy == 'attention':
            # Stack layers as sequence
            layers = torch.stack([lexical, conceptual, logical, agentic], dim=2)
            # layers: [batch, seq_len, n_layers, d_model]

            batch, seq_len, n_layers, d_model = layers.shape

            # Reshape for attention
            layers_flat = layers.reshape(batch * seq_len, n_layers, d_model)

            # Query from concatenated representation
            query_input = layers.reshape(batch, seq_len, -1)
            query = self.query_proj(query_input).reshape(batch * seq_len, 1, d_model)

            # Attend over layers
            fused_flat, _ = self.layer_attention(
                query=query,
                key=layers_flat,
                value=layers_flat,
            )

            fused = fused_flat.reshape(batch, seq_len, d_model)

        return fused


# ============================================================================
# Complete Multi-Layer Semantic Embedding
# ============================================================================

class MultiLayerSemanticEmbedding(nn.Module):
    """
    Complete multi-layer semantic embedding pipeline.

    Architecture:
        Input IDs
          ↓
        Base Embedding (manifold-constrained)
          ↓
        ├─ Lexical Layer
        ├─ Conceptual Layer (from lexical)
        ├─ Logical Layer (from conceptual)
        └─ Agentic Layer (from logical)
          ↓
        Fusion
          ↓
        Final Embeddings
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        base_embedding: nn.Module,  # Manifold embedding from previous file
        fusion_strategy: Literal['concat', 'weighted', 'attention'] = 'attention',
        enable_lexical: bool = True,
        enable_conceptual: bool = True,
        enable_logical: bool = True,
        enable_agentic: bool = True,
        dropout: float = 0.1,
    ):
        """
        Args:
            vocab_size: Vocabulary size
            d_model: Model dimension
            base_embedding: Base manifold embedding layer
            fusion_strategy: How to fuse semantic layers
            enable_*: Enable specific semantic layers
            dropout: Dropout probability
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.base_embedding = base_embedding

        # Semantic layers
        self.lexical = LexicalLayer(d_model, d_model, dropout=dropout) if enable_lexical else None
        self.conceptual = ConceptualLayer(d_model, d_model, dropout=dropout) if enable_conceptual else None
        self.logical = LogicalLayer(d_model, d_model, dropout=dropout) if enable_logical else None
        self.agentic = AgenticLayer(d_model, d_model, dropout=dropout) if enable_agentic else None

        # Fusion
        self.fusion = SemanticLayerFusion(
            d_model=d_model,
            fusion_strategy=fusion_strategy,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward through multi-layer semantic embedding.

        Args:
            input_ids: Token IDs [batch, seq_len]
            return_layer_outputs: Return individual layer outputs

        Returns:
            embeddings: Final fused embeddings [batch, seq_len, d_model]
            layer_outputs: Optional dictionary with individual layers
        """
        # Base embedding (manifold-constrained)
        base_emb, _ = self.base_embedding(input_ids)

        # Semantic layers (hierarchical)
        lexical = self.lexical(base_emb) if self.lexical else base_emb
        conceptual = self.conceptual(lexical) if self.conceptual else lexical
        logical = self.logical(conceptual) if self.logical else conceptual
        agentic = self.agentic(logical) if self.agentic else logical

        # Fusion
        fused = self.fusion(lexical, conceptual, logical, agentic)

        # Return
        layer_outputs = None
        if return_layer_outputs:
            layer_outputs = {
                'base': base_emb,
                'lexical': lexical,
                'conceptual': conceptual,
                'logical': logical,
                'agentic': agentic,
            }

        return fused, layer_outputs


# ============================================================================
# Factory Functions
# ============================================================================

def create_semantic_embedding(
    vocab_size: int,
    d_model: int,
    base_embedding: nn.Module,
    fusion_strategy: str = 'attention',
    mobile_optimized: bool = False,
) -> MultiLayerSemanticEmbedding:
    """
    Factory to create semantic embedding.

    Args:
        vocab_size: Vocabulary size
        d_model: Model dimension
        base_embedding: Base manifold embedding
        fusion_strategy: Fusion strategy
        mobile_optimized: Disable some layers for mobile

    Returns:
        MultiLayerSemanticEmbedding
    """
    if mobile_optimized:
        # Mobile: disable logical and agentic for speed
        return MultiLayerSemanticEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            base_embedding=base_embedding,
            fusion_strategy='weighted',  # Faster than attention
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=False,  # Skip
            enable_agentic=False,  # Skip
            dropout=0.0,
        )
    else:
        # Full semantic layers
        return MultiLayerSemanticEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            base_embedding=base_embedding,
            fusion_strategy=fusion_strategy,
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=True,
            enable_agentic=True,
            dropout=0.1,
        )


# ============================================================================
# Configuration
# ============================================================================

class SemanticLayerConfig:
    """Configuration for semantic layers."""

    def __init__(
        self,
        fusion_strategy: str = 'attention',
        enable_lexical: bool = True,
        enable_conceptual: bool = True,
        enable_logical: bool = True,
        enable_agentic: bool = True,
        n_concept_types: int = 4,
        n_relation_types: int = 3,
        n_tool_types: int = 8,
        n_action_primitives: int = 16,
        dropout: float = 0.1,
    ):
        self.fusion_strategy = fusion_strategy
        self.enable_lexical = enable_lexical
        self.enable_conceptual = enable_conceptual
        self.enable_logical = enable_logical
        self.enable_agentic = enable_agentic
        self.n_concept_types = n_concept_types
        self.n_relation_types = n_relation_types
        self.n_tool_types = n_tool_types
        self.n_action_primitives = n_action_primitives
        self.dropout = dropout

    def to_dict(self) -> Dict:
        return self.__dict__

    @classmethod
    def from_dict(cls, config_dict: Dict):
        return cls(**config_dict)

    @classmethod
    def full_preset(cls):
        """Full semantic layers (server)."""
        return cls(
            fusion_strategy='attention',
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=True,
            enable_agentic=True,
        )

    @classmethod
    def mobile_preset(cls):
        """Mobile: lexical + conceptual only."""
        return cls(
            fusion_strategy='weighted',
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=False,
            enable_agentic=False,
            dropout=0.0,
        )

    @classmethod
    def agentic_preset(cls):
        """Agentic-focused (for tool use)."""
        return cls(
            fusion_strategy='attention',
            enable_lexical=True,
            enable_conceptual=True,
            enable_logical=True,
            enable_agentic=True,
            n_tool_types=16,  # More tool types
            n_action_primitives=32,
        )
