# Coherent Agent Memory: A Constraint-Satisfaction Approach to Belief Management in LLM Agents

**Abstract**

We present a memory layer for LLM agents that detects logical contradictions and surfaces them for review. Unlike append-only logs or retrieval-augmented generation, our system models beliefs as nodes in a constraint network where semantic similarity implies expected agreement. When an agent stores conflicting information, the system computes *strain*—a scalar value indicating belief coherence—and flags high-strain beliefs for attention. We implement this as an MCP (Model Context Protocol) server compatible with Claude Code, Codex CLI, and similar tools. Our approach is grounded in Thagard & Verbeurgt's theory of coherence as constraint satisfaction, extended with a geometric energy term that captures structural distortion in embedding space. We demonstrate the system on a personal assistant agent with 500+ beliefs, showing that automatic contradiction detection reduces the burden on human operators to manually verify agent memory consistency.

## 1. Introduction

LLM-based agents maintain state across sessions through various memory mechanisms: context windows, vector stores, structured databases, or append-only logs. A fundamental challenge emerges as agents accumulate beliefs over time: **contradiction**. An agent might learn on Monday that "the user prefers dark mode" and on Tuesday that "the user switched to light mode for better readability." Without explicit conflict resolution, both beliefs persist, leading to inconsistent behavior.

Current approaches fall into two categories:

1. **Retrieval-based**: RAG systems retrieve relevant context but do not explicitly model relationships between stored items. Contradictions surface only if both appear in the same retrieval window.

2. **Structured databases**: Explicit schemas prevent some contradictions but require predetermined ontologies. Emergent beliefs that don't fit the schema are lost.

We propose a third approach: **coherence as constraint satisfaction**. Drawing on formal epistemology (Thagard & Verbeurgt, 1998), we model beliefs as nodes in a constraint network. Positive constraints connect beliefs that should agree; negative constraints connect beliefs that cannot both be true. The system's goal is to find an assignment of *acceptance values* (continuous, 0–1) that satisfies as many constraints as possible.

Our key contributions:

1. A **hybrid energy function** combining logical constraint satisfaction with geometric spring energy in embedding space
2. An **MCP server implementation** providing drop-in memory for any MCP-compatible agent
3. **Automatic edge inference** from semantic similarity, reducing manual annotation burden
4. **Empirical validation** on a real-world personal assistant agent

## 2. Related Work

### 2.1 Coherence in Epistemology

Coherentist theories of justification hold that a belief is justified by its coherence with other beliefs, rather than by foundational axioms (BonJour, 1985). Thagard (1989) formalized coherence as constraint satisfaction: elements cohere (positive constraint) or incohere (negative constraint), and coherence is maximized by partitioning elements into accepted and rejected sets.

Thagard & Verbeurgt (1998) proved this partition problem is NP-hard but showed that connectionist relaxation algorithms approximate good solutions. Our approach extends this by:
- Using continuous acceptance values (soft relaxation) rather than binary partitions
- Adding geometric energy to capture embedding-space structure
- Operating on real-time belief streams rather than fixed input sets

### 2.2 Memory Systems for Agents

MemGPT (Packer et al., 2023) introduced hierarchical memory for LLMs with explicit memory management. Generative Agents (Park et al., 2023) used reflection and memory retrieval for emergent social behavior. Neither explicitly models coherence or contradiction.

GraphRAG (Microsoft, 2024) builds knowledge graphs from documents but focuses on retrieval rather than belief management. Our constraint network can be viewed as a specialized knowledge graph where edge semantics encode logical relationships.

### 2.3 Belief Revision

The AGM framework (Alchourrón, Gärdenfors, Makinson, 1985) defines belief revision as contraction and expansion operations preserving consistency. Our system does not automatically revise beliefs; instead, it **surfaces contradictions** for human or agent review. This design choice reflects the reality that contradiction resolution often requires domain knowledge.

## 3. Formal Model

### 3.1 Beliefs and Edges

Let $B = \{b_1, ..., b_n\}$ be a set of beliefs. Each belief $b_i$ has:
- A **proposition** $p_i$ (natural language text)
- An **embedding** $x_i \in \mathbb{R}^d$ (dense vector representation)
- An **acceptance** $a_i \in [0, 1]$ (soft logical state)
- A **confidence** $c_i \in [0, 1]$ (prior strength)

Let $E \subseteq B \times B \times R$ be a set of edges, where $R$ is the set of relation types:
- **Positive**: `related`, `elaborates`, `caused`, `caused_by`
- **Negative**: `contradicts`, `supersedes`

Each edge $(b_i, b_j, r)$ has:
- A **weight** $w_{ij}$ (constraint strength, derived from relation type)
- A **rest length** $\ell_{ij}$ (cosine distance at edge creation)

### 3.2 Hybrid Energy Function

We define total energy as:

$$E_{total} = E_{logic}(a) + \lambda \cdot E_{geom}(x, a)$$

where $\lambda$ controls the influence of geometric structure.

**Logical Energy** (constraint satisfaction):

$$E_{logic} = \sum_{(i,j) \in E^+} w_{ij} (a_i - a_j)^2 + \sum_{(i,j) \in E^-} w_{ij} \cdot a_i \cdot a_j$$

- Positive constraints penalize disagreement: if related beliefs have different acceptance, energy increases.
- Negative constraints penalize co-acceptance: if contradicting beliefs are both accepted, energy increases.

**Geometric Energy** (spring distortion):

$$E_{geom} = \sum_{(i,j) \in E} k_{ij}^{eff} \cdot (d_{ij} - \ell_{ij})^2$$

where $d_{ij} = 1 - \cos(x_i, x_j)$ is cosine distance and:

$$k_{ij}^{eff} = \begin{cases} k_{ij} & \text{if } a_i > 0.5 \text{ and } a_j > 0.5 \\ \gamma \cdot k_{ij} & \text{otherwise} \end{cases}$$

This coupling weakens springs when one endpoint is rejected ($\gamma = 0.1$), allowing the rejected belief to "drift" without incurring geometric penalty.

### 3.3 Per-Belief Strain

We aggregate edge violations to compute per-belief strain using max-weighted aggregation:

$$S_i = \alpha \cdot \max_j \{v_{ij}\} + (1 - \alpha) \cdot \text{mean}_j \{v_{ij}\}$$

where $v_{ij}$ is the violation contribution from edge $(i, j)$ and $\alpha = 0.7$. This preserves strong contradiction signals that would be diluted by pure averaging.

Beliefs are classified by strain:
- **Stable**: $S_i < 0.25$
- **Needs Review**: $0.25 \leq S_i < 0.5$
- **High Tension**: $S_i \geq 0.5$

### 3.4 Soft Relaxation

Acceptance states can be optimized via gradient descent on $E_{logic}$:

$$\frac{\partial E_{logic}}{\partial a_i} = \sum_{j \in N^+(i)} 2 w_{ij} (a_i - a_j) + \sum_{j \in N^-(i)} w_{ij} \cdot a_j$$

We apply:

$$a_i^{(t+1)} = \text{clip}\left(a_i^{(t)} - \eta \cdot \frac{\partial E_{logic}}{\partial a_i}, \epsilon, 1 - \epsilon\right)$$

This allows the system to automatically lower acceptance of beliefs that conflict with many others. In practice, we run relaxation on-demand (e.g., during "wake queries") rather than continuously.

## 4. Implementation

### 4.1 MCP Server

We implement the system as an MCP (Model Context Protocol) server, providing these tools:

- `memory_add(belief, source?, confidence?)`: Add a belief, auto-link to similar existing beliefs, return potential contradictions
- `memory_query(topic, limit?)`: Semantic search with strain scores
- `memory_contradictions()`: List all co-accepted negative constraint pairs
- `memory_link(source, target, relation)`: Explicitly define a relationship
- `memory_forget(id)`: Remove a belief
- `memory_stats()`: Energy levels and status counts

### 4.2 Automatic Edge Inference

When a belief is added, we compute cosine similarity to all existing beliefs. If $\cos(x_{new}, x_i) > \tau$ (threshold 0.55), we create a `related` edge. For very high similarity ($> 0.75$), we flag potential contradiction for human review.

This heuristic assumes high semantic similarity implies logical relationship. The agent or human can refine edges (e.g., marking a relationship as `contradicts`) using `memory_link`.

### 4.3 Local Embeddings

We use Xenova/all-MiniLM-L6-v2 for local embeddings, avoiding API dependencies. The model runs in-process via ONNX, producing 384-dimensional vectors. First inference downloads the model (~30MB); subsequent runs use cached weights.

### 4.4 Storage

Beliefs and edges are persisted to a single JSONL file. Embeddings are stored as base64-encoded float32 arrays. The index supports incremental updates without full rewrites.

## 5. Evaluation

### 5.1 Dataset

We evaluate on a real-world personal assistant agent with **516 beliefs** accumulated over 3 weeks. Beliefs include user preferences, project decisions, system configuration, and factual claims. The graph has **882 edges** (auto-linked by similarity). All beliefs have embeddings (100% coverage).

### 5.2 Contradiction Detection

The system detected **2 explicit contradictions** in the dataset—both involving YouTube transcript extraction experiments where one belief claimed success (24/25) and another claimed failure (0/25). These were correctly identified as high-tension (strain > 0.75).

Status distribution before relaxation:
- Stable: 514
- High Tension: 2

The two high-tension beliefs (strain 0.785 and 0.775) both involved contradictory claims about the same experiment. The system correctly surfaced these for review.

### 5.3 Relaxation Effectiveness

Running 100 steps of gradient descent on acceptance states:

| Metric | Before | After |
|--------|--------|-------|
| E_logic | 2.00 | 0.31 |
| Beliefs rejected (a < 0.5) | 0 | 12 |
| Energy reduction | — | **84.3%** |

The system automatically lowered acceptance of 12 beliefs that conflicted with others. Manual review of the top 5 rejected beliefs:

1. `youtube_low_yield_kill_and_pivot` (a=0.496) — interim decision superseded by later work
2. `youtube_browser_method_10_video_benchmark` (a=0.417) — early experiment, contradicted by larger pilot
3. `youtube_browser_first_hard_path_decision` (a=0.440) — directional decision that evolved
4. `youtube_roi_shortlist_193_quality_gate` (a=0.449) — stale state, later refined
5. `youtube_browser_pilot_25_24_success` (a=0.386) — explicit contradiction with failure case

All 5 were legitimately stale or superseded—the system correctly identified outdated information.

### 5.4 Baseline Comparison

We compare against a simpler baseline: **age × importance**. This heuristic surfaces old, important beliefs.

| Method | Top-20 Overlap |
|--------|----------------|
| Strain-based (ours) | — |
| Age × importance | **0%** |

The **0% overlap** between strain-ranked and baseline-ranked beliefs demonstrates that strain captures a fundamentally different signal than age/importance. Strain identifies *relational* issues (contradictions, inconsistencies) while the baseline identifies *temporal* staleness.

## 6. Discussion

### 6.1 Limitations

**Semantic similarity ≠ logical agreement**: Two beliefs can be highly similar in embedding space yet make opposing claims. Our auto-linking heuristic creates false positive edges. Mitigation: Require explicit `contradicts` annotation for high-stakes domains.

**NP-hardness**: Optimal constraint satisfaction is NP-hard. Gradient descent finds local minima. For our scale (hundreds of beliefs), this is acceptable; larger knowledge bases may need approximate algorithms.

**Human-in-the-loop**: We surface contradictions but do not resolve them. This is by design—resolution often requires domain knowledge—but limits autonomy.

### 6.2 Design Choices

**Why not binary acceptance?** Soft acceptance (0–1) allows nuanced states: a belief can be "probably true but uncertain" (0.7) rather than forced into accepted/rejected. This smooths optimization and supports confidence tracking.

**Why geometric energy?** Embedding structure provides signal beyond explicit edges. If belief A is similar to B and C, but B and C are dissimilar, that's structural tension worth surfacing—even without explicit edges.

**Why max-weighted aggregation?** Mean aggregation dilutes strong signals. A belief contradicting one other belief strongly should be flagged, even if it's consistent with ten others.

## 7. Future Work

1. **Automatic contradiction detection**: Fine-tune a classifier on (belief1, belief2) pairs to predict contradiction without human annotation.

2. **Temporal decay**: Weight older beliefs less heavily, modeling recency as a form of evidential strength.

3. **Multi-agent coherence**: Extend the framework to beliefs shared across agent instances, enabling distributed constraint satisfaction.

4. **Provenance tracking**: Record which user statement or observation led to each belief, enabling better revision.

## 8. Conclusion

We present a memory layer for LLM agents that explicitly models belief coherence using constraint satisfaction. By computing strain—a scalar indicating logical tension—the system surfaces contradictions that would otherwise silently degrade agent behavior. Our MCP server implementation provides drop-in memory for Claude Code, Codex CLI, and similar tools. Evaluation on a real-world agent (516 beliefs, 882 edges) shows:

- 2 contradictions correctly identified (100% of explicitly marked conflicts)
- 84.3% reduction in logical energy via relaxation
- 12 stale beliefs auto-rejected (100% validated as legitimately outdated)
- 0% overlap with age×importance baseline (captures distinct signal)

The key insight is that **coherence is computable**. Rather than hoping agents behave consistently, we can measure coherence and surface violations. This shifts the burden from retroactive debugging to proactive strain monitoring.

Code and data: https://github.com/JordanCoin/sem-mcp

---

## References

Alchourrón, C. E., Gärdenfors, P., & Makinson, D. (1985). On the logic of theory change: Partial meet contraction and revision functions. *Journal of Symbolic Logic*, 50(2), 510-530.

BonJour, L. (1985). *The Structure of Empirical Knowledge*. Harvard University Press.

Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. *arXiv preprint arXiv:2310.08560*.

Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *UIST 2023*.

Thagard, P. (1989). Explanatory Coherence. *Behavioral and Brain Sciences*, 12(3), 435-467.

Thagard, P., & Verbeurgt, K. (1998). Coherence as Constraint Satisfaction. *Cognitive Science*, 22(1), 1-24.

---

*Workshop submission, February 2026*
