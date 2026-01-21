# Doubly Robust Monte Carlo Tree Search

**Improving Sample Efficiency in Tree Search through Variance-Minimizing Off-Policy Estimation**

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](https://manqingliu.github.io/assets/pdf/dr_mcts.pdf)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Key Results

DR-MCTS consistently outperforms baselines across diverse domains:

| Domain | DR-MCTS | Best Baseline | Improvement |
|--------|---------|---------------|-------------|
| **GSM8K** (LLM Reasoning) | **90.2%** | 83.8% (MCTS) | +6.4% accuracy |
| **VirtualHome** (LLM Planning) | **56.5%** | 34.8% (IS-MCTS) | +21.7% success |
| **Go** (Game Playing) | **1996.8 Elo** | 1899.1 (MCTS) | +97.7 Elo (~64% win rate) |
| **Atari** (Game Playing) | **2135.3 Elo** | 2132.8 (MaxMCTS) | Consistent top performer |

---

## Why This Matters

**Each MCTS simulation with LLMs is expensive.** A single rollout requires multiple API calls, making sample efficiency critical for practical LLM reasoning systems.

DR-MCTS addresses this by integrating **doubly robust off-policy estimation** into tree search:
- **Fewer simulations needed** → Lower API costs and latency
- **Better value estimates** → More informed action selection
- **Theoretical guarantees** → Provable variance reduction without sacrificing correctness

### Applications to LLM Reasoning

| Application | What DR-MCTS Enables |
|-------------|---------------------|
| **Math Reasoning** | Solve GSM8K problems with 6.4% higher accuracy using the same compute budget |
| **Compositional Planning** | Complete VirtualHome tasks 3× more often than vanilla MCTS |
| **Code Generation** | More reliable search through solution spaces |
| **Tool Use** | Efficient planning over action sequences |

---

## Overview

Standard MCTS estimates node values using only **on-policy** rollouts—trajectories sampled from the current policy. This wastes information from rollouts that explored different branches.

DR-MCTS introduces a **hybrid estimator** that combines:
1. **On-policy estimate** (V_MCTS): Traditional MCTS backup
2. **Off-policy estimate** (V_DR): Doubly robust estimator using all simulation data

The hybrid value function:

```
V_hybrid = β · V_MCTS + (1-β) · V_DR
```

where **β\*** is chosen to **minimize variance**:

```
β* = Var(V_DR) / (Var(V_MCTS) + Var(V_DR))
```

### Theoretical Guarantees

1. **Unbiasedness**: For any β ∈ [0,1], the hybrid estimator remains unbiased
2. **Variance Reduction**: β* achieves `Var(V_hybrid) ≤ min{Var(V_MCTS), Var(V_DR)}`
3. **Sample Complexity**: `N_DR-MCTS = O(ρ · σ²/Δ² · log|A|/δ)` where ρ < 1

Unlike MaxMCTS (λ-returns), DR-MCTS **preserves asymptotic correctness** while achieving variance reduction.

---

## Quick Start

### Installation

```bash
git clone https://github.com/your-username/doubly-robust-mcts.git
cd doubly-robust-mcts
pip install -r requirements.txt
```

### Run Experiments

```bash
# Go Tournament (Table 1)
python src/Go_comparison.py --game-type go \
  --algorithms MCTS MCTS-DR-betaStar --rollouts 100 --games 50

# Atari Tournament (Table 1)
python src/Go_comparison.py --game-type atari \
  --algorithms MCTS MCTS-DR-betaStar --rollouts 100 --games 30
```

### Basic Usage

```python
from src.core.Games import SmallGo
from src.core.MCTS_class import MCTS_DR

# Initialize game and algorithm
game = SmallGo(board_size=5)
mcts_dr = MCTS_DR(
    exploration_weight=1.414,
    beta_base=0.5,
    lambda_param=0.01,
    gamma=1.0
)

# Run search (100 simulations)
action, value = mcts_dr.mcts_search(game, num_simulations=100)

# Get beta usage statistics
stats = mcts_dr.get_beta_usage_stats()
print(f"Variance-based β*: {stats['variance_based_ratio']:.1%}")
```

---

## Method

### The Doubly Robust Estimator

For a trajectory τ = (s₀, a₀, r₀, ..., sₜ), the DR estimator is:

```
V_DR(s) = Σₜ γᵗ · ρₜ · (rₜ - Q̂(sₜ, aₜ)) + V̂(s₀)
```

where:
- `ρₜ = Πᵢ₌₀ᵗ π(aᵢ|sᵢ) / μ(aᵢ|sᵢ)` is the importance ratio
- `Q̂, V̂` are value function estimates (from MCTS statistics)

The "doubly robust" property: the estimator is consistent if **either** the behavior policy or value function is correctly specified.

### Adaptive β Selection

At each node, we estimate variances online and compute:

```python
if var_mcts + var_dr > 0:
    beta_star = var_dr / (var_mcts + var_dr)
else:
    beta_star = beta_base  # fallback
```

This adapts the mixing coefficient based on observed estimation quality.

---

## Reproducing Paper Results

### Table 1: Elo Ratings (All Algorithms)

```bash
# Go - Full comparison
python src/Go_comparison.py --game-type go \
  --algorithms MCTS MCTS-DR-betaStar MCTS-DR-beta0 MCTS-IS MaxMCTS-lambda05 MENTS BTS DENTS \
  --rollouts 100 --games 50

# Atari - Full comparison
python src/Go_comparison.py --game-type atari \
  --algorithms MCTS MCTS-DR-betaStar MCTS-IS MaxMCTS-lambda05 MENTS BTS DENTS \
  --rollouts 100 --games 30

# Neural variants (requires GPU)
python src/Go_comparison.py --game-type go \
  --algorithms MCTS-DR-betaStar DR-MCTS-NN AlphaZero \
  --rollouts 100 --games 50 --device cuda
```

### Table 8: Target Policy Ablation

```bash
python src/Go_comparison.py --game-type go \
  --algorithms MCTS-DR-betaStar MCTS-DR-epsilon_greedy MCTS-DR-visit_based MCTS-DR-ucb_based \
  --rollouts 100 --games 50
```

### GSM8K Experiments (LLM Math Reasoning)

GSM8K experiments evaluate DR-MCTS on grade-school math problems using LLM-guided tree search.

#### Setup

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-api-key"

# Install additional dependencies
pip install openai tiktoken
```

#### Run DR-MCTS on GSM8K

```bash
# Compare all estimators (Table 2)
cd experiments
python reasoning_evaluation.py \
  --task gsm8k \
  --num_problems 100 \
  --simulation_num 10 \
  --max_steps 10 \
  --estimators mcts is dr dr_var \
  --model gpt-4o-mini \
  --policy_model gpt-4o \
  --verbose

# Run MCTS-DR with variance-minimizing β* (best performer)
python reasoning_evaluation.py \
  --task gsm8k \
  --num_problems 100 \
  --simulation_num 10 \
  --estimators dr_var \
  --beta_base 0.25 \
  --model gpt-4o-mini

# Compare against baselines (MaxMCTS, rStar-Math, Boltzmann methods)
python reasoning_evaluation.py \
  --task gsm8k \
  --num_problems 100 \
  --estimators mcts dr_var maxmcts_lambda05 rstar_math ments bts dents \
  --verbose
```

#### Key GSM8K Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `simulation_num` | MCTS simulations per step | 10 |
| `max_steps` | Maximum reasoning steps | 10 |
| `estimators` | Value estimators to compare | `mcts`, `is`, `dr`, `dr_var` |
| `beta_base` | Base β for DR/IS estimators | 0.25 |
| `model` | World model (state transitions) | gpt-4o-mini |
| `policy_model` | Policy model (action selection) | gpt-4o |

#### Estimator Options

| Estimator | Description |
|-----------|-------------|
| `mcts` | Standard MCTS (β=1) |
| `is` | Importance Sampling with heuristic β |
| `dr` | Doubly Robust with heuristic β |
| `dr_var` | **DR with variance-minimizing β\*** (recommended) |
| `dr_beta0` | DR with fixed β=0 (pure DR) |
| `maxmcts_lambda05` | MaxMCTS with λ=0.5 |
| `rstar_math` | rStar-Math (Guan et al., 2025) |
| `ments`, `bts`, `dents` | Boltzmann exploration methods |

### VirtualHome Experiments (LLM Planning)

VirtualHome experiments require additional setup for the simulator and LLM integration.

#### Setup

```bash
# Clone the LLM-MCTS repository with VirtualHome support
git clone --recurse-submodules https://github.com/your-username/llm-mcts.git
cd llm-mcts

# Install VirtualHome simulator (see vh/vh_sim/README_Download.md)
# Download executable for your platform:
# - Linux: http://virtual-home.org/release/simulator/v2.0/linux_exec.zip
# - macOS: http://virtual-home.org/release/simulator/v2.0/macos_exec.zip
# - Windows: http://virtual-home.org/release/simulator/v2.0/windows_exec.zip

pip install -r requirement.txt
```

#### Run DR-MCTS on VirtualHome

```bash
# Add your OpenAI API key to mcts/virtualhome/llm_model.py and llm_policy.py

# Generate LLM world model
python mcts/virtualhome/llm_model.py

# Run DR-MCTS with LLM policy
python mcts/virtualhome/mcts_agent.py \
  --exploration_constant 24 \
  --max_episode_len 50 \
  --max_depth 20 \
  --simulation_per_act 2 \
  --simulation_num 100 \
  --discount_factor 0.95 \
  --uct_type PUCT \
  --mode simple \
  --estimator dr \
  --model gpt-3.5-turbo-0125
```

#### Key VirtualHome Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `simulation_num` | Number of MCTS simulations | 100 |
| `max_depth` | Maximum search depth | 20 |
| `discount_factor` | Reward discount (γ) | 0.95 |
| `exploration_constant` | UCT exploration constant | 24 |
| `estimator` | Value estimator: `mcts`, `is`, `dr` | `dr` |

### Algorithm Mapping

| Paper Name | Code Name |
|------------|-----------|
| MCTS-DR (β*) | `MCTS-DR-betaStar` |
| MCTS-DR (β=0) | `MCTS-DR-beta0` |
| MCTS-IS | `MCTS-IS` |
| MaxMCTS | `MaxMCTS-lambda05` |
| MENTS | `MENTS` |
| BTS | `BTS` |
| DENTS | `DENTS` |

---

## Project Structure

```
doubly-robust-mcts/
├── src/
│   ├── core/
│   │   ├── MCTS_class.py          # Core algorithms: MCTS, IS-MCTS, DR-MCTS
│   │   ├── Games.py               # Game environments (SmallGo, Atari)
│   │   └── neural_enhanced_mcts.py # Neural variants (DR-MCTS-NN, AlphaZero)
│   ├── baselines/
│   │   ├── boltzmann_mcts.py      # MENTS, BTS, DENTS implementations
│   │   └── game_adapter.py        # Adapter for baseline algorithms
│   └── Go_comparison.py           # Tournament runner
├── scripts/                       # Utility scripts
└── requirements.txt
```

---

## Key Parameters

| Parameter | Description | Default | Go | Atari |
|-----------|-------------|---------|-----|-------|
| `rollouts` | Simulations per move | 100 | 100 | 100 |
| `exploration_weight` | PUCT exploration constant | 1.414 | 1.414 | 1.414 |
| `beta_base` | Fallback β when variance unavailable | 0.5 | 0.5 | 0.5 |
| `lambda_param` | Decay rate for adaptive β | 0.01 | 0.01 | 0.01 |
| `gamma` | Discount factor | 0.95 | 1.0 | 0.99 |

---

## Citation

```bibtex
@article{liu2026drmcts,
  title={Doubly Robust Monte Carlo Tree Search},
  author={Liu, Manqing and Beam, Andrew},
  journal={arXiv preprint},
  year={2026}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
