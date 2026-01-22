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
| **Compositional Planning** | Complete VirtualHome tasks with +20% success rate compared with vanilla MCTS given the same compute |
| **Code Generation** | More reliable search through solution spaces |
| **Tool Use** | Efficient planning over action sequences |

---

## Overview

Standard MCTS estimates node values using only **on-policy** rollouts—trajectories sampled from the current policy. This wastes information from rollouts that explored different branches.

DR-MCTS introduces a **hybrid estimator** that combines:
1. **On-policy estimate** (V_MCTS): Traditional MCTS backup
2. **Off-policy estimate** (V_DR): Doubly robust estimator using all simulation data

The hybrid value function:

$$V_{\text{hybrid}} = \beta \cdot V_{\text{MCTS}} + (1-\beta) \cdot V_{\text{DR}}$$

where $\beta^*$ is chosen to **minimize variance**:

$$\beta^* = \frac{\text{Var}(V_{\text{DR}})}{\text{Var}(V_{\text{MCTS}}) + \text{Var}(V_{\text{DR}})}$$

### Theoretical Guarantees

1. **Unbiasedness**: For any $\beta \in [0,1]$, the hybrid estimator remains unbiased
2. **Variance Reduction**: $\beta^*$ achieves $\text{Var}(V_{\text{hybrid}}) \leq \min\{\text{Var}(V_{\text{MCTS}}), \text{Var}(V_{\text{DR}})\}$
3. **Sample Complexity**: $N_{\text{DR-MCTS}} = O\left(\rho \cdot \frac{\sigma^2}{\Delta^2} \cdot \frac{\log|A|}{\delta}\right)$ where $\rho < 1$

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

**Go Experiments:**
```bash
python experiments/Go_comparison.py --game-type go \
  --algorithms MCTS MCTS-DR-betaStar --rollouts 100 --games 50
```

**Atari Experiments:**
```bash
python experiments/Go_comparison.py --game-type atari \
  --algorithms MCTS MCTS-DR-betaStar --rollouts 100 --games 30
```

**GSM8K Experiments:**
```bash
python experiments/reasoning_evaluation.py \
  --task gsm8k \
  --num_problems 100 \
  --simulation_num 10 \
  --estimators dr_var \
  --model gpt-4o-mini
```

**VirtualHome Experiments:**
```bash
python src/virtualhome/mcts_agent.py \
  --simulation_num 100 \
  --estimator dr \
  --model gpt-3.5-turbo-0125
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

For a trajectory $\tau = (s_0, a_0, r_0, \ldots, s_T)$, the DR estimator is:

$$V_{\text{DR}}(s) = \sum_{t} \gamma^t \cdot \rho_t \cdot (r_t - \hat{Q}(s_t, a_t)) + \hat{V}(s_0)$$

where:
- $\rho_t = \prod_{i=0}^{t} \frac{\pi(a_i|s_i)}{\mu(a_i|s_i)}$ is the importance ratio
- $\hat{Q}, \hat{V}$ are value function estimates (from MCTS statistics)

The "doubly robust" property: the estimator is consistent if **either** the behavior policy or value function is correctly specified.

### Adaptive β Selection

At each node, we estimate variances online and compute:

$$\beta^* = \begin{cases} \frac{\text{Var}(V_{\text{DR}})}{\text{Var}(V_{\text{MCTS}}) + \text{Var}(V_{\text{DR}})} & \text{if } \text{Var}(V_{\text{MCTS}}) + \text{Var}(V_{\text{DR}}) > 0 \\ \beta_{\text{base}} & \text{otherwise (fallback)} \end{cases}$$

This adapts the mixing coefficient based on observed estimation quality.

---

## Project Structure

```
doubly-robust-mcts/
├── experiments/
│   ├── Go_comparison.py           # Tournament runner for Go and Atari
│   └── reasoning_evaluation.py    # GSM8K reasoning evaluation
├── src/
│   ├── core/
│   │   ├── MCTS_class.py          # Core algorithms: MCTS, IS-MCTS, DR-MCTS
│   │   ├── Games.py               # Game environments (SmallGo, Atari)
│   │   ├── MCTS_DR_Atari.py       # Atari-specific implementation
│   │   └── neural_enhanced_mcts.py # Neural variants (DR-MCTS-NN, AlphaZero)
│   ├── baselines/
│   │   ├── boltzmann_mcts.py      # MENTS, BTS, DENTS implementations
│   │   └── game_adapter.py        # Adapter for baseline algorithms
│   ├── reasoning/
│   │   ├── gsm8k_env.py           # GSM8K environment
│   │   ├── gsm8k_game_adapter.py  # GSM8K problem adapter
│   │   └── reasoning_mcts_agent.py # MCTS agent for reasoning
│   └── virtualhome/
│       ├── mcts_agent.py          # MCTS agent for VirtualHome
│       ├── llm_policy.py          # LLM-based policy
│       └── llm_model.py           # LLM world model
├── vh/                            # VirtualHome simulator integration
├── scripts/                       # Utility scripts
└── requirements.txt
```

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
