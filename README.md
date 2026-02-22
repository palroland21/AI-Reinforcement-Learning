# AI Reinforcement Learning – Pacman 🎮🧠

Reinforcement Learning implementations for the **UC Berkeley Pacman AI** project.  
In this project, the agent learns better decision-making from rewards and experience using **Value Iteration**, **Q-Learning**, and **Approximate Q-Learning**. The implementations were tested on **Gridworld** and **Pacman** to verify that the agent learns meaningful policies (not random behavior).

> Project report/details: see `AI__Reinforcement_Learning.pdf`.

---

## ✅ What’s implemented

### Q1 — Value Iteration (MDP planning)
Implemented `ValueIterationAgent` in `valueIterationAgents.py`:
- Computes state values **without interacting** with the environment (uses the MDP model).
- Uses **synchronous updates**: builds `newValues` (V_{k+1}) from old `self.values` (V_k), then updates all states at once.
- Terminal states return value **0**.

Core formulas:
- **Q-value**
  \[
  Q(s,a)=\sum_{s'} T(s,a,s')\cdot (R(s,a,s') + \gamma V(s'))
  \]
- **Value update**
  \[
  V(s)=\max_a Q(s,a)
  \]

---

### Q2 — Bridge Crossing Analysis
In `analysis.py` (`question2()`), parameters were chosen so the agent prefers crossing the narrow bridge:
- `discount = 0.9`
- `noise = 0.0`

Reason: with `noise = 0.0` the movement is deterministic, so the risky bridge becomes the best (shortest) path.

---

### Q3 — Policies (discount / noise / livingReward)
In `analysis.py` (`question3a`–`question3e`), tuned parameters to force different optimal policies on `DiscountGrid`:

- **3a**: prefer `+1` and risk the cliff  
  `discount=0.2, noise=0.0, livingReward=-0.1`

- **3b**: prefer `+1` but avoid the cliff  
  `discount=0.2, noise=0.2, livingReward=-0.1`

- **3c**: prefer `+10` and risk the cliff  
  `discount=0.9, noise=0.0, livingReward=-0.2`

- **3d**: prefer `+10` but avoid the cliff  
  `discount=0.9, noise=0.2, livingReward=-0.1`

- **3e**: avoid terminal exits (keep moving)  
  `discount=0.96, noise=0.2, livingReward=0.4`

---

### Q4 — Prioritized Sweeping Value Iteration
Implemented `PrioritizedSweepingValueIterationAgent` in `valueIterationAgents.py`:
- Computes **predecessors** for each state.
- Uses a **PriorityQueue** ordered by the value-change magnitude:
  \[
  diff = |V(s) - \max_a Q(s,a)|
  \]
- Pops the most important state, updates it, then updates priorities for its predecessors.
- Uses a threshold `theta` to ignore tiny changes.

---

### Q5 & Q6 — Q-Learning + Epsilon-Greedy Exploration
Implemented `QLearningAgent` in `qlearningAgents.py`:
- Stores `Q(s,a)` values using `util.Counter` (unseen pairs default to `0.0`).
- Learns from experience using the standard update rule:
  \[
  Q(s,a)\leftarrow (1-\alpha)Q(s,a)+\alpha\left[r+\gamma\max_{a'}Q(s',a')\right]
  \]
- Uses **epsilon-greedy** in `getAction()`:
  - with probability `ε` choose a random legal action (explore)
  - otherwise choose the best action from Q-values (exploit)
- Tie-breaking between best actions is random.

---

### Q7 — Bridge Crossing Revisited
Returned **`NOT POSSIBLE`** in `analysis.py` for learning a near-certain optimal policy in only **50 episodes** with constant `(ε, α)`:
- small `ε` → not enough exploration
- large `ε` → too much randomness even after learning
- large `α` → unstable updates
- small `α` → too slow learning in 50 episodes

---

### Q8 — Q-Learning and Pacman
No extra implementation needed; verified via autograder that the Q-learning agent runs correctly in Pacman.

---

### Q9 — Approximate Q-Learning
Implemented `ApproximateQAgent` in `qlearningAgents.py`:
- Computes Q-values from **features + weights** (generalization):
  \[
  Q(s,a)=\sum_i w_i \cdot f_i(s,a)
  \]
- Updates weights using:
  \[
  difference = (r + \gamma \max_{a'}Q(s',a')) - Q(s,a)
  \]
  \[
  w_i \leftarrow w_i + \alpha \cdot difference \cdot f_i(s,a)
  \]
- Printed learned weights at the end for debugging/inspection.

---

## 📁 Project structure (typical)
- `valueIterationAgents.py` – ValueIterationAgent, PrioritizedSweepingValueIterationAgent
- `qlearningAgents.py` – QLearningAgent, ApproximateQAgent
- `analysis.py` – parameter tuning for policy behavior
- `gridworld.py` – Gridworld experiments
- `pacman.py`, `game.py`, `util.py` – Berkeley framework
- `autograder.py` – grading script

---

## ▶️ How to run

### Requirements
- Python 3.x
- Berkeley Pacman project files included in the repo

### Example commands

Run Gridworld (visualize policies):
```bash
python gridworld.py -a value -i 100
python gridworld.py -a q -k 50
