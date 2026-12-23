# Autonomous Navigation Agent — Tabular Q-Learning

A reinforcement learning project in which an agent learns to navigate a simulated 5×5 MiniGrid environment and reach a goal. The Q-learning algorithm is implemented from scratch using NumPy, with Gymnasium and MiniGrid providing the environment.

This is my first reinforcement learning navigation project and a foundation for future work combining reinforcement learning, autonomous robotics, and agentic AI.

## Objectives

- Establish a random-agent performance baseline.
- Implement an epsilon-greedy action selection policy and tabular Q-learning.
- Train an agent to reach the goal efficiently.
- Evaluate the learned policy without exploration or further learning.
- Compare the random and trained agents using rewards, steps, and success rates.

## Technologies

- Python
- NumPy
- Pandas
- Gymnasium and MiniGrid
- Plotly and Kaleido (visualization and image export)
- Jupyter Notebook

## Methodology

### 1. Environment and state representation

The agent's state is represented as `(x, y, direction)`. The Q-table has a shape of `(5, 5, 4, 7)`, providing 700 allocated state-action entries. Some entries correspond to unreachable states or actions that are unnecessary in this task.

### 2. Random baseline

A random agent samples actions from the environment's action space. Its total reward, number of steps, and success status are recorded over 100 episodes.

### 3. Q-learning

The agent uses an epsilon-greedy policy: it explores by sampling random actions with probability epsilon and otherwise selects an action with the highest estimated Q-value.

Each transition updates one state-action entry using:

```math
Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right]
```

When a transition terminates the task, the future-value term is set to zero. Episodes stop on either termination or truncation. The Q-table is updated in place.

### 4. Training configuration

| Hyperparameter | Value |
| --- | ---: |
| Training episodes | 1,000 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.1 |
| Epsilon decay per episode | 0.955 |
| Evaluation episodes | 100 |
| Evaluation epsilon | 0.0 |

During evaluation, the trained Q-table is preserved and no learning updates are performed.

## Model Persistence

The trained Q-table is saved as a NumPy `.npy` file after the complete Q-learning training loop finishes. This allows the learned policy to be evaluated in a new notebook session without repeating training.

### Save the trained model

```python
from pathlib import Path

Path("models").mkdir(exist_ok=True)
np.save("models/q_table.npy", q_table)
```

### Load the trained model

```python
q_table = np.load("models/q_table.npy")
```

To evaluate the saved model, run the imports, environment setup and function-definition cells, load the Q-table, and execute the evaluation section with epsilon set to `0.0`. Skip Q-table initialization, reset calls such as `q_table.fill(0)`, training, and Q-learning updates when using the saved model.

The `.npy` file stores the learned Q-values, not the episode-by-episode training history. Training metrics and random baseline metrics must be retained separately if they are needed to regenerate historical charts or comparison tables without rerunning those experiments.

### Reproducibility

For repeatable fresh training runs, initialize NumPy, the environment's action space, and the environment with a fixed seed before each independent experiment. For example:

```python
SEED = 42
np.random.seed(SEED)
env.action_space.seed(SEED)
env.reset(seed=SEED)
```

This is an example seed configuration; use the actual seed from the experiment when reporting its results. Loading the saved Q-table avoids the variability caused by retraining, although evaluation results can still depend on the environment's starting conditions.

## Results

The figures below describe the previously reported 1,000-episode training run and its 100-episode evaluation. Update them if a different training run is saved as the final model.

### Training and evaluation

| Metric | Training (1,000 episodes) | Evaluation (100 episodes) |
| --- | ---: | ---: |
| Average reward | 0.9258 | 0.9460 |
| Average steps per episode | 8.145 | 6.0 |
| Success rate | 99.1% | 100% |

The evaluated policy reached the goal in all 100 evaluation episodes without random exploration. In the reported training run, 76 Q-table entries were non-zero, and the maximum Q-value was approximately 0.9484.

### Random agent vs. Q-learning agent

<!-- Replace the three TBD values with the random-agent results in comparison_df. -->

| Metric | Random agent (100 episodes) | Trained Q-learning agent (100 episodes) |
| --- | ---: | ---: |
| Average reward | 0.2476 | 0.9370 |
| Average steps per episode | 77.82 | 7.0 |
| Success rate | 0.48 | 100% |

The comparison uses the trained agent's evaluation results, not its training results.

## Visualizations

Training and performance comparison charts are exported to the [`result/`](result/) directory as PNG images and/or interactive HTML files. These visualize episode rewards, steps, success rates, and the comparison between the random and trained policies.

[Reward per Episode](result\reward_per_episode.png)
[Steps per Episode](result\steps_per_episode.png)
[Random Agent Success Rate](result\success_rate.png)
[Q-Learning Agent Training Reward per Episode](result\q_learning_training_reward_per_episode.png)
[Q-Learning Agent Training Steps per Episode](result\q_learning_training_steps_per_episode.png)
[Q-Learning Agent Training Success Rate](result\q_learning_training_success_rate.png)
[Average Reward Comparison](result\Average Reward Comparison.png)
[Average Steps Comparison](result/Average Steps Comparison.png)
[verage Success Comparison](result\Average Success Comparison.png)

## Getting Started

1. Clone or download this repository from GitHub and open it in VS Code.
2. Create a Python virtual environment and install the dependencies:

   ```bash
   python -m pip install numpy pandas gymnasium minigrid plotly kaleido jupyter
   ```

3. Open the project notebook and select the environment as its Python kernel.
4. Choose one of the following workflows:

   - **Evaluate a saved model:** Run the environment setup and function definitions, load the saved Q-table, then run the evaluation loop with epsilon set to `0.0`. Run the random baseline if its results are not already available and a comparison is needed.
   - **Train from scratch:** Run the random baseline, initialize the Q-table, train the agent, save the final Q-table, then evaluate and generate comparison charts.

## Limitations

- Evaluation demonstrates performance in the current simulated environment, not generalization to unseen layouts or physical robots.
- The state representation uses the simulator's internal position and direction, rather than real-world sensor observations.
- Reported results come from individual training and evaluation runs; different random seeds may produce different outcomes.
- Tabular Q-learning becomes less practical as the number of possible states increases.

## Future Work

- Test navigation on more complex environments and varying starting conditions.
- Investigate the effect of hyperparameters and random seeds on training stability.
- Explore neural-network-based reinforcement learning with PyTorch.
- Combine learned navigation policies with high-level agentic planning.

## Author

Maharshi Barot
Used AI Tools :- Chat GPT , 
