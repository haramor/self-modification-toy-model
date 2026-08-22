# Resource-Constrained Self-Modification

A small proof-of-concept experiment exploring when self-modification remains worthwhile for a resource-bounded agent.

I built this experiment as part of a research proposal on the physical and computational constraints on recursive self-modification. The goal is to explore a simplified question:

**If improving itself consumes finite resources, when should an agent stop self-modifying and spend those resources acting instead?**

## Toy model

At each timestep, an agent chooses between:

1. **Act:** receive reward according to its current capability.
2. **Self-modify:** give up the current action, pay a modification cost, and increase its capability for future steps.

Capability begins at (q_0 = 0.4). Successive improvements have diminishing returns:

[
q_k = 1 - (1-q_0)(1-\alpha)^k,
]

with (\alpha = 0.2).

For each combination of task horizon and modification cost, I solve the finite-horizon decision problem exactly using dynamic programming.

## Result

![Optimal number of self-modifications as modification cost increases](self_modification_thresholds.png)

As the cost of self-modification increases, the optimal policy moves from repeated self-modification to selective modification and eventually to no modification.

The remaining task horizon affects this threshold. In this parameterization, the highest tested modification costs for which the optimal policy still modifies itself are approximately:

| Horizon | Maximum cost supporting modification |
| ------: | -----------------------------------: |
|      25 |                                 2.45 |
|      50 |                                 5.45 |
|     100 |                                11.45 |

This is consistent with the simple intuition that an improvement is only worthwhile when there is enough remaining time for its future reward gains to repay its current cost.

For the first modification, capability increases from 0.40 to 0.52. Comparing acting throughout with modifying once gives the approximate condition

[
0.52(H-1)-C > 0.4H,
]

or

[
C < 0.12H - 0.52.
]

This predicts thresholds of 2.48, 5.48, and 11.48 for horizons of 25, 50, and 100 respectively, closely matching the numerical results.

## Interpretation

This is a toy model, so it provides a simple testable hypothesis: resource constraints can create endogenous stopping conditions for self-modification, and those conditions depend on both the cost of improving and the amount of future work over which an improvement can pay off.

A natural next step would be to test whether similar behavior emerges in self-modifying coding agents when costs such as inference compute, wall-clock time, memory, or energy consumption are explicitly incorporated into the agent's objective.

## Running the experiment

```bash
pip install numpy pandas matplotlib
python self_modification_experiment.py
```

The script regenerates the parameter sweep, results CSV, and figure.
