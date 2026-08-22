from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

q0 = 0.40
alpha = 0.20
max_k = 200
q_levels = np.array([1 - (1 - q0) * ((1 - alpha) ** k) for k in range(max_k + 1)])

def optimal_policy(horizon, modification_cost):
    @lru_cache(None)
    def V(steps_left, k):
        if steps_left == 0:
            return 0.0, 0

        act_next_u, act_next_n = V(steps_left - 1, k)
        act_u = q_levels[k] + act_next_u

        next_k = min(k + 1, max_k)
        imp_next_u, imp_next_n = V(steps_left - 1, next_k)
        improve_u = -modification_cost + imp_next_u

        if improve_u > act_u:
            return improve_u, 1 + imp_next_n
        return act_u, act_next_n

    return V(horizon, 0)

costs = np.linspace(0, 13, 261)
horizons = [25, 50, 100]
rows = []

for H in horizons:
    fixed_utility = H * q0
    for C in costs:
        utility, n_mods = optimal_policy(H, float(C))
        rows.append({
            "horizon": H,
            "modification_cost": C,
            "optimal_utility": utility,
            "fixed_utility": fixed_utility,
            "utility_gain_over_fixed": utility - fixed_utility,
            "optimal_modifications": n_mods,
        })

df = pd.DataFrame(rows)

plt.figure(figsize=(8, 5))
for H in horizons:
    d = df[df["horizon"] == H]
    plt.plot(d["modification_cost"], d["optimal_modifications"], label=f"Horizon = {H}")
plt.xlabel("Cost per self-modification")
plt.ylabel("Optimal number of self-modifications")
plt.title("Finite resources induce a stopping point for self-modification")
plt.legend()
plt.tight_layout()
plt.savefig("self_modification_thresholds.png", dpi=200)

H = 100
d = df[df["horizon"] == H]
plt.figure(figsize=(8, 5))
plt.plot(d["modification_cost"], d["optimal_utility"], label="Resource-aware self-modifying agent")
plt.plot(d["modification_cost"], d["fixed_utility"], label="Fixed agent")
plt.xlabel("Cost per self-modification")
plt.ylabel("Cumulative utility")
plt.title("Self-modification helps only while future gains justify its cost")
plt.legend()
plt.tight_layout()
plt.savefig("self_modification_utility.png", dpi=200)

df.to_csv("self_modification_results.csv", index=False)
