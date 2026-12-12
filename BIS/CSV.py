
import numpy as np
import random
import math

# -----------------------------------------
# SOLAR ENERGY OPTIMIZATION USING CSA
# -----------------------------------------

random.seed(42)
np.random.seed(42)

# 1. Solar system parameters
G = 1000                 # Solar irradiance W/m2
A = 5                    # Solar panel area m2
beta_opt = 30            # Reference optimal tilt angle

# Design variable limits
beta_min = 0
beta_max = 60

eta_min = 0.10
eta_max = 0.25

# CSA parameters
n_nests = 25
max_iterations = 200
pa = 0.25
alpha = 0.01
levy_beta = 1.5


# 2. Objective function
def solar_power(solution):

    beta, eta = solution

    power = (
        G * A * eta *
        math.cos(math.radians(beta - beta_opt))
    )

    return power


# 3. Fitness function
# CSA minimizes fitness, so maximize power using negative power.
def fitness(solution):

    return -solar_power(solution)


# 4. Generate random nest
def create_nest():

    beta = random.uniform(beta_min, beta_max)
    eta = random.uniform(eta_min, eta_max)

    return np.array([beta, eta])


# 5. Lévy flight using Mantegna's algorithm
def levy_flight():

    sigma = (
        math.gamma(1 + levy_beta)
        * math.sin(math.pi * levy_beta / 2)
        /
        (
            math.gamma((1 + levy_beta) / 2)
            * levy_beta
            * 2 ** ((levy_beta - 1) / 2)
        )
    ) ** (1 / levy_beta)

    u = np.random.normal(0, sigma)
    v = np.random.normal(0, 1)

    step = u / (abs(v) ** (1 / levy_beta))

    return step


# 6. Initialize nests
nests = [create_nest() for _ in range(n_nests)]


# 7. Find best nest
best_nest = min(nests, key=fitness).copy()
best_fitness = fitness(best_nest)


# 8. CSA main loop
for iteration in range(max_iterations):

    # Generate new solutions using Levy flight
    for i in range(n_nests):

        new_nest = nests[i].copy()

        for j in range(2):

            step = levy_flight()

            new_nest[j] += (
                alpha * step *
                (new_nest[j] - best_nest[j])
            )

        # Apply boundary limits
        new_nest[0] = np.clip(
            new_nest[0], beta_min, beta_max
        )

        new_nest[1] = np.clip(
            new_nest[1], eta_min, eta_max
        )

        # Select a random nest
        k = random.randint(0, n_nests - 1)

        # Replace if better
        if fitness(new_nest) < fitness(nests[k]):

            nests[k] = new_nest.copy()

    # Abandon worst nests
    for i in range(n_nests):

        if random.random() < pa:

            nests[i] = create_nest()

    # Update best solution
    current_best = min(nests, key=fitness)

    if fitness(current_best) < best_fitness:

        best_nest = current_best.copy()
        best_fitness = fitness(best_nest)

    # Display progress
    if (iteration + 1) % 20 == 0:

        print(
            "Iteration:", iteration + 1,
            "Maximum Power:",
            round(-best_fitness, 2), "W"
        )


# 9. Display final result
best_beta, best_eta = best_nest

maximum_power = solar_power(best_nest)

energy_per_day = maximum_power * 5 / 1000

print("\n====================================")
print(" SOLAR ENERGY OPTIMIZATION USING CSA")
print("====================================")

print("Optimal Tilt Angle:",
      round(best_beta, 2), "degrees")

print("Optimal Panel Efficiency:",
      round(best_eta * 100, 2), "%")

print("Maximum Solar Power:",
      round(maximum_power, 2), "W")

print("Estimated Daily Energy:",
      round(energy_per_day, 3), "kWh")

print("\nOptimization Completed Successfully!")
