
import numpy as np
import random

# ==========================================
# AUV OPTIMIZATION USING GREY WOLF OPTIMIZATION
# ==========================================

random.seed(42)
np.random.seed(42)

# 1. AUV parameters
distance = 1000          # Travel distance in meters
target_heading = 30      # Desired heading angle
obstacle_position = 500  # Obstacle position along route

# Propulsion coefficient
k = 2.0

# Reference values for normalization
E_ref = 10000
T_ref = 1000
C_ref = 10000

# Objective function weights
w1 = 0.4
w2 = 0.2
w3 = 0.2
w4 = 0.2

# Design variable limits
lower_bound = np.array([0.5, -90, 2])
upper_bound = np.array([3.0, 90, 10])

# GWO parameters
num_wolves = 30
max_iterations = 100
dimensions = 3


# 2. Fitness function
def fitness(solution):

    speed, heading, safety_distance = solution

    # Energy consumption
    power = k * speed**3
    travel_time = distance / speed
    energy = power * travel_time

    # Path deviation
    path_deviation = (heading - target_heading)**2

    # Obstacle penalty
    obstacle_penalty = 0

    if safety_distance < 5:
        obstacle_penalty = (5 - safety_distance)**2

    # Combined objective function
    total_fitness = (
        w1 * (energy / E_ref)
        + w2 * (travel_time / T_ref)
        + w3 * (path_deviation / C_ref)
        + w4 * obstacle_penalty
    )

    return total_fitness


# 3. Initialize wolves
wolves = np.random.uniform(
    lower_bound,
    upper_bound,
    (num_wolves, dimensions)
)


# 4. Grey Wolf Optimization
for iteration in range(max_iterations):

    # Calculate fitness of all wolves
    fitness_values = np.array([
        fitness(wolf) for wolf in wolves
    ])

    # Sort wolves
    sorted_indices = np.argsort(fitness_values)

    # Identify alpha, beta and delta
    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    # Linearly decrease parameter a
    a = 2 - iteration * (2 / max_iterations)

    # Update wolf positions
    for i in range(num_wolves):

        for j in range(dimensions):

            # Alpha wolf
            r1 = random.random()
            r2 = random.random()

            A1 = 2 * a * r1 - a
            C1 = 2 * r2

            D_alpha = abs(C1 * alpha[j] - wolves[i][j])
            X1 = alpha[j] - A1 * D_alpha

            # Beta wolf
            r1 = random.random()
            r2 = random.random()

            A2 = 2 * a * r1 - a
            C2 = 2 * r2

            D_beta = abs(C2 * beta[j] - wolves[i][j])
            X2 = beta[j] - A2 * D_beta

            # Delta wolf
            r1 = random.random()
            r2 = random.random()

            A3 = 2 * a * r1 - a
            C3 = 2 * r2

            D_delta = abs(C3 * delta[j] - wolves[i][j])
            X3 = delta[j] - A3 * D_delta

            # Update position
            wolves[i][j] = (X1 + X2 + X3) / 3

        # Apply boundary limits
        wolves[i] = np.clip(
            wolves[i],
            lower_bound,
            upper_bound
        )

    # Display progress
    if (iteration + 1) % 10 == 0:
        best_index = np.argmin([
            fitness(wolf) for wolf in wolves
        ])

        print(
            "Iteration:", iteration + 1,
            "Best Fitness:",
            round(fitness(wolves[best_index]), 6)
        )


# 5. Find final best solution
fitness_values = np.array([
    fitness(wolf) for wolf in wolves
])

best_index = np.argmin(fitness_values)
best_solution = wolves[best_index]

best_speed, best_heading, best_clearance = best_solution

# Calculate final results
best_power = k * best_speed**3
best_time = distance / best_speed
best_energy = best_power * best_time


# 6. Display results
print("\n======================================")
print(" AUV OPTIMIZATION USING GWO")
print("======================================")

print("Optimal Speed:",
      round(best_speed, 3), "m/s")

print("Optimal Heading:",
      round(best_heading, 3), "degrees")

print("Optimal Obstacle Clearance:",
      round(best_clearance, 3), "meters")

print("Energy Consumption:",
      round(best_energy, 3), "Joules")

print("Travel Time:",
      round(best_time, 3), "seconds")

print("Best Fitness:",
      round(fitness(best_solution), 6))

print("\nOptimization Completed Successfully!")
