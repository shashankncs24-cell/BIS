
import random
import math

# ---------------------------------------
# GERBER BEAM OPTIMIZATION USING PSO
# ---------------------------------------

random.seed(42)

# 1. Problem parameters
L = 6.0                  # Beam length (m)
q = 20000.0              # Uniform load (N/m)
E = 200e9                # Young's modulus (N/m^2)
rho = 7850               # Density (kg/m^3)
g = 9.81                 # Gravity (m/s^2)

allowable_stress = 150e6 # Allowable stress (Pa)
allowable_deflection = L / 250

# Design variable limits
b_min, b_max = 0.05, 0.50
h_min, h_max = 0.10, 1.50

# PSO parameters
num_particles = 40
max_iterations = 200

w = 0.7                 # Inertia weight
c1 = 1.5                # Cognitive coefficient
c2 = 1.5                # Social coefficient

penalty = 1000000


# 2. Objective function
def objective(b, h):

    volume = b * h * L
    mass = rho * volume

    weight = mass * g

    return weight


# 3. Constraint calculations
def calculate_constraints(b, h):

    # Moment of inertia
    I = (b * h**3) / 12

    # Maximum bending moment
    M = (q * L**2) / 8

    # Bending stress
    stress = (6 * M) / (b * h**2)

    # Maximum deflection
    deflection = (5 * q * L**4) / (384 * E * I)

    return stress, deflection


# 4. Fitness function
def fitness(position):

    b, h = position

    weight = objective(b, h)

    stress, deflection = calculate_constraints(b, h)

    # Normalized constraint violations
    stress_violation = max(
        0, stress / allowable_stress - 1
    )

    deflection_violation = max(
        0, deflection / allowable_deflection - 1
    )

    # Penalty method
    total_fitness = weight + penalty * (
        stress_violation**2 +
        deflection_violation**2
    )

    return total_fitness


# 5. Initialize particles
particles = []

for i in range(num_particles):

    position = [
        random.uniform(b_min, b_max),
        random.uniform(h_min, h_max)
    ]

    velocity = [
        random.uniform(-0.05, 0.05),
        random.uniform(-0.1, 0.1)
    ]

    particles.append({
        "position": position,
        "velocity": velocity,
        "pbest": position.copy(),
        "pbest_fitness": fitness(position)
    })


# 6. Initialize global best
gbest_particle = min(
    particles,
    key=lambda p: p["pbest_fitness"]
)

gbest = gbest_particle["pbest"].copy()
gbest_fitness = gbest_particle["pbest_fitness"]


# 7. PSO main loop
for iteration in range(max_iterations):

    for particle in particles:

        position = particle["position"]
        velocity = particle["velocity"]

        # Update velocity
        for d in range(2):

            r1 = random.random()
            r2 = random.random()

            velocity[d] = (
                w * velocity[d]
                + c1 * r1 * (
                    particle["pbest"][d] - position[d]
                )
                + c2 * r2 * (
                    gbest[d] - position[d]
                )
            )

        # Update position
        position[0] += velocity[0]
        position[1] += velocity[1]

        # Apply boundary limits
        position[0] = max(
            b_min, min(b_max, position[0])
        )

        position[1] = max(
            h_min, min(h_max, position[1])
        )

        # Calculate new fitness
        current_fitness = fitness(position)

        # Update personal best
        if current_fitness < particle["pbest_fitness"]:

            particle["pbest"] = position.copy()
            particle["pbest_fitness"] = current_fitness

        # Update global best
        if current_fitness < gbest_fitness:

            gbest = position.copy()
            gbest_fitness = current_fitness

    # Display progress
    if (iteration + 1) % 20 == 0:
        print(
            "Iteration:", iteration + 1,
            "Best Fitness:", round(gbest_fitness, 4)
        )


# 8. Display final optimized results
best_b, best_h = gbest

stress, deflection = calculate_constraints(
    best_b, best_h
)

mass = rho * L * best_b * best_h
weight = mass * g

print("\n===================================")
print(" GERBER BEAM OPTIMIZATION USING PSO")
print("===================================")

print("Optimal Beam Width:", round(best_b, 4), "m")
print("Optimal Beam Height:", round(best_h, 4), "m")

print("Minimum Beam Mass:", round(mass, 2), "kg")
print("Minimum Beam Weight:", round(weight, 2), "N")

print("\nStructural Results:")

print(
    "Bending Stress:",
    round(stress / 1e6, 2), "MPa"
)

print(
    "Allowable Stress:",
    allowable_stress / 1e6, "MPa"
)

print(
    "Maximum Deflection:",
    round(deflection * 1000, 4), "mm"
)

print(
    "Allowable Deflection:",
    round(allowable_deflection * 1000, 4), "mm"
)

if (stress <= allowable_stress and
    deflection <= allowable_deflection):

    print("\nResult: OPTIMIZATION SUCCESSFUL")
    print("All structural constraints are satisfied.")

else:

    print("\nResult: CONSTRAINTS NOT SATISFIED")
    print("Try increasing population or penalty.")
