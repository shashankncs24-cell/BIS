
import numpy as np
import random
import operator

# ==========================================
# TRAFFIC DATA PREDICTION USING GEP
# ==========================================

random.seed(42)
np.random.seed(42)

# 1. Generate traffic dataset
vehicle_count = np.random.randint(5, 100, 50)
average_speed = np.random.randint(10, 80, 50)
occupancy = np.random.uniform(5, 95, 50)

# Road length in kilometers
road_length = 1.0

# Actual traffic density
actual_density = vehicle_count / road_length

# Input data
X = np.column_stack((
    vehicle_count,
    average_speed,
    occupancy
))

# 2. Define GEP functions
functions = [
    '+', '-', '*', '/'
]

terminals = ['x0', 'x1', 'x2']

# Chromosome length
CHROMOSOME_LENGTH = 7

# Population parameters
POPULATION_SIZE = 30
GENERATIONS = 50


# 3. Generate random chromosome
def create_chromosome():

    chromosome = []

    for i in range(CHROMOSOME_LENGTH):

        if random.random() < 0.5:
            chromosome.append(random.choice(terminals))
        else:
            chromosome.append(random.choice(functions))

    # Ensure root is an operator
    chromosome[0] = random.choice(functions)

    return chromosome


# 4. Evaluate chromosome as expression tree
def evaluate(chromosome, inputs):

    index = [0]

    def parse():

        if index[0] >= len(chromosome):
            return np.zeros(len(inputs))

        gene = chromosome[index[0]]
        index[0] += 1

        if gene in terminals:

            terminal_index = int(gene[1])
            return inputs[:, terminal_index]

        left = parse()
        right = parse()

        if gene == '+':
            return left + right

        elif gene == '-':
            return left - right

        elif gene == '*':
            return left * right

        elif gene == '/':
            return np.divide(
                left,
                right,
                out=np.zeros_like(left, dtype=float),
                where=np.abs(right) > 1e-6
            )

    return parse()


# 5. Fitness function
def fitness(chromosome):

    predicted = evaluate(chromosome, X)

    predicted = np.nan_to_num(
        predicted,
        nan=0,
        posinf=1e6,
        neginf=-1e6
    )

    error = np.mean(
        (actual_density - predicted) ** 2
    )

    return error


# 6. Selection
def selection(population):

    selected = random.sample(
        population,
        min(3, len(population))
    )

    return min(selected, key=fitness).copy()


# 7. Mutation
def mutation(chromosome):

    chromosome = chromosome.copy()

    position = random.randint(
        0, CHROMOSOME_LENGTH - 1
    )

    if position == 0:
        chromosome[position] = random.choice(functions)

    elif random.random() < 0.5:
        chromosome[position] = random.choice(functions)

    else:
        chromosome[position] = random.choice(terminals)

    return chromosome


# 8. Crossover
def crossover(parent1, parent2):

    point = random.randint(
        1, CHROMOSOME_LENGTH - 1
    )

    child = (
        parent1[:point] +
        parent2[point:]
    )

    return child


# 9. Initialize population
population = [
    create_chromosome()
    for _ in range(POPULATION_SIZE)
]

best_chromosome = None
best_error = float('inf')


# 10. GEP main loop
for generation in range(GENERATIONS):

    # Evaluate population
    population.sort(key=fitness)

    # Update best chromosome
    if fitness(population[0]) < best_error:

        best_error = fitness(population[0])
        best_chromosome = population[0].copy()

    # Elitism
    new_population = [best_chromosome.copy()]

    while len(new_population) < POPULATION_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        # Crossover
        child = crossover(parent1, parent2)

        # Mutation
        if random.random() < 0.2:
            child = mutation(child)

        new_population.append(child)

    population = new_population

    if (generation + 1) % 10 == 0:

        print(
            "Generation:", generation + 1,
            "Best MSE:", round(best_error, 4)
        )


# 11. Convert chromosome to readable expression
def chromosome_to_expression(chromosome):

    index = [0]

    def parse():

        if index[0] >= len(chromosome):
            return "0"

        gene = chromosome[index[0]]
        index[0] += 1

        if gene in terminals:
            return gene

        left = parse()
        right = parse()

        return f"({left} {gene} {right})"

    return parse()


# 12. Predict traffic density
predicted_density = evaluate(best_chromosome, X)

print("\n====================================")
print(" TRAFFIC DATA COLLECTION USING GEP")
print("====================================")

print(
    "Best Expression:",
    chromosome_to_expression(best_chromosome)
)

print("Best MSE:", round(best_error, 4))

print("\nTraffic Predictions:")

for i in range(10):

    prediction = max(0, predicted_density[i])

    if prediction < 20:
        traffic = "LOW"

    elif prediction <= 40:
        traffic = "MEDIUM"

    else:
        traffic = "HIGH"

    print(
        "Vehicles:", vehicle_count[i],
        "Speed:", average_speed[i],
        "Occupancy:", round(occupancy[i], 2),
        "Actual Density:", round(actual_density[i], 2),
        "Predicted Density:", round(prediction, 2),
        "Traffic:", traffic
    )

print("\nOptimization Completed Successfully!")
