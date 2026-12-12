
import random

# Calculate total distance of a route
def calculate_distance(route, distance_matrix):
    total = 0
    n = len(route)

    for i in range(n):
        city1 = route[i]
        city2 = route[(i + 1) % n]
        total += distance_matrix[city1][city2]

    return total


# Generate initial population
def create_population(num_cities, population_size):
    population = []

    for _ in range(population_size):
        route = list(range(num_cities))
        random.shuffle(route)
        population.append(route)

    return population


# Fitness calculation
def calculate_fitness(route, distance_matrix):
    distance = calculate_distance(route, distance_matrix)
    return 1 / distance if distance > 0 else float('inf')


# Roulette-wheel selection
def selection(population, distance_matrix):
    fitness_values = [
        calculate_fitness(route, distance_matrix)
        for route in population
    ]

    return random.choices(
        population,
        weights=fitness_values,
        k=1
    )[0]


# Ordered crossover (OX)
def crossover(parent1, parent2):
    size = len(parent1)

    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size

    child[start:end + 1] = parent1[start:end + 1]

    remaining = [
        city for city in parent2
        if city not in child
    ]

    j = 0
    for i in range(size):
        if child[i] is None:
            child[i] = remaining[j]
            j += 1

    return child


# Swap mutation
def mutation(route):
    route = route.copy()

    i, j = random.sample(range(len(route)), 2)

    route[i], route[j] = route[j], route[i]

    return route


# Genetic Algorithm
def genetic_algorithm(
    distance_matrix,
    population_size=50,
    generations=200,
    crossover_rate=0.8,
    mutation_rate=0.1
):

    num_cities = len(distance_matrix)

    population = create_population(
        num_cities,
        population_size
    )

    best_route = None
    best_distance = float('inf')

    for generation in range(generations):

        # Sort population by distance
        population.sort(
            key=lambda route:
            calculate_distance(route, distance_matrix)
        )

        # Update best solution
        current_distance = calculate_distance(
            population[0], distance_matrix
        )

        if current_distance < best_distance:
            best_distance = current_distance
            best_route = population[0].copy()

        # Elitism: preserve best individual
        new_population = [best_route.copy()]

        while len(new_population) < population_size:

            parent1 = selection(
                population, distance_matrix
            )

            parent2 = selection(
                population, distance_matrix
            )

            # Crossover
            if random.random() < crossover_rate:
                child = crossover(parent1, parent2)
            else:
                child = parent1.copy()

            # Mutation
            if random.random() < mutation_rate:
                child = mutation(child)

            new_population.append(child)

        population = new_population

    return best_route, best_distance


# Main program
if __name__ == "__main__":

    random.seed(42)

    # Distance matrix
    distance_matrix = [
        [0, 10, 15, 20, 25],
        [10, 0, 35, 25, 17],
        [15, 35, 0, 30, 20],
        [20, 25, 30, 0, 18],
        [25, 17, 20, 18, 0]
    ]

    population_size = 50
    generations = 200
    crossover_rate = 0.8
    mutation_rate = 0.1

    best_route, best_distance = genetic_algorithm(
        distance_matrix,
        population_size,
        generations,
        crossover_rate,
        mutation_rate
    )

    print("\n----- TSP USING GENETIC ALGORITHM -----")

    print("Best Route:")

    route = best_route + [best_route[0]]

    print(" -> ".join(
        f"City {city + 1}" for city in route
    ))

    print("\nMinimum Distance:", best_distance)
