
import random

# ==========================================
# TRAVELLING SALESMAN PROBLEM USING ACO
# ==========================================

random.seed(42)

# 1. Distance matrix
distance = [
    [0, 10, 15, 20, 25],
    [10, 0, 35, 25, 17],
    [15, 35, 0, 30, 20],
    [20, 25, 30, 0, 18],
    [25, 17, 20, 18, 0]
]

# 2. ACO parameters
num_cities = len(distance)
num_ants = 20
iterations = 100

alpha = 1.0       # Pheromone importance
beta = 2.0        # Distance importance
rho = 0.5         # Evaporation rate
Q = 100           # Pheromone deposit constant

# 3. Initialize pheromone matrix
pheromone = [
    [1.0 for j in range(num_cities)]
    for i in range(num_cities)
]


# 4. Calculate route distance
def calculate_distance(route):

    total = 0

    for i in range(len(route)):

        city1 = route[i]
        city2 = route[(i + 1) % len(route)]

        total += distance[city1][city2]

    return total


# 5. Select next city using probability
def select_next_city(current_city, unvisited):

    probabilities = []

    for city in unvisited:

        pheromone_value = pheromone[current_city][city]

        visibility = 1 / distance[current_city][city]

        probability = (
            (pheromone_value ** alpha) *
            (visibility ** beta)
        )

        probabilities.append(probability)

    total = sum(probabilities)

    probabilities = [
        p / total for p in probabilities
    ]

    return random.choices(
        unvisited,
        weights=probabilities,
        k=1
    )[0]


# 6. Construct ant route
def construct_route():

    start_city = random.randint(0, num_cities - 1)

    route = [start_city]

    unvisited = list(range(num_cities))
    unvisited.remove(start_city)

    while unvisited:

        current_city = route[-1]

        next_city = select_next_city(
            current_city,
            unvisited
        )

        route.append(next_city)
        unvisited.remove(next_city)

    return route


# 7. Update pheromones
def update_pheromones(all_routes):

    global pheromone

    # Evaporation
    for i in range(num_cities):

        for j in range(num_cities):

            pheromone[i][j] *= (1 - rho)

    # Pheromone deposit
    for route, route_distance in all_routes:

        deposit = Q / route_distance

        for i in range(num_cities):

            city1 = route[i]
            city2 = route[(i + 1) % num_cities]

            pheromone[city1][city2] += deposit
            pheromone[city2][city1] += deposit


# 8. Main ACO algorithm
best_route = None
best_distance = float('inf')

for iteration in range(iterations):

    all_routes = []

    # Each ant constructs a route
    for ant in range(num_ants):

        route = construct_route()

        route_distance = calculate_distance(route)

        all_routes.append((route, route_distance))

        # Update global best route
        if route_distance < best_distance:

            best_distance = route_distance
            best_route = route.copy()

    # Update pheromone levels
    update_pheromones(all_routes)

    # Display progress
    if (iteration + 1) % 10 == 0:

        print(
            "Iteration:", iteration + 1,
            "Best Distance:", best_distance
        )


# 9. Display final result
print("\n====================================")
print(" TSP USING ANT COLONY OPTIMIZATION")
print("====================================")

route = best_route + [best_route[0]]

print(
    "Best Route:",
    " -> ".join(str(city + 1) for city in route)
)

print("Minimum Distance:", best_distance)

print("\nOptimization Completed Successfully!")
