
import numpy as np
import time
import os

# =====================================
# GAME DEVELOPMENT USING
# PARALLEL CELLULAR ALGORITHM
# =====================================

# Grid dimensions
ROWS = 20
COLS = 40

# Initialize random grid
grid = np.random.choice(
    [0, 1],
    size=(ROWS, COLS),
    p=[0.7, 0.3]
)


# Function to count live neighbors
def count_neighbors(grid):

    neighbors = np.zeros_like(grid)

    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:

            if i == 0 and j == 0:
                continue

            neighbors += np.roll(
                np.roll(grid, i, axis=0),
                j, axis=1
            )

    return neighbors


# Parallel cellular update
def update_grid(grid):

    neighbors = count_neighbors(grid)

    # Apply Game of Life rules
    new_grid = np.where(
        (neighbors == 3) |
        ((grid == 1) & (neighbors == 2)),
        1,
        0
    )

    return new_grid


# Display grid
def display_grid(grid, generation):

    os.system('cls' if os.name == 'nt' else 'clear')

    print("===================================")
    print(" GAME OF LIFE - CELLULAR ALGORITHM")
    print("===================================")

    print("Generation:", generation)
    print()

    for row in grid:

        for cell in row:

            if cell == 1:
                print("■", end=" ")
            else:
                print(".", end=" ")

        print()

    print("\n■ = Alive   . = Dead")


# Main program
generation = 0

try:

    while True:

        display_grid(grid, generation)

        # Update all cells simultaneously
        grid = update_grid(grid)

        generation += 1

        time.sleep(0.5)

except KeyboardInterrupt:

    print("\nGame stopped by user.")

