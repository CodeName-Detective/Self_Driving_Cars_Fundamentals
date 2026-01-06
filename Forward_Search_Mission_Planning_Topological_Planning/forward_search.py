import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from collections import deque
import yaml

def get_neighbours(coords: tuple, bounds: tuple, map: np.array, node_map_coordinate_to_id) -> list:
    
    """
    The 8 neighbours of node i,j are as follows:
    Appropriately check if each of the neighbour coordinates are within bounds
    and if they are then look up the associated id in the node_dict and create a tuple
    as (id, cost) and append to the list. Cost for diagonal nodes is sqrt(2) and for 
    horizontal/vertical nodes is 1

    i-1,j-1|i-1,j|i-1,j+1
    i,j-1  | i,j |i,j+1
    i+1,j-1|i+1,j|i+1,j+1    
    """
    row_idx, col_idx = coords
    max_row, max_col = bounds
    directions = [(-1, 0), ( 0, -1),( 0, 1),( 1, 0), (-1, -1), (-1, 1),( 1, -1), ( 1, 1)]
    neighbors = []
    for del_row, del_col in directions:
        if del_row != 0 and del_col != 0:
            cost = 1.414
        else:
            cost = 1
        
        new_row = row_idx+del_row
        new_col = col_idx+del_col
        
        if 0 <= new_row < max_row and 0 <= new_col < max_col and map[new_row][new_col] == 0:
            neighbors.append([node_map_coordinate_to_id[(new_row, new_col)], cost])

    return neighbors

def bfs_forward_search(graph, start, goal, node_dict_id_to_coordinates):
    queue = deque()
    queue.append((start, [node_dict_id_to_coordinates[start]], 0))
    visited = set()

    while queue:
        current, path, cost = queue.popleft()

        if current == goal:
            return path, cost, True

        if current in visited:
            continue

        visited.add(current)

        for neighbour in graph[current][-1]:
            node, curr_cost = neighbour[0], neighbour[-1]
            if node not in visited:
                new_path = path + [node_dict_id_to_coordinates[node]]
                new_cost = cost + curr_cost
                queue.append((node, new_path, new_cost))

    return [], 0, False

def dfs_forward_search(graph, start, goal, node_dict_id_to_coordinates):
    stack = deque()
    stack.append((start, [node_dict_id_to_coordinates[start]], 0))
    visited = set()

    while stack:
        current, path, cost = stack.pop()

        if current == goal:
            return path, cost, True

        if current in visited:
            continue

        visited.add(current)

        for neighbour in graph[current][-1]:
            node, curr_cost = neighbour[0], neighbour[-1]
            if node not in visited:
                new_path = path + [node_dict_id_to_coordinates[node]]
                new_cost = cost + curr_cost
                stack.append((node, new_path, new_cost))

    return [], 0, False



if __name__ == "__main__":
    
    map = np.load(f"grid.npy")

    map_dims = map.shape
    print(map)
    print(f"map dimensions: {map.shape}")

    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    method = params["method"]
    start = params["start"]
    goal = params["goal"]

    print(f"method:{method}")
    print(f"start:{start}")
    print(f"goal:{goal}")
    
    node_dict_id_to_coordinates = {}
    node_dict_coordinates_to_id = {}
    """
    Step 1: Creating a node look up table by id
        Create dict that assigns to each coordinate pair an unique id only if that coordinate pair is not an obstacle.
        You can check that by querying the map for the value at those coordinates
        The structure of your dict should be 
        {(i,j):n, (k,l):n,....} where i,j,k,l are the coordinates and n is any integer
    """
    n_rows, n_cols = map.shape
    G = {}
    counter = 0
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            if map[row_idx][col_idx] == 0:
                node_dict_id_to_coordinates[counter] = (row_idx, col_idx)
                node_dict_coordinates_to_id[(row_idx, col_idx)] = counter
                counter += 1
    """
    Step 2: Create a Graph as an adjacency list (the actual data structure is a python dict (not a list))
        2.1 Iterate through the node dict
        2.2 For each node in the node dict get its neighbours as python list
        3.3 Add this node to your graph where the key is its id and the value is list with the following structure
            [parent, cost, visited, neighbour_list]. Initialize parent to None, cost to np.inf and visted to false
            example: 
            +---+---+
            | 0 | 1 |
            +---+---+
            | 2 | 3 |
            +---+---+
            G[0] = [None, np.inf, False, [(1, 1),(2, 1),(3, 1.414)]]
        3.4 Save your graph G as graph.yaml
    """
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            if map[row_idx][col_idx] == 0:
                neighbours = get_neighbours((row_idx, col_idx), map.shape, map, node_dict_coordinates_to_id)
                G[node_dict_coordinates_to_id[(row_idx, col_idx)]]  = [None, np.inf, False, neighbours]
    with open('graph.yaml', 'w') as file:
        yaml.dump(G, file, sort_keys=False)
    
    final_path = []
    """
    Step 3: Implement the forward search
        3.1 Implement the general forward search algorithm.
        3.2 Load the graph.yaml file
        3.3 Use the python deque (imported for you) as the priority queue. 
            Depending on the method specifed in the yaml file (bfs/dfs) appropriately select how to 
            pop from the queue
        3.4 If a path is found add it to the final_path list and print the final path (in the correct order)

        Note: The start and goal are specified as coordinates but your Graphs has ids.
              So, make sure that you convert those to ids before implementing your algorithms
    """
    with open('graph.yaml', 'r') as file:
        graph = yaml.unsafe_load(file)

    if method == 'bfs':
        final_path, cost, reached = bfs_forward_search(graph, node_dict_coordinates_to_id[tuple(start)], node_dict_coordinates_to_id[tuple(goal)], node_dict_id_to_coordinates)
    elif method == 'dfs':
        final_path, cost, reached = dfs_forward_search(graph, node_dict_coordinates_to_id[tuple(start)], node_dict_coordinates_to_id[tuple(goal)], node_dict_id_to_coordinates)
    
    print(final_path)