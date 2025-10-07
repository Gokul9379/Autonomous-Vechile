#!/usr/bin/env python
# Hybrid A* pathfinding algorithm

import numpy as np
import heapq
import math
from collections import defaultdict

class HybridAStar:
    """
    Hybrid A* pathfinding algorithm for autonomous vehicles
    Combines discrete grid search with continuous vehicle motion constraints
    """
    def __init__(self, grid_resolution=1.0, steering_angles=None, step_size=3.0, vehicle_length=5.0):
        self.grid_resolution = grid_resolution
        self.steering_angles = steering_angles or np.linspace(-0.6, 0.6, 5)  # Radians
        self.step_size = step_size  # Distance to travel in each step
        self.vehicle_length = vehicle_length  # Length of the vehicle
        self.obstacle_map = None
        self.width = 0
        self.height = 0
        
    def set_obstacle_map(self, obstacle_map, width, height):
        """Set the obstacle map for pathfinding"""
        self.obstacle_map = obstacle_map
        self.width = width
        self.height = height
        
    def find_path(self, start, goal):
        """
        Find a path from start to goal using Hybrid A*
        
        Args:
            start: (x, y, theta) - Starting position and orientation
            goal: (x, y, theta) - Goal position and orientation
            
        Returns:
            List of (x, y, theta) waypoints or None if no path found
        """
        if not self.obstacle_map:
            print("Warning: No obstacle map set, assuming free space")
            self.obstacle_map = np.zeros((100, 100), dtype=bool)
            self.width = 100
            self.height = 100
            
        # Initialize data structures
        open_set = []  # Priority queue
        closed_set = {}  # Dictionary to store visited nodes
        came_from = {}  # Dictionary to store parent nodes
        g_score = defaultdict(lambda: float('inf'))  # Cost from start
        f_score = defaultdict(lambda: float('inf'))  # Estimated total cost
        
        # Discretize start and goal for the grid
        start_node = self._discretize(start)
        goal_node = self._discretize(goal)
        
        # Initialize start node
        g_score[start_node] = 0
        f_score[start_node] = self._heuristic(start, goal)
        heapq.heappush(open_set, (f_score[start_node], start_node))
        came_from[start_node] = None
        
        # Main search loop
        while open_set:
            # Get node with lowest f_score
            _, current = heapq.heappop(open_set)
            
            # Check if we've reached the goal
            if self._is_goal(current, goal_node):
                return self._reconstruct_path(came_from, current)
            
            # Mark as visited
            closed_set[current] = True
            
            # Generate neighbors
            for neighbor, cost in self._get_neighbors(current):
                # Skip if already visited
                if neighbor in closed_set:
                    continue
                
                # Calculate tentative g_score
                tentative_g = g_score[current] + cost
                
                # Skip if this path is worse
                if tentative_g >= g_score[neighbor]:
                    continue
                
                # This path is better, record it
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + self._heuristic(self._continuous_state(neighbor), goal)
                
                # Add to open set if not already there
                if not any(neighbor == node for _, node in open_set):
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        # No path found
        print("No path found from", start, "to", goal)
        return None
    
    def _discretize(self, state):
        """Convert continuous state to discrete grid cell"""
        x, y, theta = state
        grid_x = int(x / self.grid_resolution)
        grid_y = int(y / self.grid_resolution)
        grid_theta = int(theta / (math.pi/4)) % 8  # Discretize heading to 8 directions
        return (grid_x, grid_y, grid_theta)
    
    def _continuous_state(self, node):
        """Convert discrete node back to continuous state"""
        grid_x, grid_y, grid_theta = node
        x = (grid_x + 0.5) * self.grid_resolution
        y = (grid_y + 0.5) * self.grid_resolution
        theta = grid_theta * (math.pi/4)
        return (x, y, theta)
    
    def _heuristic(self, state, goal):
        """Estimate cost from state to goal"""
        # Euclidean distance plus heading difference
        x1, y1, theta1 = state
        x2, y2, theta2 = goal
        
        # Distance component
        distance = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        
        # Heading difference component (normalized to [0, pi])
        heading_diff = abs((theta2 - theta1 + math.pi) % (2 * math.pi) - math.pi)
        
        return distance + self.vehicle_length * heading_diff
    
    def _is_goal(self, node, goal_node):
        """Check if node is close enough to goal"""
        grid_x1, grid_y1, grid_theta1 = node
        grid_x2, grid_y2, grid_theta2 = goal_node
        
        # Check position
        if abs(grid_x1 - grid_x2) > 1 or abs(grid_y1 - grid_y2) > 1:
            return False
            
        # Check heading (allow some tolerance)
        theta_diff = abs((grid_theta1 - grid_theta2) % 8)
        return theta_diff <= 1 or theta_diff >= 7
    
    def _get_neighbors(self, node):
        """Generate neighboring nodes based on vehicle motion model"""
        grid_x, grid_y, grid_theta = node
        x, y, theta = self._continuous_state(node)
        
        neighbors = []
        
        # Try different steering angles
        for steering in self.steering_angles:
            # Calculate new position and heading
            new_theta = (theta + steering) % (2 * math.pi)
            
            # Simple bicycle model
            if abs(steering) < 0.001:  # Straight motion
                new_x = x + self.step_size * math.cos(theta)
                new_y = y + self.step_size * math.sin(theta)
            else:
                # Turning radius
                radius = self.vehicle_length / math.tan(abs(steering))
                # Center of turning circle
                cx = x - math.sin(theta) * radius * (1 if steering > 0 else -1)
                cy = y + math.cos(theta) * radius * (1 if steering > 0 else -1)
                # Angle traveled along arc
                beta = self.step_size / radius
                # New position
                new_x = cx + math.sin(theta + beta) * radius * (1 if steering > 0 else -1)
                new_y = cy - math.cos(theta + beta) * radius * (1 if steering > 0 else -1)
                # New heading
                new_theta = (theta + beta * (1 if steering > 0 else -1)) % (2 * math.pi)
            
            # Convert back to grid coordinates
            new_node = self._discretize((new_x, new_y, new_theta))
            
            # Check if valid
            if self._is_valid(new_node):
                # Cost is distance plus steering penalty
                cost = self.step_size + 0.1 * abs(steering)
                neighbors.append((new_node, cost))
        
        return neighbors
    
    def _is_valid(self, node):
        """Check if node is valid (within bounds and not in obstacle)"""
        grid_x, grid_y, _ = node
        
        # Check bounds
        if grid_x < 0 or grid_x >= self.width or grid_y < 0 or grid_y >= self.height:
            return False
            
        # Check obstacles
        if self.obstacle_map is not None and self.obstacle_map[grid_y, grid_x]:
            return False
            
        return True
    
    def _reconstruct_path(self, came_from, current):
        """Reconstruct path from start to goal"""
        path = []
        while current:
            path.append(self._continuous_state(current))
            current = came_from[current]
        return list(reversed(path))
    
    def smooth_path(self, path, smoothing_factor=0.5):
        """Apply path smoothing to reduce jerky movements"""
        if not path or len(path) <= 2:
            return path
            
        smoothed = path.copy()
        change = True
        
        while change:
            change = False
            for i in range(1, len(smoothed) - 1):
                old_point = smoothed[i]
                
                # Calculate smoothed point
                new_x = smoothed[i][0] + smoothing_factor * (
                    smoothed[i-1][0] + smoothed[i+1][0] - 2 * smoothed[i][0]
                )
                new_y = smoothed[i][1] + smoothing_factor * (
                    smoothed[i-1][1] + smoothed[i+1][1] - 2 * smoothed[i][1]
                )
                
                # Interpolate heading
                new_theta = smoothed[i][2]
                if i > 0 and i < len(smoothed) - 1:
                    # Calculate heading based on direction to next point
                    dx = smoothed[i+1][0] - new_x
                    dy = smoothed[i+1][1] - new_y
                    new_theta = math.atan2(dy, dx)
                
                new_point = (new_x, new_y, new_theta)
                
                # Check if point is valid
                if self._is_valid(self._discretize(new_point)):
                    smoothed[i] = new_point
                    if abs(new_x - old_point[0]) > 0.01 or abs(new_y - old_point[1]) > 0.01:
                        change = True
        
        return smoothed