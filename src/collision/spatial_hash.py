class SpatialHash:
    """
    Spatial hash for efficient collision detection and proximity queries
    Divides the world space into a grid of cells and assigns objects to cells
    """
    def __init__(self, cell_size=10.0):
        """
        Initialize the spatial hash
        
        Args:
            cell_size: Size of each grid cell (meters)
        """
        self.cell_size = cell_size
        self.grid = {}  # Maps cell coordinates to list of objects
        self.object_cells = {}  # Maps object IDs to cells they occupy
        
    def clear(self):
        """Clear all objects from the spatial hash"""
        self.grid.clear()
        self.object_cells.clear()
        
    def _get_cell_coords(self, position):
        """Convert world position to cell coordinates"""
        x, y = position
        cell_x = int(x / self.cell_size)
        cell_y = int(y / self.cell_size)
        return (cell_x, cell_y)
    
    def _get_cells_for_radius(self, position, radius):
        """Get all cells that an object with given position and radius might touch"""
        x, y = position
        
        # Calculate the range of cells the object might occupy
        min_cell_x = int((x - radius) / self.cell_size)
        max_cell_x = int((x + radius) / self.cell_size)
        min_cell_y = int((y - radius) / self.cell_size)
        max_cell_y = int((y + radius) / self.cell_size)
        
        # Return all cells in that range
        cells = []
        for cell_x in range(min_cell_x, max_cell_x + 1):
            for cell_y in range(min_cell_y, max_cell_y + 1):
                cells.append((cell_x, cell_y))
                
        return cells
    
    def insert_object(self, obj_id, position, radius=0.0):
        """
        Insert an object into the spatial hash
        
        Args:
            obj_id: Unique identifier for the object
            position: (x, y) position of the object
            radius: Radius of the object (for objects that span multiple cells)
        """
        # Remove object from its current cells (if any)
        self.remove_object(obj_id)
        
        # Get all cells the object occupies
        cells = self._get_cells_for_radius(position, radius)
        
        # Add object to each cell
        for cell in cells:
            if cell not in self.grid:
                self.grid[cell] = []
            self.grid[cell].append(obj_id)
        
        # Record which cells the object occupies
        self.object_cells[obj_id] = cells
    
    def remove_object(self, obj_id):
        """Remove an object from the spatial hash"""
        if obj_id in self.object_cells:
            # Remove from all cells it occupies
            for cell in self.object_cells[obj_id]:
                if cell in self.grid and obj_id in self.grid[cell]:
                    self.grid[cell].remove(obj_id)
                    
                    # Clean up empty cells
                    if not self.grid[cell]:
                        del self.grid[cell]
            
            # Remove record of cells
            del self.object_cells[obj_id]
    
    def update_object(self, obj_id, new_position, radius=0.0):
        """Update an object's position in the spatial hash"""
        self.insert_object(obj_id, new_position, radius)
    
    def get_nearby_objects(self, position, radius=10.0):
        """
        Find all objects within a radius of the given position
        
        Args:
            position: (x, y) center position
            radius: Search radius
            
        Returns:
            Set of object IDs within the radius
        """
        # Get all cells that might contain objects within the radius
        cells = self._get_cells_for_radius(position, radius)
        
        # Collect all objects in those cells
        nearby_objects = set()
        for cell in cells:
            if cell in self.grid:
                nearby_objects.update(self.grid[cell])
        
        return nearby_objects
    
    def query_nearby(self, obj_id, extra_radius=0.0):
        """
        Find all objects near the specified object
        
        Args:
            obj_id: ID of the object to find neighbors for
            extra_radius: Additional search radius beyond the object's cells
            
        Returns:
            Set of nearby object IDs (excluding the query object itself)
        """
        if obj_id not in self.object_cells:
            return set()
            
        # Get all cells the object occupies
        base_cells = self.object_cells[obj_id]
        
        # If extra radius is specified, get additional cells
        if extra_radius > 0:
            # We need a position for the object, use the center of its cells
            # This is an approximation, but works for this purpose
            cell_x_sum = sum(cell[0] for cell in base_cells)
            cell_y_sum = sum(cell[1] for cell in base_cells)
            avg_cell_x = cell_x_sum / len(base_cells)
            avg_cell_y = cell_y_sum / len(base_cells)
            
            # Convert back to world coordinates
            approx_pos = (avg_cell_x * self.cell_size, avg_cell_y * self.cell_size)
            
            # Get cells within the extra radius
            cells = self._get_cells_for_radius(approx_pos, extra_radius)
        else:
            cells = base_cells
        
        # Collect all objects in those cells
        nearby_objects = set()
        for cell in cells:
            if cell in self.grid:
                nearby_objects.update(self.grid[cell])
        
        # Remove the query object itself
        if obj_id in nearby_objects:
            nearby_objects.remove(obj_id)
        
        return nearby_objects
    
    def check_collision(self, obj_id, other_obj_ids=None):
        """
        Check if an object collides with any other objects
        
        Args:
            obj_id: ID of the object to check
            other_obj_ids: Optional set of object IDs to check against
                           If None, checks against all objects
                           
        Returns:
            Set of object IDs that collide with the given object
        """
        if obj_id not in self.object_cells:
            return set()
            
        # Get all cells the object occupies
        cells = self.object_cells[obj_id]
        
        # Collect all objects in those cells
        colliding_objects = set()
        for cell in cells:
            if cell in self.grid:
                for other_id in self.grid[cell]:
                    # Skip self
                    if other_id == obj_id:
                        continue
                        
                    # Skip if not in the specified set (if provided)
                    if other_obj_ids is not None and other_id not in other_obj_ids:
                        continue
                        
                    colliding_objects.add(other_id)
        
        return colliding_objects