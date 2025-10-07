import time
import math
from enum import Enum, auto

class VehicleState(Enum):
    """Enum for vehicle states to ensure type safety"""
    CRUISING = auto()
    STOPPING = auto()
    OVERTAKING = auto()
    TURNING = auto()
    EMERGENCY = auto()
    LANE_CHANGING = auto()
    YIELDING = auto()
    PARKING = auto()
    MERGING = auto()

class StateMachine:
    """
    Advanced state machine for autonomous vehicle behavior modeling
    Implements a finite state machine with transitions based on sensor data
    """
    def __init__(self, initial_state="CRUISING"):
        # Convert string to enum if needed
        if isinstance(initial_state, str):
            self.current_state = getattr(VehicleState, initial_state)
        else:
            self.current_state = initial_state
            
        # State transition history for behavior analysis
        self.state_history = [(time.time(), self.current_state)]
        
        # State-specific parameters
        self.state_params = {
            VehicleState.CRUISING: {
                "target_speed_factor": 1.0,  # Percentage of speed limit
                "lane_position": 0.5,  # Center of lane
                "following_distance": 20.0,  # Meters
            },
            VehicleState.STOPPING: {
                "deceleration_rate": 3.0,  # m/s²
                "min_stop_distance": 2.0,  # Meters
            },
            VehicleState.OVERTAKING: {
                "min_speed_difference": 0.2,  # 20% speed difference to initiate overtaking
                "safe_distance_front": 15.0,  # Meters
                "safe_distance_rear": 10.0,  # Meters
                "lane_change_duration": 3.0,  # Seconds
            },
            VehicleState.TURNING: {
                "max_turning_speed": 0.7,  # Percentage of speed limit
                "turn_signal_distance": 50.0,  # Meters before turn
            },
            VehicleState.EMERGENCY: {
                "max_deceleration": 6.0,  # m/s²
                "hazard_lights": True,
            },
            VehicleState.LANE_CHANGING: {
                "lane_change_duration": 3.0,  # Seconds
                "min_gap_size": 20.0,  # Meters
            },
            VehicleState.YIELDING: {
                "yield_deceleration": 2.0,  # m/s²
                "yield_distance": 30.0,  # Meters
            },
            VehicleState.MERGING: {
                "merge_acceleration": 1.5,  # m/s²
                "merge_gap_time": 2.0,  # Seconds
            },
        }
        
        # State transition timers and flags
        self.state_start_time = time.time()
        self.state_data = {}  # Additional data for current state
        
    def get_current_state(self):
        """Get the current state as a string"""
        return self.current_state.name
        
    def get_state_duration(self):
        """Get the duration of the current state in seconds"""
        return time.time() - self.state_start_time
        
    def _transition_to(self, new_state):
        """Handle state transition with logging and timing"""
        if self.current_state != new_state:
            # Record state transition
            now = time.time()
            duration = now - self.state_start_time
            print(f"State transition: {self.current_state.name} -> {new_state.name} (after {duration:.2f}s)")
            
            # Update state
            self.current_state = new_state
            self.state_start_time = now
            self.state_history.append((now, new_state))
            self.state_data = {}  # Reset state data
            
            # Limit history size
            if len(self.state_history) > 100:
                self.state_history = self.state_history[-100:]
                
        return self.current_state
        
    def update(self, sensor_data):
        """
        Update state based on sensor data
        Returns the new state and action parameters
        """
        # Get current parameters for decision making
        params = self.state_params.get(self.current_state, {})
        
        # Emergency situations always take highest priority
        if self._check_emergency(sensor_data):
            return self._transition_to(VehicleState.EMERGENCY)
            
        # State-specific handling
        if self.current_state == VehicleState.EMERGENCY:
            # Stay in emergency state for at least 2 seconds
            if self.get_state_duration() < 2.0:
                return self.current_state
            # Then check if emergency is resolved
            if not self._check_emergency(sensor_data, reduced_threshold=True):
                return self._transition_to(VehicleState.STOPPING)
                
        elif self.current_state == VehicleState.OVERTAKING:
            # Check if overtaking is complete
            if self.state_data.get("overtaking_vehicle") and not self._is_vehicle_ahead(
                sensor_data, self.state_data["overtaking_vehicle"], 10.0):
                return self._transition_to(VehicleState.LANE_CHANGING)
                
        elif self.current_state == VehicleState.LANE_CHANGING:
            # Check if lane change is complete (based on time or position)
            if self.get_state_duration() > params["lane_change_duration"]:
                return self._transition_to(VehicleState.CRUISING)
                
        # Check for traffic lights - high priority
        traffic_light_state = self._check_traffic_lights(sensor_data)
        if traffic_light_state:
            return self._transition_to(traffic_light_state)
            
        # Check for turns
        if self._check_turning(sensor_data):
            return self._transition_to(VehicleState.TURNING)
            
        # Check for overtaking opportunities
        overtaking_state = self._check_overtaking(sensor_data)
        if overtaking_state:
            return self._transition_to(overtaking_state)
            
        # Check for yielding situations
        if self._check_yielding(sensor_data):
            return self._transition_to(VehicleState.YIELDING)
            
        # Check for merging situations
        if self._check_merging(sensor_data):
            return self._transition_to(VehicleState.MERGING)
            
        # Default to cruising if no other state is triggered
        if self.current_state != VehicleState.CRUISING:
            return self._transition_to(VehicleState.CRUISING)
            
        return self.current_state
        
    def _check_emergency(self, sensor_data, reduced_threshold=False):
        """Check for emergency situations"""
        threshold = 5.0 if reduced_threshold else 10.0
        
        # Check for imminent collisions with vehicles
        for vehicle in sensor_data.get("nearby_vehicles", []):
            if vehicle["distance"] < threshold:
                if not reduced_threshold:  # Only log on initial detection
                    print(f"Emergency! Vehicle too close: {vehicle['distance']:.1f}m")
                    self.state_data["emergency_vehicle"] = vehicle["id"]
                return True
                
        # Check for pedestrians
        for pedestrian in sensor_data.get("pedestrians", []):
            if pedestrian["distance"] < threshold * 0.5:  # More sensitive for pedestrians
                if not reduced_threshold:
                    print(f"Emergency! Pedestrian too close: {pedestrian['distance']:.1f}m")
                    self.state_data["emergency_pedestrian"] = pedestrian["id"]
                return True
                
        # Check for obstacles
        for obstacle in sensor_data.get("obstacles", []):
            if obstacle["distance"] < threshold:
                if not reduced_threshold:
                    print(f"Emergency! Obstacle detected: {obstacle['distance']:.1f}m")
                    self.state_data["emergency_obstacle"] = obstacle["type"]
                return True
                
        return False
        
    def _check_traffic_lights(self, sensor_data):
        """Check for traffic lights and determine appropriate state"""
        for tl in sensor_data.get("traffic_lights", []):
            # Special handling for 3-way and 4-way junctions
            if tl.get("is_special_junction", False):
                # Always stop for red and yellow at special junctions
                if tl["state"] in ["r", "y"] and tl["distance"] < 100:
                    junction_type = "3-way/4-way"
                    print(f"Vehicle stopping for {junction_type} junction traffic light: {tl['state']} at distance {tl['distance']:.1f}m")
                    self.state_data["traffic_light"] = tl
                    return VehicleState.STOPPING
            else:
                # Regular traffic light handling
                if tl["state"] in ["r", "y"] and tl["distance"] < 80:
                    print(f"Vehicle stopping for traffic light: {tl['state']} at distance {tl['distance']:.1f}m")
                    self.state_data["traffic_light"] = tl
                    return VehicleState.STOPPING
                    
        return None
        
    def _check_turning(self, sensor_data):
        """Check if vehicle needs to turn"""
        # Check for upcoming turns in route
        if "route" in sensor_data and "current_edge" in sensor_data:
            current_edge = sensor_data["current_edge"]
            route = sensor_data["route"]
            
            # Find current position in route
            if current_edge in route:
                idx = route.index(current_edge)
                if idx < len(route) - 1:
                    next_edge = route[idx + 1]
                    
                    # Check if this is a turn
                    if "edges" in sensor_data and next_edge in sensor_data["edges"]:
                        current_angle = sensor_data["edges"][current_edge].get("angle", 0)
                        next_angle = sensor_data["edges"][next_edge].get("angle", 0)
                        
                        # Calculate angle difference
                        angle_diff = abs((next_angle - current_angle + 180) % 360 - 180)
                        
                        # If angle difference is significant, it's a turn
                        if angle_diff > 30:
                            # Check if we're close enough to the turn
                            if sensor_data.get("distance_to_next_edge", 100) < 50:
                                print(f"Preparing for turn: {angle_diff:.1f}° turn in {sensor_data.get('distance_to_next_edge', 0):.1f}m")
                                self.state_data["turn_angle"] = angle_diff
                                return True
        
        # Simplified check for turns based on sensor data flag
        if "turning" in sensor_data:
            return True
            
        return False
        
    def _is_vehicle_ahead(self, sensor_data, vehicle_id, max_distance):
        """Check if a specific vehicle is ahead within max_distance"""
        for vehicle in sensor_data.get("nearby_vehicles", []):
            if vehicle["id"] == vehicle_id and vehicle["distance"] < max_distance:
                return True
        return False
        
    def _check_overtaking(self, sensor_data):
        """Check if overtaking is possible and necessary"""
        # Only consider overtaking if we're cruising
        if self.current_state != VehicleState.CRUISING:
            return None
            
        params = self.state_params[VehicleState.OVERTAKING]
        
        # Check for slower vehicles ahead
        for vehicle in sensor_data.get("nearby_vehicles", []):
            # Only consider vehicles ahead in same lane
            if (vehicle["distance"] < 30 and 
                vehicle["relative_position"] == "ahead" and
                vehicle["speed"] < sensor_data["current_speed"] * (1 - params["min_speed_difference"])):
                
                # Check if lane change is safe
                if self._is_lane_change_safe(sensor_data, "left"):
                    print(f"Overtaking slower vehicle: {vehicle['id']} (speed: {vehicle['speed']:.1f} vs {sensor_data['current_speed']:.1f})")
                    self.state_data["overtaking_vehicle"] = vehicle["id"]
                    return VehicleState.OVERTAKING
                    
        return None
        
    def _is_lane_change_safe(self, sensor_data, direction):
        """Check if lane change in given direction is safe"""
        # Check if lane exists
        if f"{direction}_lane_exists" in sensor_data and not sensor_data[f"{direction}_lane_exists"]:
            return False
            
        # Check for vehicles in target lane
        safe_front = True
        safe_rear = True
        
        for vehicle in sensor_data.get("nearby_vehicles", []):
            if vehicle["lane"] == sensor_data.get("current_lane", 0) + (1 if direction == "left" else -1):
                # Check if vehicle is too close in front or behind
                if vehicle["relative_position"] == "ahead" and vehicle["distance"] < 20:
                    safe_front = False
                elif vehicle["relative_position"] == "behind" and vehicle["distance"] < 15:
                    safe_rear = False
                    
        return safe_front and safe_rear
        
    def _check_yielding(self, sensor_data):
        """Check if vehicle needs to yield"""
        # Check for yield signs
        for sign in sensor_data.get("traffic_signs", []):
            if sign["type"] == "yield" and sign["distance"] < 50:
                # Check for cross traffic
                if sensor_data.get("cross_traffic", False):
                    print(f"Yielding to cross traffic at {sign['distance']:.1f}m")
                    return True
                    
        # Check for vehicles with right of way
        for vehicle in sensor_data.get("nearby_vehicles", []):
            if vehicle.get("has_right_of_way", False) and vehicle["distance"] < 30:
                print(f"Yielding to vehicle with right of way: {vehicle['id']}")
                return True
                
        return False
        
    def _check_merging(self, sensor_data):
        """Check if vehicle needs to merge"""
        # Check if current lane ends
        if sensor_data.get("lane_ends", False):
            lane_end_distance = sensor_data.get("lane_end_distance", 100)
            
            # Start merging when approaching lane end
            if lane_end_distance < 50:
                # Check if merge is safe
                if self._is_lane_change_safe(sensor_data, "left" if sensor_data.get("merge_direction", "left") == "left" else "right"):
                    print(f"Merging due to lane ending in {lane_end_distance:.1f}m")
                    return True
                    
        # Check for merge signs
        for sign in sensor_data.get("traffic_signs", []):
            if sign["type"] == "merge" and sign["distance"] < 50:
                print(f"Preparing to merge at {sign['distance']:.1f}m")
                return True
                
        return False
        
    def get_action_parameters(self):
        """Get parameters for the current state to guide vehicle control"""
        return self.state_params.get(self.current_state, {})