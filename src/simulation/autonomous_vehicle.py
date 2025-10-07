#!/usr/bin/env python
# Autonomous vehicle class for simulation

import traci
import random
import math
from src.pathfinding.hybrid_astar import HybridAStar
from src.perception.sensor_fusion import SensorFusion
from src.collision.spatial_hash import SpatialHash
from src.behavior.state_machine import StateMachine

class AutonomousVehicle:
    """
    Class representing an autonomous vehicle in the simulation
    """
    def __init__(self, vehicle_id, route_id="route_0", vehicle_type="autonomous"):
        self.id = vehicle_id
        self.route_id = route_id
        self.vehicle_type = vehicle_type
        self.is_active = False
        self.target_speed = 8.33  # 30 km/h in m/s (reduced from 50 km/h)
        self.current_state = "CRUISING"
        
        # Initialize components
        self.pathfinder = HybridAStar()
        self.sensor_fusion = SensorFusion()
        self.collision_detector = SpatialHash()
        self.behavior = StateMachine(initial_state="CRUISING")
        
        # Path planning
        self.current_path = []
        self.current_path_index = 0
        
    def add_to_simulation(self, traci_control):
        """
        Add this vehicle to the simulation
        """
        # Choose a random route between route_0 and route_1
        self.route_id = random.choice(["route_0", "route_1"])
        
        # Add vehicle to simulation
        success = traci_control.add_vehicle(
            vehicle_id=self.id,
            route_id=self.route_id,
            vehicle_type=self.vehicle_type,
            depart_pos=0,
            depart_lane=0,
            depart_speed=0
        )
        
        if success:
            self.is_active = True
            return True
        return False
        
    def update(self, step, fused_data=None):
        """
        Update vehicle state for the current simulation step
        
        Args:
            step: Current simulation step
            fused_data: Processed sensor data from sensor fusion
        """
        if not self.is_active:
            return
            
        try:
            # Get current position from TraCI
            if self.id in traci.vehicle.getIDList():
                self.position = traci.vehicle.getPosition(self.id)
                self.speed = traci.vehicle.getSpeed(self.id)
                self.heading = traci.vehicle.getAngle(self.id)
                
                # Get sensor data (nearby vehicles, traffic lights, etc.)
                if fused_data:
                    # Use the fused data from sensor fusion
                    sensor_data = fused_data
                else:
                    # Fallback to direct sensor data collection
                    sensor_data = self.get_sensor_data()
                
                # Update behavior state based on sensor data
                new_state = self.behavior.update(sensor_data)
                if new_state != self.current_state:
                    self.current_state = new_state
                    print(f"Vehicle {self.id} changed state to {self.current_state}")
                
                # Execute behavior based on current state
                self.execute_behavior()
                
                # Update collision detection
                if fused_data and 'objects' in fused_data:
                    self.collision_detector.update_objects(self.position, fused_data['objects'])
            else:
                # Vehicle has completed its route, try to add it back with a new route
                print(f"Vehicle {self.id} completed its route, adding it back with a new route")
                # Switch to the other route
                self.route_id = "route_1" if self.route_id == "route_0" else "route_0"
                try:
                    # Add vehicle with new ID to avoid conflicts
                    new_id = f"{self.id}_{step}"
                    traci.vehicle.add(
                        vehID=new_id,
                        routeID=self.route_id,
                        typeID=self.vehicle_type,
                        departLane="0",
                        departPos="0",
                        departSpeed="0"
                    )
                    # Set vehicle color to make it more visible (bright red)
                    traci.vehicle.setColor(new_id, (255, 0, 0, 255))
                    # Update vehicle ID
                    self.id = new_id
                    print(f"Added vehicle {self.id} back to simulation on route {self.route_id}")
                except Exception as e:
                    print(f"Error adding vehicle back to simulation: {e}")
                    self.is_active = False
        except Exception as e:
            print(f"Error updating vehicle {self.id}: {e}")
    
    def get_sensor_data(self, traci_control=None):
        """
        Get sensor data from the simulation
        """
        if not self.is_active:
            return {
                "position": self.position,
                "current_speed": 0,
                "nearby_vehicles": [],
                "traffic_lights": []
            }
            
        try:
            # Get current vehicle data
            current_position = traci.vehicle.getPosition(self.id)
            current_speed = traci.vehicle.getSpeed(self.id)
            current_lane = traci.vehicle.getLaneID(self.id)
            current_edge = traci.vehicle.getRoadID(self.id)
            
            sensor_data = {
                "position": current_position,
                "current_speed": current_speed,
                "lane_id": current_lane,
                "edge_id": current_edge,
                "nearby_vehicles": [],
                "traffic_lights": [],
                "obstacles": []
            }
            
            # Get nearby vehicles
            all_vehicles = traci.vehicle.getIDList()
            for v_id in all_vehicles:
                if v_id != self.id:
                    try:
                        v_pos = traci.vehicle.getPosition(v_id)
                        v_speed = traci.vehicle.getSpeed(v_id)
                        distance = self.calculate_distance(current_position, v_pos)
                        
                        # Only consider vehicles within 100m
                        if distance < 100:
                            sensor_data["nearby_vehicles"].append({
                                "id": v_id,
                                "position": v_pos,
                                "speed": v_speed,
                                "distance": distance
                            })
                    except:
                        pass
            
            # Get traffic light information with special focus on 3-way and 4-way junctions
            three_way_junctions = ["0", "3", "12", "15"]  # Corner junctions
            four_way_junctions = ["5", "6", "9", "10"]    # Center junctions
            
            # Check if we're approaching a junction with traffic lights
            next_tls = traci.vehicle.getNextTLS(self.id)
            
            if next_tls:
                for tls in next_tls:
                    tls_id, tls_index, tls_dist, tls_state = tls
                    
                    # Special handling for 3-way and 4-way junctions
                    is_special_junction = tls_id in three_way_junctions or tls_id in four_way_junctions
                    
                    # Add to sensor data with higher priority for special junctions
                    sensor_data["traffic_lights"].append({
                        "id": tls_id,
                        "state": tls_state,
                        "distance": tls_dist,
                        "is_special_junction": is_special_junction
                    })
                    
                    # Log approaching special junctions
                    if is_special_junction:
                        junction_type = "3-way" if tls_id in three_way_junctions else "4-way"
                        print(f"Vehicle {self.id} approaching {junction_type} junction {tls_id} with traffic light state {tls_state} at distance {tls_dist}m")
                        
                        # If red or yellow light at close distance, highlight the vehicle
                        if tls_state in ['r', 'y'] and tls_dist < 50:
                            # Make the vehicle more visible when stopping at a traffic light
                            if tls_state == 'r':
                                traci.vehicle.setColor(self.id, (255, 0, 0, 255))  # Red for stopped at red light
                            else:
                                traci.vehicle.setColor(self.id, (255, 255, 0, 255))  # Yellow for slowing down
                        else:
                            # Reset color when moving
                            traci.vehicle.setColor(self.id, (0, 0, 255, 255))  # Blue for normal driving
            
            # Get current lane
            sensor_data["current_lane"] = traci.vehicle.getLaneIndex(self.id)
            
            # Use collision detector to find obstacles
            sensor_data["obstacles"] = self.collision_detector.get_nearby_objects(current_position)
            
            return sensor_data
            
        except Exception as e:
            print(f"Error getting sensor data for vehicle {self.id}: {e}")
            return {
                "position": self.position,
                "current_speed": 0,
                "nearby_vehicles": [],
                "traffic_lights": []
            }
    
    def execute_behavior(self, traci_control=None):
        """
        Execute behavior based on current state
        """
        if not self.is_active:
            return
            
        try:
            # Check for traffic rules first
            if self.obey_traffic_rules():
                # Traffic rules are being enforced, skip normal behavior
                return
                
            if self.current_state == "CRUISING":
                # Normal driving behavior
                self.target_speed = 8.33  # 30 km/h
                traci.vehicle.setSpeed(self.id, self.target_speed)
                traci.vehicle.setColor(self.id, (0, 0, 255, 255))  # Blue for normal driving
                print(f"Vehicle {self.id} cruising at {self.target_speed} m/s")
                return
                
            elif self.current_state == "STOPPING":
                # Gradually reduce speed
                current_speed = traci.vehicle.getSpeed(self.id)
                if current_speed > 0:
                    # Apply braking to gradually slow down
                    deceleration = min(current_speed, 3.0)  # Max deceleration of 3 m/s²
                    new_speed = max(0, current_speed - deceleration)
                    traci.vehicle.setSpeed(self.id, new_speed)
                else:
                    # Fully stopped
                    traci.vehicle.setSpeed(self.id, 0)
                traci.vehicle.setColor(self.id, (255, 0, 0, 255))  # Red for stopping
                print(f"Vehicle {self.id} stopping")
                return
                
            elif self.current_state == "OVERTAKING":
                # Check if overtaking is allowed (not at junctions or traffic lights)
                sensor_data = self.get_sensor_data()
                for tl in sensor_data.get("traffic_lights", []):
                    if tl.get("distance", 100) < 50 and tl.get("state") in ['r', 'y']:
                        # Don't overtake at red/yellow lights
                        self.current_state = "STOPPING"
                        self.execute_behavior()
                        return
                
                # Increase speed and change lane
                self.target_speed = 11.11  # 40 km/h
                traci.vehicle.setSpeed(self.id, self.target_speed)
                
                # Try to change lanes if possible
                try:
                    current_lane = traci.vehicle.getLaneIndex(self.id)
                    # Change to left lane if not already in leftmost lane
                    if current_lane > 0:
                        traci.vehicle.changeLane(self.id, current_lane - 1, 5)
                        print(f"Vehicle {self.id} changing to left lane for overtaking")
                except Exception as e:
                    print(f"Error changing lane: {e}")
                traci.vehicle.setColor(self.id, (255, 255, 0, 255))  # Yellow for overtaking
                return
                
            elif self.current_state == "TURNING":
                # Check if turning at a junction with traffic light
                sensor_data = self.get_sensor_data()
                for tl in sensor_data.get("traffic_lights", []):
                    if tl.get("distance", 100) < 30 and tl.get("state") in ['r', 'y']:
                        # Don't turn on red/yellow
                        self.current_state = "STOPPING"
                        self.execute_behavior()
                        return
                
                # Reduce speed for turning
                self.target_speed = 5.56  # 20 km/h
                traci.vehicle.setSpeed(self.id, self.target_speed)
                traci.vehicle.setColor(self.id, (128, 0, 128, 255))  # Purple for turning
                print(f"Vehicle {self.id} turning at reduced speed")
                return
                
            elif self.current_state == "EMERGENCY":
                # Emergency stop
                self.target_speed = 0
                traci.vehicle.setSpeed(self.id, 0)
                traci.vehicle.setColor(self.id, (255, 0, 0, 255))  # Red color for emergency
                print(f"Vehicle {self.id} emergency stopping!")
                return
        except Exception as e:
            print(f"Error executing behavior for vehicle {self.id}: {e}")
            
    def obey_traffic_rules(self):
        """
        Ensure vehicle obeys traffic rules
        """
        try:
            # Get sensor data including traffic light information
            sensor_data = self.get_sensor_data()
            
            # Check if approaching a traffic light
            for tl in sensor_data.get("traffic_lights", []):
                tl_state = tl.get("state")
                tl_distance = tl.get("distance", 100)
                
                if tl_state == 'r':  # Red light
                    if tl_distance < 50:  # Within stopping distance
                        # Stop at red light
                        print(f"Vehicle {self.id} stopping at RED light")
                        traci.vehicle.setSpeed(self.id, 0)
                        traci.vehicle.setColor(self.id, (200, 0, 0, 255))  # Darker red for stopped at light
                        return True
                elif tl_state == 'y':  # Yellow light
                    if tl_distance < 30:  # Close to junction
                        # Slow down at yellow light
                        print(f"Vehicle {self.id} slowing down at YELLOW light")
                        current_speed = traci.vehicle.getSpeed(self.id)
                        traci.vehicle.setSpeed(self.id, current_speed * 0.5)
                        traci.vehicle.setColor(self.id, (255, 255, 0, 255))  # Yellow for slowing
                        return True
            
            # Check for speed limits
            try:
                edge_id = traci.vehicle.getRoadID(self.id)
                if edge_id and not edge_id.startswith(':'):  # Not an internal edge
                    # Get speed limit for current edge
                    speed_limit = traci.edge.getMaxSpeed(edge_id)
                    
                    # Ensure vehicle doesn't exceed speed limit
                    if self.target_speed > speed_limit:
                        adjusted_speed = min(self.target_speed, speed_limit)
                        traci.vehicle.setSpeed(self.id, adjusted_speed)
                        print(f"Vehicle {self.id} adjusting to speed limit: {speed_limit} m/s")
                        return True
            except Exception as e:
                print(f"Error checking speed limits: {e}")
            
            return False
        except Exception as e:
            print(f"Error in obey_traffic_rules: {e}")
            return False
    
    def calculate_distance(self, pos1, pos2):
        """
        Calculate Euclidean distance between two positions
        """
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)