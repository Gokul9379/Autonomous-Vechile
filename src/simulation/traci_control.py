#!/usr/bin/env python
# TraCI control for SUMO simulation

import os
import sys
import traci
import random

class TraCIControl:
    """
    Class for controlling SUMO via TraCI
    """
    def __init__(self):
        self.connected = False
        self.vehicle_routes = {}
        self.traffic_lights = []
        
    def connect(self, config_file):
        """
        Connect to SUMO via TraCI
        """
        if not self.connected:
            try:
                traci.start(["sumo-gui", "-c", config_file])
                self.connected = True
                print("Connected to SUMO via TraCI")
            except Exception as e:
                print(f"Error connecting to SUMO: {e}")
                sys.exit(1)
        
    def step(self):
        """
        Advance simulation by one step
        """
        if self.connected:
            traci.simulationStep()
    
    def get_simulation_time(self):
        """
        Get the current simulation time
        """
        if self.connected:
            return traci.simulation.getTime()
        return 0
    
    def add_vehicle(self, vehicle_id, route_id="route_0", vehicle_type="autonomous", depart_pos=0, depart_lane=0, depart_speed=0):
        """
        Add a vehicle to the simulation
        """
        if self.connected:
            try:
                if vehicle_id not in traci.vehicle.getIDList():
                    traci.vehicle.add(
                        vehID=vehicle_id,
                        routeID=route_id,
                        typeID=vehicle_type,
                        departLane=str(depart_lane),
                        departPos=str(depart_pos),
                        departSpeed=str(depart_speed)
                    )
                    # Set vehicle color to make it more visible (bright red)
                    traci.vehicle.setColor(vehicle_id, (255, 0, 0, 255))
                    # Store route for this vehicle
                    self.vehicle_routes[vehicle_id] = route_id
                    print(f"Added vehicle {vehicle_id} to simulation on route {route_id}")
                    return True
                else:
                    print(f"Vehicle {vehicle_id} already exists in simulation")
                    return False
            except Exception as e:
                print(f"Error adding vehicle {vehicle_id}: {e}")
                return False
    
    def control_vehicle(self, vehicle_id, speed=None, lane=None, route=None):
        """
        Control a vehicle in the simulation
        """
        if self.connected and vehicle_id in traci.vehicle.getIDList():
            try:
                if speed is not None:
                    traci.vehicle.setSpeed(vehicle_id, speed)
                if lane is not None:
                    traci.vehicle.changeLane(vehicle_id, lane, 5)  # 5 second duration for lane change
                if route is not None and route != self.vehicle_routes.get(vehicle_id):
                    traci.vehicle.setRouteID(vehicle_id, route)
                    self.vehicle_routes[vehicle_id] = route
                return True
            except Exception as e:
                print(f"Error controlling vehicle {vehicle_id}: {e}")
                return False
        return False
        
    def add_traffic_lights(self):
        """
        Configure traffic lights in the simulation, with special focus on 3-junction and 4-junction areas
        """
        if self.connected:
            try:
                # Get all traffic lights in the network
                tl_ids = traci.trafficlight.getIDList()
                self.traffic_lights = tl_ids
                
                # Define junction IDs for 3-way and 4-way junctions
                # In a grid network, these are typically the intersections
                three_way_junctions = ["0", "3", "12", "15"]  # Corner junctions are typically 3-way
                four_way_junctions = ["5", "6", "9", "10"]    # Center junctions are typically 4-way
                
                # Set traffic light programs
                for tl_id in tl_ids:
                    # Check if this is a 3-way or 4-way junction
                    if tl_id in three_way_junctions:
                        # 3-way junction with longer green time for main road
                        phases = [
                            traci.trafficlight.Phase(40, "GGGrrr", 0, 0),    # Main road green
                            traci.trafficlight.Phase(5, "yyyrrr", 0, 0),     # Main road yellow
                            traci.trafficlight.Phase(20, "rrrGGG", 0, 0),    # Side road green
                            traci.trafficlight.Phase(5, "rrryyy", 0, 0)      # Side road yellow
                        ]
                        print(f"Setting 3-way junction traffic light at {tl_id}")
                    elif tl_id in four_way_junctions:
                        # 4-way junction with equal green time for all directions
                        phases = [
                            traci.trafficlight.Phase(30, "GGGrrrGGGrrr", 0, 0),  # North-South green
                            traci.trafficlight.Phase(5, "yyyrrryyyrrr", 0, 0),   # North-South yellow
                            traci.trafficlight.Phase(30, "rrrGGGrrrGGG", 0, 0),  # East-West green
                            traci.trafficlight.Phase(5, "rrryyyrrryyy", 0, 0)    # East-West yellow
                        ]
                        print(f"Setting 4-way junction traffic light at {tl_id}")
                    else:
                        # Default traffic light program for other junctions
                        phases = [
                            traci.trafficlight.Phase(25, "GGGrrr", 0, 0),    # Direction 1 green
                            traci.trafficlight.Phase(5, "yyyrrr", 0, 0),     # Direction 1 yellow
                            traci.trafficlight.Phase(25, "rrrGGG", 0, 0),    # Direction 2 green
                            traci.trafficlight.Phase(5, "rrryyy", 0, 0)      # Direction 2 yellow
                        ]
                    
                    # Create and set the program
                    try:
                        program = traci.trafficlight.Logic("custom_program", 0, 0, phases)
                        traci.trafficlight.setProgramLogic(tl_id, program)
                        
                        # Set traffic light color to be more visible
                        if tl_id in three_way_junctions or tl_id in four_way_junctions:
                            # Make these traffic lights more visible by adding a POI
                            try:
                                pos = traci.junction.getPosition(tl_id)
                                poi_id = f"tl_marker_{tl_id}"
                                # Add a larger, more visible marker for traffic lights
                                traci.poi.add(poi_id, pos[0], pos[1], (255, 0, 0, 255), "traffic_light", 20, 1)
                                
                                # Add text label to identify the junction
                                label_id = f"tl_label_{tl_id}"
                                junction_type = "3-way" if tl_id in three_way_junctions else "4-way"
                                traci.poi.add(label_id, pos[0] + 5, pos[1] + 5, (0, 0, 0, 255), f"{junction_type} Junction", 5, 1)
                                
                                print(f"Added enhanced marker for traffic light at {junction_type} junction {tl_id}")
                            except Exception as e:
                                print(f"Could not add marker for junction {tl_id}: {e}")
                        
                        print(f"Set custom program for traffic light {tl_id}")
                    except Exception as e:
                        print(f"Error setting program for traffic light {tl_id}: {e}")
                
                # Add visual indicators for traffic light states
                self.add_traffic_light_indicators(three_way_junctions + four_way_junctions)
                
                print(f"Configured {len(tl_ids)} traffic lights with special focus on 3-way and 4-way junctions")
                return True
            except Exception as e:
                print(f"Error configuring traffic lights: {e}")
                return False
        return False
        
    def add_traffic_light_indicators(self, junction_ids):
        """
        Add visual indicators to show traffic light states
        """
        try:
            for junction_id in junction_ids:
                pos = traci.junction.getPosition(junction_id)
                
                # Add red light indicator
                red_id = f"red_light_{junction_id}"
                traci.polygon.add(red_id, [
                    (pos[0] - 3, pos[1] - 3),
                    (pos[0] - 3, pos[1] + 3),
                    (pos[0] + 3, pos[1] + 3),
                    (pos[0] + 3, pos[1] - 3)
                ], (255, 0, 0, 255), True, "traffic_light", 1, 1)
                
                # Add green light indicator
                green_id = f"green_light_{junction_id}"
                traci.polygon.add(green_id, [
                    (pos[0] - 3, pos[1] - 8),
                    (pos[0] - 3, pos[1] - 2),
                    (pos[0] + 3, pos[1] - 2),
                    (pos[0] + 3, pos[1] - 8)
                ], (0, 255, 0, 255), True, "traffic_light", 1, 1)
                
                print(f"Added traffic light indicators for junction {junction_id}")
        except Exception as e:
            print(f"Error adding traffic light indicators: {e}")
            
    def update_traffic_lights(self):
        """
        Update traffic light indicators based on current state
        """
        if not self.connected:
            return
            
        try:
            for tl_id in self.traffic_lights:
                current_state = traci.trafficlight.getRedYellowGreenState(tl_id)
                current_phase = traci.trafficlight.getPhase(tl_id)
                
                # Update indicator visibility based on current state
                red_id = f"red_light_{tl_id}"
                green_id = f"green_light_{tl_id}"
                
                # Check if indicators exist
                if red_id in traci.polygon.getIDList() and green_id in traci.polygon.getIDList():
                    # Determine if red or green is dominant in the current state
                    red_count = current_state.count('r')
                    green_count = current_state.count('G')
                    
                    # Show the dominant color
                    if red_count > green_count:
                        traci.polygon.setColor(red_id, (255, 0, 0, 255))
                        traci.polygon.setColor(green_id, (0, 255, 0, 50))  # Dim green
                    else:
                        traci.polygon.setColor(red_id, (255, 0, 0, 50))  # Dim red
                        traci.polygon.setColor(green_id, (0, 255, 0, 255))
        except Exception as e:
            print(f"Error updating traffic light indicators: {e}")
    
    def close(self):
        """
        Close TraCI connection
        """
        if self.connected:
            traci.close()
            self.connected = False
            print("Closed TraCI connection")