#!/usr/bin/env python
# Simulation runner for autonomous vehicle simulation

import os
import sys
import traci
from src.simulation.autonomous_vehicle import AutonomousVehicle
from src.simulation.traci_control import TraCIControl
from src.perception.sensor_fusion import SensorFusion
from src.perception.sensor_collector import SensorCollector
from src.analysis.behavior_analysis import BehaviorAnalysis

class SimulationRunner:
    """
    Main class for running the simulation
    """
    def __init__(self, config_file="results/simulation.sumocfg", max_steps=1000):
        self.config_file = config_file
        self.max_steps = max_steps
        self.traci_control = TraCIControl()
        self.vehicles = []
        self.sensor_fusion = SensorFusion()
        self.sensor_collector = None  # Will be initialized after TraCI connection
        self.behavior_analysis = BehaviorAnalysis()
        
    def setup(self):
        """
        Setup the simulation environment
        """
        # Connect to SUMO via TraCI
        self.traci_control.connect(self.config_file)
        
        # Initialize sensor collector after TraCI connection
        self.sensor_collector = SensorCollector(traci)
        
        # Create and add multiple autonomous vehicles to simulation
        for i in range(5):  # Add 5 vehicles
            av = AutonomousVehicle(f"av_{i}")
            if av.add_to_simulation(self.traci_control):
                self.vehicles.append(av)
                print(f"Added autonomous vehicle {av.id} to simulation")
            else:
                print(f"Failed to add autonomous vehicle {av.id} to simulation")
                
        # Add traffic lights
        self.traci_control.add_traffic_lights()
        
        # Skip traffic light indicators for now as junction IDs need verification
        # We'll continue with the simulation without the indicators
        
    def run(self):
        """
        Run the simulation continuously until manually closed
        """
        self.setup()
        
        print("Running simulation continuously. Press Ctrl+C to stop...")
        
        # Main simulation loop - run indefinitely
        step = 0
        try:
            while True:
                # Update simulation step
                self.traci_control.step()
                
                # Update traffic light indicators
                self.traci_control.update_traffic_lights()
                
                # Update all vehicles
                for vehicle in self.vehicles:
                    # Collect sensor data
                    sensor_data = self.sensor_collector.collect_sensor_data(vehicle.id)
                    
                    # Process sensor data with sensor fusion
                    fused_data = self.sensor_fusion.update(sensor_data, self.traci_control.get_simulation_time())
                    
                    # Update vehicle with fused perception data
                    vehicle.update(step, fused_data)
                    
                    # Ensure continuous driving
                    self.ensure_continuous_driving(vehicle, step)
                    
                # Record vehicle states for behavior analysis
                for vehicle in self.vehicles:
                    if vehicle.is_active:
                        vehicle_state = {
                            'position': traci.vehicle.getPosition(vehicle.id),
                            'speed': traci.vehicle.getSpeed(vehicle.id),
                            'state': vehicle.current_state,
                            'objects': fused_data.get('objects', []) if 'fused_data' in locals() else []
                        }
                        self.behavior_analysis.record_vehicle_state(vehicle.id, vehicle_state, self.traci_control.get_simulation_time())
                
                # Analyze behavior periodically
                if step % 100 == 0:
                    analysis_results = self.behavior_analysis.analyze_behavior(self.traci_control.get_simulation_time())
                    if analysis_results:
                        print(f"\nSimulation step: {step}")
                        print("Behavior Analysis Results:")
                        for veh_id, results in analysis_results.items():
                            print(f"  Vehicle {veh_id}:")
                            print(f"    Safety Score: {results['safety_score']:.1f}/100")
                            print(f"    Efficiency Score: {results['efficiency_score']:.1f}/100")
                            if results['recommendations']:
                                print(f"    Recommendations:")
                                for rec in results['recommendations']:
                                    print(f"      - {rec}")
                        print("")
                    else:
                        print(f"Simulation step: {step}")
                
                step += 1
                
        except KeyboardInterrupt:
            print("\nSimulation interrupted by user.")
        finally:
            # Close TraCI connection
            self.traci_control.close()
            
            print("Simulation completed.")
            
    def ensure_continuous_driving(self, vehicle, step):
        """
        Ensure vehicles keep driving continuously around the map
        """
        try:
            # Get vehicle data
            vehicle_id = vehicle.id
            
            # Check if vehicle exists in simulation
            if not traci.vehicle.getIDList() or vehicle_id not in traci.vehicle.getIDList():
                return
                
            # Get current route and edge
            current_route = traci.vehicle.getRoute(vehicle_id)
            current_route_index = traci.vehicle.getRouteIndex(vehicle_id)
            
            # If vehicle is near the end of its route (last 2 edges), reroute it
            if current_route_index >= len(current_route) - 2:
                # Get available routes from the network
                route_ids = traci.route.getIDList()
                
                if route_ids:
                    # Select a random route from available routes
                    import random
                    new_route_id = random.choice(route_ids)
                    
                    # Assign the new route to the vehicle
                    traci.vehicle.setRouteID(vehicle_id, new_route_id)
                    print(f"Vehicle {vehicle_id} rerouted to continue driving on route {new_route_id}")
                else:
                    # If no predefined routes, create a new random route
                    edge_ids = traci.edge.getIDList()
                    # Filter out internal edges (usually prefixed with ':')
                    edge_ids = [e for e in edge_ids if not e.startswith(':')]
                    
                    if edge_ids:
                        import random
                        # Create a route with random edges (at least 10 edges for continuous driving)
                        random_edges = [current_route[-1]]  # Start from the last edge of current route
                        
                        # Add random edges to create a loop
                        for _ in range(10):
                            # Get successors of the last edge
                            last_edge = random_edges[-1]
                            successors = traci.edge.getSuccessors(last_edge)
                            
                            if successors:
                                # Choose a random successor
                                next_edge = random.choice(successors)[0]
                                random_edges.append(next_edge)
                            else:
                                # If no successors, choose a random edge
                                next_edge = random.choice(edge_ids)
                                random_edges.append(next_edge)
                        
                        # Create a new route
                        new_route_id = f"dynamic_route_{vehicle_id}_{step}"
                        try:
                            traci.route.add(new_route_id, random_edges)
                            traci.vehicle.setRouteID(vehicle_id, new_route_id)
                            print(f"Created new dynamic route for vehicle {vehicle_id}")
                        except traci.exceptions.TraCIException as e:
                            print(f"Error creating route: {e}")
            
        except Exception as e:
            print(f"Error ensuring continuous driving for vehicle {vehicle.id}: {e}")