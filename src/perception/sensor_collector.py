#!/usr/bin/env python
# Sensor data collector for SUMO vehicles

import traci
import math
import numpy as np
from collections import defaultdict

class SensorCollector:
    """
    Collects sensor data from SUMO vehicles to simulate various vehicle sensors
    including LiDAR, radar, and cameras
    """
    def __init__(self, traci_connection):
        self.traci = traci_connection
        self.lidar_range = 100.0  # meters
        self.radar_range = 150.0  # meters
        self.camera_range = 80.0  # meters
        self.camera_fov = 60.0    # degrees
        
        # Sensor noise parameters
        self.lidar_position_noise = 0.1  # meters
        self.radar_position_noise = 0.5  # meters
        self.radar_velocity_noise = 0.2  # m/s
        self.camera_position_noise = 1.0  # meters
        
    def collect_sensor_data(self, vehicle_id):
        """
        Collect sensor data for a specific vehicle
        
        Args:
            vehicle_id: ID of the ego vehicle
        
        Returns:
            Dictionary containing simulated sensor data
        """
        # Get ego vehicle data
        try:
            ego_pos = self.traci.vehicle.getPosition(vehicle_id)
            ego_angle = self.traci.vehicle.getAngle(vehicle_id)  # degrees, 0 is east, 90 is north
            ego_speed = self.traci.vehicle.getSpeed(vehicle_id)
        except:
            # Vehicle might not exist
            return {"lidar": [], "radar": [], "camera": []}
        
        # Convert angle to radians and adjust to standard coordinate system
        ego_angle_rad = math.radians(90 - ego_angle)
        
        # Get all vehicles
        all_vehicles = self.traci.vehicle.getIDList()
        
        # Collect data from different sensors
        lidar_data = self._collect_lidar_data(vehicle_id, ego_pos, ego_angle_rad, all_vehicles)
        radar_data = self._collect_radar_data(vehicle_id, ego_pos, ego_angle_rad, all_vehicles)
        camera_data = self._collect_camera_data(vehicle_id, ego_pos, ego_angle_rad, all_vehicles)
        
        # Collect traffic light data
        traffic_light_data = self._collect_traffic_light_data(ego_pos)
        
        # Collect road and lane data
        road_data = self._collect_road_data(vehicle_id)
        
        return {
            "lidar": lidar_data,
            "radar": radar_data,
            "camera": camera_data,
            "traffic_lights": traffic_light_data,
            "road_info": road_data,
            "timestamp": self.traci.simulation.getTime()
        }
    
    def _collect_lidar_data(self, ego_id, ego_pos, ego_angle, all_vehicles):
        """Simulate LiDAR sensor data"""
        lidar_objects = []
        
        for veh_id in all_vehicles:
            if veh_id == ego_id:
                continue
                
            try:
                veh_pos = self.traci.vehicle.getPosition(veh_id)
                veh_length = self.traci.vehicle.getLength(veh_id)
                veh_width = self.traci.vehicle.getWidth(veh_id)
                
                # Calculate distance
                dx = veh_pos[0] - ego_pos[0]
                dy = veh_pos[1] - ego_pos[1]
                distance = math.sqrt(dx*dx + dy*dy)
                
                # Check if within LiDAR range
                if distance <= self.lidar_range:
                    # Calculate relative angle
                    rel_angle = math.atan2(dy, dx) - ego_angle
                    rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi  # Normalize to [-pi, pi]
                    
                    # Add noise to position
                    noise_x = np.random.normal(0, self.lidar_position_noise)
                    noise_y = np.random.normal(0, self.lidar_position_noise)
                    
                    lidar_objects.append({
                        "id": veh_id,
                        "position": [veh_pos[0] + noise_x, veh_pos[1] + noise_y],
                        "distance": distance,
                        "angle": math.degrees(rel_angle),
                        "dimensions": [veh_length, veh_width],
                        "type": self.traci.vehicle.getVehicleClass(veh_id),
                        "confidence": max(0.6, 1.0 - distance / self.lidar_range)
                    })
            except:
                # Skip if vehicle data can't be retrieved
                continue
                
        # Add static obstacles if available in SUMO
        # This would require additional SUMO API calls
        
        return lidar_objects
    
    def _collect_radar_data(self, ego_id, ego_pos, ego_angle, all_vehicles):
        """Simulate radar sensor data"""
        radar_objects = []
        
        for veh_id in all_vehicles:
            if veh_id == ego_id:
                continue
                
            try:
                veh_pos = self.traci.vehicle.getPosition(veh_id)
                veh_speed = self.traci.vehicle.getSpeed(veh_id)
                veh_angle = math.radians(90 - self.traci.vehicle.getAngle(veh_id))
                
                # Calculate distance
                dx = veh_pos[0] - ego_pos[0]
                dy = veh_pos[1] - ego_pos[1]
                distance = math.sqrt(dx*dx + dy*dy)
                
                # Check if within radar range
                if distance <= self.radar_range:
                    # Calculate relative angle
                    rel_angle = math.atan2(dy, dx) - ego_angle
                    rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi  # Normalize to [-pi, pi]
                    
                    # Calculate relative velocity (radar is good at this)
                    veh_vel_x = veh_speed * math.cos(veh_angle)
                    veh_vel_y = veh_speed * math.sin(veh_angle)
                    
                    ego_vel_x = self.traci.vehicle.getSpeed(ego_id) * math.cos(ego_angle)
                    ego_vel_y = self.traci.vehicle.getSpeed(ego_id) * math.sin(ego_angle)
                    
                    rel_vel_x = veh_vel_x - ego_vel_x
                    rel_vel_y = veh_vel_y - ego_vel_y
                    
                    # Add noise to velocity and position
                    noise_vx = np.random.normal(0, self.radar_velocity_noise)
                    noise_vy = np.random.normal(0, self.radar_velocity_noise)
                    noise_x = np.random.normal(0, self.radar_position_noise)
                    noise_y = np.random.normal(0, self.radar_position_noise)
                    
                    radar_objects.append({
                        "id": veh_id,
                        "position": [veh_pos[0] + noise_x, veh_pos[1] + noise_y],
                        "velocity": [rel_vel_x + noise_vx, rel_vel_y + noise_vy],
                        "speed": veh_speed,
                        "distance": distance,
                        "angle": math.degrees(rel_angle),
                        "type": "vehicle",  # Radar is not good at classification
                        "confidence": max(0.5, 1.0 - distance / self.radar_range)
                    })
            except:
                # Skip if vehicle data can't be retrieved
                continue
                
        return radar_objects
    
    def _collect_camera_data(self, ego_id, ego_pos, ego_angle, all_vehicles):
        """Simulate camera sensor data"""
        camera_objects = []
        
        for veh_id in all_vehicles:
            if veh_id == ego_id:
                continue
                
            try:
                veh_pos = self.traci.vehicle.getPosition(veh_id)
                veh_length = self.traci.vehicle.getLength(veh_id)
                veh_width = self.traci.vehicle.getWidth(veh_id)
                veh_class = self.traci.vehicle.getVehicleClass(veh_id)
                
                # Calculate distance
                dx = veh_pos[0] - ego_pos[0]
                dy = veh_pos[1] - ego_pos[1]
                distance = math.sqrt(dx*dx + dy*dy)
                
                # Calculate relative angle
                rel_angle = math.atan2(dy, dx) - ego_angle
                rel_angle = (rel_angle + math.pi) % (2 * math.pi) - math.pi  # Normalize to [-pi, pi]
                
                # Check if within camera range and field of view
                if distance <= self.camera_range and abs(math.degrees(rel_angle)) <= self.camera_fov / 2:
                    # Add noise to position (camera has more position uncertainty)
                    noise_x = np.random.normal(0, self.camera_position_noise)
                    noise_y = np.random.normal(0, self.camera_position_noise)
                    
                    # Camera is good at classification
                    type_confidence = max(0.7, 1.0 - distance / self.camera_range)
                    
                    camera_objects.append({
                        "id": veh_id,
                        "position": [veh_pos[0] + noise_x, veh_pos[1] + noise_y],
                        "distance": distance,
                        "angle": math.degrees(rel_angle),
                        "dimensions": [veh_length, veh_width],
                        "type": veh_class,
                        "type_confidence": type_confidence,
                        "confidence": max(0.4, 1.0 - distance / self.camera_range)
                    })
            except:
                # Skip if vehicle data can't be retrieved
                continue
                
        # Add traffic signs and signals if available
        # This would require additional SUMO API calls
        
        return camera_objects
    
    def _collect_traffic_light_data(self, ego_pos):
        """Collect data about nearby traffic lights"""
        traffic_lights = []
        
        # Get all traffic lights
        tl_ids = self.traci.trafficlight.getIDList()
        
        for tl_id in tl_ids:
            try:
                # Get traffic light position (junction position)
                junction_id = self.traci.trafficlight.getControlledJunctions(tl_id)[0]
                junction_pos = self.traci.junction.getPosition(junction_id)
                
                # Calculate distance
                dx = junction_pos[0] - ego_pos[0]
                dy = junction_pos[1] - ego_pos[1]
                distance = math.sqrt(dx*dx + dy*dy)
                
                # Only include nearby traffic lights (within camera range)
                if distance <= self.camera_range:
                    # Get current state
                    state = self.traci.trafficlight.getRedYellowGreenState(tl_id)
                    
                    traffic_lights.append({
                        "id": tl_id,
                        "junction_id": junction_id,
                        "position": junction_pos,
                        "distance": distance,
                        "state": state,
                        "controlled_links": self.traci.trafficlight.getControlledLinks(tl_id)
                    })
            except:
                # Skip if traffic light data can't be retrieved
                continue
                
        return traffic_lights
    
    def _collect_road_data(self, vehicle_id):
        """Collect data about the current road and lane"""
        try:
            # Get current edge and lane
            edge_id = self.traci.vehicle.getRoadID(vehicle_id)
            lane_id = self.traci.vehicle.getLaneID(vehicle_id)
            lane_index = self.traci.vehicle.getLaneIndex(vehicle_id)
            
            # Get edge and lane data
            if edge_id.startswith(":"):
                # Vehicle is on an internal edge (junction)
                road_data = {
                    "edge_id": edge_id,
                    "lane_id": lane_id,
                    "lane_index": lane_index,
                    "is_junction": True,
                    "speed_limit": self.traci.vehicle.getAllowedSpeed(vehicle_id),
                    "lane_position": self.traci.vehicle.getLanePosition(vehicle_id)
                }
            else:
                # Vehicle is on a normal edge
                road_data = {
                    "edge_id": edge_id,
                    "lane_id": lane_id,
                    "lane_index": lane_index,
                    "is_junction": False,
                    "speed_limit": self.traci.lane.getMaxSpeed(lane_id),
                    "lane_length": self.traci.lane.getLength(lane_id),
                    "lane_position": self.traci.vehicle.getLanePosition(vehicle_id),
                    "lane_count": len(self.traci.edge.getLanes(edge_id))
                }
                
            return road_data
        except:
            # Return empty data if vehicle data can't be retrieved
            return {"edge_id": "", "lane_id": "", "is_junction": False}