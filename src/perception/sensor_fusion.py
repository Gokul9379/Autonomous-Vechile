#!/usr/bin/env python
# Sensor fusion for autonomous vehicle perception

import numpy as np
import math
from collections import defaultdict

class SensorFusion:
    """
    Sensor fusion system for combining data from multiple sensors
    Uses Kalman filtering for tracking and fusing sensor data
    """
    def __init__(self):
        self.tracked_objects = {}  # Dictionary of tracked objects
        self.object_history = defaultdict(list)  # History of object states
        self.last_update_time = 0
        
    def update(self, sensor_data, timestamp):
        """
        Update tracked objects with new sensor data
        
        Args:
            sensor_data: Dictionary containing data from different sensors
            timestamp: Current simulation time
        
        Returns:
            Dictionary of fused perception data
        """
        # Calculate time delta
        dt = timestamp - self.last_update_time if self.last_update_time > 0 else 0.1
        self.last_update_time = timestamp
        
        # Process different sensor types
        lidar_objects = sensor_data.get("lidar", [])
        radar_objects = sensor_data.get("radar", [])
        camera_objects = sensor_data.get("camera", [])
        
        # Combine detections from different sensors
        all_detections = self._associate_detections(lidar_objects, radar_objects, camera_objects)
        
        # Update tracked objects
        self._update_tracks(all_detections, dt)
        
        # Clean up stale tracks
        self._clean_stale_tracks()
        
        # Return fused perception data
        return self._generate_fused_output()
    
    def _associate_detections(self, lidar_objects, radar_objects, camera_objects):
        """Associate detections from different sensors to the same physical objects"""
        associated_detections = {}
        
        # Process LIDAR detections (considered most reliable for position)
        for obj in lidar_objects:
            obj_id = obj.get("id")
            if not obj_id:
                continue
                
            associated_detections[obj_id] = {
                "position": obj.get("position", [0, 0]),
                "velocity": obj.get("velocity", [0, 0]),
                "type": obj.get("type", "unknown"),
                "confidence": obj.get("confidence", 0.8),
                "sensors": ["lidar"],
                "raw_detections": {"lidar": obj}
            }
        
        # Associate radar detections with existing objects or add new ones
        for obj in radar_objects:
            obj_id = obj.get("id")
            position = obj.get("position", [0, 0])
            
            # Try to associate with existing detection
            associated = False
            for existing_id, existing_obj in associated_detections.items():
                if self._positions_match(position, existing_obj["position"], threshold=3.0):
                    # Update existing object with radar data
                    existing_obj["sensors"].append("radar")
                    existing_obj["raw_detections"]["radar"] = obj
                    
                    # Radar is good for velocity
                    if "velocity" in obj:
                        existing_obj["velocity"] = obj["velocity"]
                        
                    associated = True
                    break
            
            # If not associated, add as new object
            if not associated and obj_id:
                associated_detections[obj_id] = {
                    "position": position,
                    "velocity": obj.get("velocity", [0, 0]),
                    "type": obj.get("type", "unknown"),
                    "confidence": obj.get("confidence", 0.7),
                    "sensors": ["radar"],
                    "raw_detections": {"radar": obj}
                }
        
        # Associate camera detections (good for classification)
        for obj in camera_objects:
            obj_id = obj.get("id")
            position = obj.get("position", [0, 0])
            
            # Try to associate with existing detection
            associated = False
            for existing_id, existing_obj in associated_detections.items():
                if self._positions_match(position, existing_obj["position"], threshold=3.5):
                    # Update existing object with camera data
                    existing_obj["sensors"].append("camera")
                    existing_obj["raw_detections"]["camera"] = obj
                    
                    # Camera is good for object type classification
                    if "type" in obj and obj.get("type_confidence", 0) > 0.7:
                        existing_obj["type"] = obj["type"]
                        
                    associated = True
                    break
            
            # If not associated, add as new object
            if not associated and obj_id:
                associated_detections[obj_id] = {
                    "position": position,
                    "velocity": obj.get("velocity", [0, 0]),
                    "type": obj.get("type", "unknown"),
                    "confidence": obj.get("confidence", 0.6),
                    "sensors": ["camera"],
                    "raw_detections": {"camera": obj}
                }
        
        return associated_detections
    
    def _positions_match(self, pos1, pos2, threshold=2.0):
        """Check if two positions are close enough to be the same object"""
        if not pos1 or not pos2:
            return False
            
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        distance = math.sqrt(dx*dx + dy*dy)
        
        return distance < threshold
    
    def _update_tracks(self, detections, dt):
        """Update tracked objects using Kalman filter"""
        # Process each detection
        for obj_id, detection in detections.items():
            if obj_id in self.tracked_objects:
                # Update existing track
                self._update_existing_track(obj_id, detection, dt)
            else:
                # Initialize new track
                self._initialize_new_track(obj_id, detection)
    
    def _initialize_new_track(self, obj_id, detection):
        """Initialize a new track for an object"""
        position = detection["position"]
        velocity = detection["velocity"]
        
        # Initial state: [x, y, vx, vy]
        state = np.array([position[0], position[1], velocity[0], velocity[1]])
        
        # Initial covariance matrix
        covariance = np.diag([2.0, 2.0, 1.0, 1.0])
        
        # Store track
        self.tracked_objects[obj_id] = {
            "state": state,
            "covariance": covariance,
            "type": detection["type"],
            "age": 1,
            "last_update": self.last_update_time,
            "confidence": detection["confidence"],
            "sensors": detection["sensors"]
        }
        
        # Add to history
        self.object_history[obj_id].append({
            "time": self.last_update_time,
            "position": position,
            "velocity": velocity
        })
    
    def _update_existing_track(self, obj_id, detection, dt):
        """Update an existing track with new detection"""
        track = self.tracked_objects[obj_id]
        
        # Get current state
        state = track["state"]
        covariance = track["covariance"]
        
        # Prediction step (simple constant velocity model)
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Process noise
        Q = np.array([
            [dt**4/4, 0, dt**3/2, 0],
            [0, dt**4/4, 0, dt**3/2],
            [dt**3/2, 0, dt**2, 0],
            [0, dt**3/2, 0, dt**2]
        ]) * 0.1
        
        # Predict
        predicted_state = F @ state
        predicted_covariance = F @ covariance @ F.T + Q
        
        # Update step
        if detection["position"]:
            # Measurement matrix (we only measure position)
            H = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ])
            
            # Measurement noise
            R = np.diag([1.0, 1.0])
            
            # Measurement
            z = np.array([detection["position"][0], detection["position"][1]])
            
            # Innovation
            y = z - H @ predicted_state
            
            # Innovation covariance
            S = H @ predicted_covariance @ H.T + R
            
            # Kalman gain
            K = predicted_covariance @ H.T @ np.linalg.inv(S)
            
            # Update state
            updated_state = predicted_state + K @ y
            updated_covariance = (np.eye(4) - K @ H) @ predicted_covariance
            
            # Update track
            track["state"] = updated_state
            track["covariance"] = updated_covariance
            track["age"] += 1
            track["last_update"] = self.last_update_time
            
            # Update confidence based on number of sensors
            sensor_confidence = min(0.9, 0.5 + 0.2 * len(detection["sensors"]))
            track["confidence"] = 0.7 * track["confidence"] + 0.3 * sensor_confidence
            
            # Update type if detection has higher confidence
            if "type" in detection and detection.get("type_confidence", 0) > 0.7:
                track["type"] = detection["type"]
            
            # Add to history
            self.object_history[obj_id].append({
                "time": self.last_update_time,
                "position": [updated_state[0], updated_state[1]],
                "velocity": [updated_state[2], updated_state[3]]
            })
        else:
            # No measurement, just use prediction
            track["state"] = predicted_state
            track["covariance"] = predicted_covariance
            track["age"] += 1
            track["confidence"] *= 0.9  # Reduce confidence when no measurement
    
    def _clean_stale_tracks(self):
        """Remove tracks that haven't been updated recently"""
        stale_threshold = 3.0  # seconds
        
        stale_ids = []
        for obj_id, track in self.tracked_objects.items():
            if self.last_update_time - track["last_update"] > stale_threshold:
                stale_ids.append(obj_id)
                
        for obj_id in stale_ids:
            del self.tracked_objects[obj_id]
            # Keep history for analysis
    
    def _generate_fused_output(self):
        """Generate fused perception output from tracked objects"""
        fused_objects = []
        
        for obj_id, track in self.tracked_objects.items():
            state = track["state"]
            
            # Only include objects with sufficient confidence
            if track["confidence"] > 0.5:
                fused_objects.append({
                    "id": obj_id,
                    "position": [state[0], state[1]],
                    "velocity": [state[2], state[3]],
                    "speed": math.sqrt(state[2]**2 + state[3]**2),
                    "heading": math.atan2(state[3], state[2]),
                    "type": track["type"],
                    "confidence": track["confidence"],
                    "age": track["age"]
                })
        
        return {
            "objects": fused_objects,
            "timestamp": self.last_update_time
        }
    
    def get_object_history(self, obj_id):
        """Get history of a specific object"""
        return self.object_history.get(obj_id, [])
    
    def get_all_objects(self):
        """Get all currently tracked objects"""
        return self._generate_fused_output()["objects"]