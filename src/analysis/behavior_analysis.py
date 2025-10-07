#!/usr/bin/env python
# AI behavior analysis for autonomous vehicles

import numpy as np
import math
from collections import defaultdict, deque

class BehaviorAnalysis:
    """
    Analyzes autonomous vehicle behavior and provides safety metrics and recommendations
    """
    def __init__(self, history_length=100):
        self.vehicle_history = defaultdict(lambda: deque(maxlen=history_length))
        self.safety_scores = {}
        self.efficiency_scores = {}
        self.last_analysis_time = 0
        self.analysis_interval = 5.0  # seconds
        
    def record_vehicle_state(self, vehicle_id, state_data, timestamp):
        """
        Record vehicle state for later analysis
        
        Args:
            vehicle_id: ID of the vehicle
            state_data: Dictionary containing vehicle state data
            timestamp: Current simulation time
        """
        # Add timestamp to state data
        state_data['timestamp'] = timestamp
        
        # Record state
        self.vehicle_history[vehicle_id].append(state_data)
        
    def analyze_behavior(self, timestamp):
        """
        Analyze recorded vehicle behavior if enough time has passed
        
        Args:
            timestamp: Current simulation time
            
        Returns:
            Dictionary containing analysis results if performed, None otherwise
        """
        # Check if enough time has passed since last analysis
        if timestamp - self.last_analysis_time < self.analysis_interval:
            return None
            
        self.last_analysis_time = timestamp
        
        # Analyze behavior for each vehicle
        analysis_results = {}
        
        for vehicle_id, history in self.vehicle_history.items():
            if len(history) < 10:  # Need enough data points
                continue
                
            # Calculate safety metrics
            safety_score = self._calculate_safety_score(vehicle_id, history)
            
            # Calculate efficiency metrics
            efficiency_score = self._calculate_efficiency_score(vehicle_id, history)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(vehicle_id, history, safety_score, efficiency_score)
            
            # Store scores
            self.safety_scores[vehicle_id] = safety_score
            self.efficiency_scores[vehicle_id] = efficiency_score
            
            # Add to results
            analysis_results[vehicle_id] = {
                'safety_score': safety_score,
                'efficiency_score': efficiency_score,
                'recommendations': recommendations
            }
            
        return analysis_results
    
    def _calculate_safety_score(self, vehicle_id, history):
        """Calculate safety score based on vehicle history"""
        # Initialize metrics
        min_distance = float('inf')
        hard_brakes = 0
        traffic_light_violations = 0
        lane_changes = 0
        
        # Analyze history
        prev_state = None
        for state in history:
            # Check minimum distance to other vehicles
            if 'objects' in state:
                for obj in state['objects']:
                    if 'distance' in obj:
                        min_distance = min(min_distance, obj['distance'])
            
            # Check for hard braking
            if prev_state and 'speed' in state and 'speed' in prev_state:
                deceleration = max(0, prev_state['speed'] - state['speed']) / (state['timestamp'] - prev_state['timestamp'])
                if deceleration > 3.0:  # m/s²
                    hard_brakes += 1
            
            # Check for traffic light violations
            if 'traffic_lights' in state and state.get('state') != 'STOPPING':
                for tl in state['traffic_lights']:
                    if 'state' in tl and 'r' in tl['state'].lower() and tl.get('distance', 100) < 20:
                        traffic_light_violations += 1
            
            # Check for lane changes
            if prev_state and 'lane_id' in state and 'lane_id' in prev_state:
                if state['lane_id'] != prev_state['lane_id'] and not state.get('is_junction', False):
                    lane_changes += 1
            
            prev_state = state
        
        # Calculate safety score (0-100)
        safety_score = 100
        
        # Penalize for close distances
        if min_distance < float('inf'):
            if min_distance < 2.0:
                safety_score -= 30
            elif min_distance < 5.0:
                safety_score -= 15
            elif min_distance < 10.0:
                safety_score -= 5
        
        # Penalize for hard brakes
        safety_score -= min(20, hard_brakes * 5)
        
        # Penalize for traffic light violations
        safety_score -= min(40, traffic_light_violations * 20)
        
        # Penalize for excessive lane changes
        if lane_changes > 5:
            safety_score -= min(10, (lane_changes - 5) * 2)
        
        return max(0, safety_score)
    
    def _calculate_efficiency_score(self, vehicle_id, history):
        """Calculate efficiency score based on vehicle history"""
        # Initialize metrics
        avg_speed = 0
        speed_variance = 0
        stops = 0
        progress = 0
        
        # Extract speeds and positions
        speeds = []
        positions = []
        timestamps = []
        
        for state in history:
            if 'speed' in state:
                speeds.append(state['speed'])
            if 'position' in state:
                positions.append(state['position'])
            if 'timestamp' in state:
                timestamps.append(state['timestamp'])
        
        # Calculate average speed
        if speeds:
            avg_speed = sum(speeds) / len(speeds)
            
            # Calculate speed variance
            speed_variance = sum((s - avg_speed) ** 2 for s in speeds) / len(speeds)
        
        # Calculate number of stops
        for i in range(1, len(speeds)):
            if speeds[i] < 0.5 and speeds[i-1] >= 0.5:
                stops += 1
        
        # Calculate progress (distance traveled)
        if len(positions) >= 2:
            total_distance = 0
            for i in range(1, len(positions)):
                dx = positions[i][0] - positions[i-1][0]
                dy = positions[i][1] - positions[i-1][1]
                total_distance += math.sqrt(dx*dx + dy*dy)
            
            # Calculate time elapsed
            if timestamps:
                time_elapsed = timestamps[-1] - timestamps[0]
                if time_elapsed > 0:
                    progress = total_distance / time_elapsed
        
        # Calculate efficiency score (0-100)
        efficiency_score = 50  # Base score
        
        # Reward for good average speed (around 8-10 m/s is optimal)
        if 7.5 <= avg_speed <= 10.5:
            efficiency_score += 20
        elif 5.0 <= avg_speed < 7.5 or 10.5 < avg_speed <= 13.0:
            efficiency_score += 10
        elif avg_speed > 13.0:
            efficiency_score -= 10  # Penalize speeding
        
        # Reward for consistent speed (low variance)
        if speed_variance < 2.0:
            efficiency_score += 15
        elif speed_variance < 5.0:
            efficiency_score += 5
        else:
            efficiency_score -= 5
        
        # Penalize for excessive stops
        efficiency_score -= min(15, stops * 3)
        
        # Reward for good progress
        if progress > 7.0:
            efficiency_score += 15
        elif progress > 5.0:
            efficiency_score += 10
        elif progress > 3.0:
            efficiency_score += 5
        
        return max(0, min(100, efficiency_score))
    
    def _generate_recommendations(self, vehicle_id, history, safety_score, efficiency_score):
        """Generate recommendations based on analysis"""
        recommendations = []
        
        # Safety recommendations
        if safety_score < 70:
            # Check for specific issues
            min_distance = float('inf')
            for state in history:
                if 'objects' in state:
                    for obj in state['objects']:
                        if 'distance' in obj:
                            min_distance = min(min_distance, obj['distance'])
            
            if min_distance < 5.0:
                recommendations.append("Increase following distance to improve safety")
            
            # Check for traffic light behavior
            tl_violations = 0
            for state in history:
                if 'traffic_lights' in state and state.get('state') != 'STOPPING':
                    for tl in state['traffic_lights']:
                        if 'state' in tl and 'r' in tl['state'].lower() and tl.get('distance', 100) < 20:
                            tl_violations += 1
            
            if tl_violations > 0:
                recommendations.append("Improve traffic light detection and stopping behavior")
        
        # Efficiency recommendations
        if efficiency_score < 70:
            # Calculate speed statistics
            speeds = [state['speed'] for state in history if 'speed' in state]
            if speeds:
                avg_speed = sum(speeds) / len(speeds)
                speed_variance = sum((s - avg_speed) ** 2 for s in speeds) / len(speeds)
                
                if avg_speed < 5.0:
                    recommendations.append("Increase average speed for better efficiency")
                elif avg_speed > 13.0:
                    recommendations.append("Reduce speed to improve safety and efficiency")
                
                if speed_variance > 5.0:
                    recommendations.append("Maintain more consistent speed to improve efficiency")
            
            # Check for excessive stops
            stops = 0
            for i in range(1, len(speeds)):
                if speeds[i] < 0.5 and speeds[i-1] >= 0.5:
                    stops += 1
            
            if stops > 3:
                recommendations.append("Reduce unnecessary stops to improve efficiency")
        
        # If no specific recommendations but scores are low
        if not recommendations:
            if safety_score < 80:
                recommendations.append("Review overall driving behavior to improve safety")
            if efficiency_score < 80:
                recommendations.append("Optimize route planning and speed control for better efficiency")
        
        return recommendations
    
    def get_overall_metrics(self):
        """Get overall metrics for all vehicles"""
        if not self.safety_scores or not self.efficiency_scores:
            return None
            
        avg_safety = sum(self.safety_scores.values()) / len(self.safety_scores)
        avg_efficiency = sum(self.efficiency_scores.values()) / len(self.efficiency_scores)
        
        return {
            'average_safety_score': avg_safety,
            'average_efficiency_score': avg_efficiency,
            'vehicle_count': len(self.safety_scores)
        }
    
    def get_vehicle_metrics(self, vehicle_id):
        """Get metrics for a specific vehicle"""
        if vehicle_id not in self.safety_scores or vehicle_id not in self.efficiency_scores:
            return None
            
        return {
            'safety_score': self.safety_scores[vehicle_id],
            'efficiency_score': self.efficiency_scores[vehicle_id]
        }