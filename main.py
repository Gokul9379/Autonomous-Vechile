#!/usr/bin/env python
# Main entry point for the autonomous vehicle simulation

import os
import sys
from src.simulation.simulation_runner import SimulationRunner
from src.simulation.sumo_setup import SUMOSetup

def main():
    """
    Main function to run the autonomous vehicle simulation
    """
    print("Starting Autonomous Vehicle Simulation...")
    
    # Setup SUMO environment
    sumo_setup = SUMOSetup()
    sumo_setup.configure()
    
    # Create and run simulation
    simulation = SimulationRunner()
    simulation.run()
    
    print("Simulation completed successfully.")

if __name__ == "__main__":
    main()