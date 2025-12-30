# -*- coding: utf-8 -*-
"""
Main Entry Point for Solar Data Preprocessing Pipeline

Usage:
    python main_preprocessing.py

This script provides an interactive interface for preprocessing solar plant data.
It follows a step-by-step flow:
1. Select plant from available MongoDB databases
2. Enter date range
3. Fetch and transform data
4. Run GMM anomaly detection
5. Interactive review of anomalies
6. Hour-level alignment filtering
7. Save cleaned data and logs
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing_functions import SolarDataPreprocessor
from console_utils import (
    print_banner, print_header, print_step, print_success, print_error,
    print_warning, print_info, print_progress, print_divider,
    print_plant_table, prompt_input, prompt_int, confirm, Colors
)


def main():
    """
    Main interactive preprocessing workflow
    """
    # Print banner
    print_banner()
    
    # Initialize preprocessor
    print_progress("Initializing preprocessor...")
    
    try:
        preprocessor = SolarDataPreprocessor()
        print_success("Preprocessor initialized!")
    except Exception as e:
        print_error(f"Failed to initialize preprocessor: {e}")
        return
    
    # STEP 1: Plant Selection
    print_step(1, 7, "Plant Selection")
    
    print_progress("Fetching available plants from MongoDB...")
    plants = preprocessor.get_available_plants()
    
    if not plants:
        print_error("No plants found in MongoDB! Check your connection.")
        return
    
    print_success(f"Found {len(plants)} plant(s)")
    print("\nAvailable plants:\n")
    print_plant_table(plants)
    
    # Get plant selection
    plant_idx = prompt_int(
        "Select plant number",
        default=1,
        min_val=1,
        max_val=len(plants)
    )
    
    selected_plant = plants[plant_idx - 1]
    plant_name = selected_plant['name']
    
    print_success(f"Selected: {plant_name}")
    
    # STEP 2: Date Range
    print_step(2, 7, "Date Range")
    
    # Default dates
    default_end = datetime.now().strftime('%Y-%m-%d')
    default_start = (datetime.now() - timedelta(days=270)).strftime('%Y-%m-%d')
    
    print_info(f"Default range: {default_start} to {default_end}")
    
    start_date = prompt_input(
        f"Start date (YYYY-MM-DD)",
        default=default_start
    )
    
    end_date = prompt_input(
        f"End date (YYYY-MM-DD)",
        default=default_end
    )
    
    # Validate dates
    try:
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start_dt > end_dt:
            print_error("Start date must be before end date!")
            return
        
        days_span = (end_dt - start_dt).days
        print_success(f"Date range: {start_date} → {end_date} ({days_span} days)")
        
    except ValueError as e:
        print_error(f"Invalid date format: {e}")
        return
    
    # Confirm before proceeding
    print_divider()
    print(f"\n{Colors.BOLD}📋 PREPROCESSING CONFIGURATION{Colors.END}")
    print_divider()
    print(f"  Plant      : {plant_name}")
    print(f"  Date Range : {start_date} → {end_date} ({days_span} days)")
    print(f"  Database   : {selected_plant['db_name']}")
    print_divider()
    
    if not confirm("Proceed with preprocessing?", default=True):
        print_warning("Aborted by user.")
        return
    
    # Run preprocessing
    try:
        result = preprocessor.preprocess_plant(
            plant_name=plant_name,
            start_date=start_date,
            end_date=end_date,
            n_trials=50
        )
        
        if result.get('success'):
            print_info("🎉 Preprocessing completed successfully!")
        else:
            print_error(f"Preprocessing failed: {result.get('error', 'Unknown error')}")
    
    except KeyboardInterrupt:
        print_warning("\nAborted by user (Ctrl+C)")
    except Exception as e:
        print_error(f"Preprocessing failed with error: {e}")
        raise


def quick_test():
    """
    Quick test mode - uses default settings for first plant
    """
    print_banner()
    print_header("QUICK TEST MODE")
    
    preprocessor = SolarDataPreprocessor()
    plants = preprocessor.get_available_plants()
    
    if plants:
        plant = plants[0]
        print_info(f"Testing with: {plant['name']}")
        
        result = preprocessor.preprocess_plant(
            plant_name=plant['name'],
            start_date="2025-01-01",
            end_date="2025-09-30",
            n_trials=30  # Fewer trials for faster testing
        )
        
        return result
    else:
        print_error("No plants available for testing")
        return None


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
    else:
        main()
