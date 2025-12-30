# -*- coding: utf-8 -*-
"""
Solar Data Preprocessing Pipeline

Interactive pipeline for preprocessing solar plant data including:
- Data fetching from MongoDB
- Performance ratio calculation
- GMM-based anomaly detection
- Hour-level alignment filtering
- Comprehensive logging and tracking

Usage:
    python main_preprocessing.py

Or import and use programmatically:
    from preprocessing_functions import SolarDataPreprocessor
    
    preprocessor = SolarDataPreprocessor()
    result = preprocessor.preprocess_plant(
        plant_name="CoCa Cola Multan",
        start_date="2025-01-01",
        end_date="2025-09-30"
    )
"""

__version__ = "1.0.0"
__author__ = "SolarFlux Team"

from .preprocessing_functions import SolarDataPreprocessor
from .visualizations import PreprocessingVisualizer
from .console_utils import (
    print_banner,
    print_header,
    print_step,
    print_success,
    print_error,
    print_warning,
    print_info,
    print_progress
)

__all__ = [
    'SolarDataPreprocessor',
    'PreprocessingVisualizer',
    'print_banner',
    'print_header', 
    'print_step',
    'print_success',
    'print_error',
    'print_warning',
    'print_info',
    'print_progress'
]
