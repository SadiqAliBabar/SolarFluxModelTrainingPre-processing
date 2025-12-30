# -*- coding: utf-8 -*-
"""
Solar Data Preprocessing Functions
Core preprocessing logic for plant-level data cleaning and anomaly detection

This module contains the SolarDataPreprocessor class that handles:
- Data fetching from MongoDB
- Performance ratio calculation
- GMM-based anomaly detection
- Hour-level alignment filtering
- Interactive review loops
- Logging and tracking
"""

import os
import uuid
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings

# ML imports
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import optuna

# MongoDB
from pymongo import MongoClient

# Local imports
from console_utils import (
    print_banner, print_header, print_step, print_substep,
    print_box, print_success, print_error, print_warning, print_info,
    print_progress, print_divider, print_table, print_plant_table,
    print_anomaly_summary, print_hour_filter_summary, print_final_summary,
    print_output_files, prompt_choice, prompt_input, prompt_dates,
    prompt_float, prompt_int, confirm, Colors
)
from visualizations import PreprocessingVisualizer

# Suppress warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)


class SolarDataPreprocessor:
    """
    Interactive Data Preprocessing Pipeline for Solar Plants
    
    Handles plant-level data preprocessing with:
    - MongoDB data fetching
    - Performance ratio calculation  
    - GMM anomaly detection with manual review
    - Hour-level alignment filtering
    - Comprehensive logging
    """
    
    def __init__(self,
                 mongo_uri: str = "mongodb://admin:nexa%40Dbs@3.7.12.126:27017/",
                 base_path: str = "G:/Shared drives/Nexalyze/SolarFlux/SolarFlux_Model_Training"):
        """
        Initialize the preprocessor
        
        Args:
            mongo_uri: MongoDB connection string
            base_path: Base path for output files
        """
        self.mongo_uri = mongo_uri
        self.base_path = Path(base_path)
        
        # Output directories
        self.plant_output_dir = (
            self.base_path / "data_from_data_preprocessing_for_Model_Training" / 
            "filtered_data" / "filtered_plant_level"
        )
        self.inverter_output_dir = (
            self.base_path / "data_from_data_preprocessing_for_Model_Training" / 
            "filtered_data" / "filtered_inverter_level"
        )
        self.tracking_dir = (
            self.base_path / "data_from_data_preprocessing_for_Model_Training" / "tracking"
        )
        self.misc_dir = (
            self.base_path / "data_from_data_preprocessing_for_Model_Training" / "miscellaneous"
        )
        
        # Create directories
        for d in [self.plant_output_dir, self.inverter_output_dir, 
                  self.tracking_dir, self.misc_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Initialize visualizer
        self.visualizer = PreprocessingVisualizer(theme='dark')
        
        # State tracking
        self.current_state = {}
        self.manual_additions = []
        self.manual_removals = []
    
    @staticmethod
    def normalize_plant_name(name: str, to_db: bool = False) -> str:
        """
        Normalize plant name between display and database formats
        
        Args:
            name: Plant name
            to_db: If True, convert spaces to underscores for DB name
        
        Returns:
            Normalized name
        """
        if to_db:
            return name.replace(' ', '_')
        else:
            return name.replace('_', ' ')
    
    def get_available_plants(self) -> List[Dict[str, str]]:
        """
        Get list of available plants from MongoDB
        
        Returns:
            List of dicts with 'name' and 'db_name' keys
        """
        try:
            client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=5000)
            db_names = client.list_database_names()
            
            plants = []
            for db in db_names:
                if db.startswith('shams_') and db != 'shams_admin' and db != 'shams_all':
                    plant_name = db.replace('shams_', '').replace('_', ' ')
                    plants.append({
                        'name': plant_name,
                        'db_name': db
                    })
            
            client.close()
            return sorted(plants, key=lambda x: x['name'])
        
        except Exception as e:
            print_error(f"Failed to connect to MongoDB: {e}")
            return []
    
    def fetch_plant_data(self,
                         plant_name: str,
                         start_date: str,
                         end_date: str) -> pd.DataFrame:
        """
        Fetch raw plant-level data from MongoDB
        
        Args:
            plant_name: Plant name (with spaces)
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
        
        Returns:
            DataFrame with raw plant data
        """
        db_name = f"shams_{self.normalize_plant_name(plant_name, to_db=True)}"
        collection_name = "HR_PL_PRD"
        
        print_progress(f"Connecting to {db_name}...")
        
        try:
            client = MongoClient(self.mongo_uri)
            db = client[db_name]
            collection = db[collection_name]
            
            # Query with date range
            query = {
                "Plant": plant_name,
                "timestamp": {
                    "$gte": f"{start_date} 00:00:00",
                    "$lte": f"{end_date} 23:59:59"
                }
            }
            
            print_progress(f"Fetching data from {start_date} to {end_date}...")
            
            data = list(collection.find(query))
            client.close()
            
            if not data:
                print_warning(f"No records found for {plant_name} in date range")
                return pd.DataFrame()
            
            df = pd.DataFrame(data).drop(columns=["_id"], errors="ignore")
            
            # Flatten nested dataItemMap if present
            if "dataItemMap" in df.columns:
                df = df.join(pd.json_normalize(df["dataItemMap"], sep="_"))
                df = df.drop(columns=["dataItemMap"])
            
            return df
        
        except Exception as e:
            print_error(f"Failed to fetch data: {e}")
            return pd.DataFrame()
    
    def transform_and_compute_pr(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Transform raw data and compute daily performance ratios
        
        Args:
            df: Raw DataFrame from MongoDB
        
        Returns:
            Tuple of (transformed hourly df, daily grouped df with PR)
        """
        df = df.copy()
        
        # Convert timestamp
        print_substep("Converting timestamps...")
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['date'] = df['timestamp'].dt.date
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        
        # Filter valid records
        print_substep("Filtering valid records (radiation > 0, power > 0)...")
        df_valid = df[
            (df['radiation_intensity'] > 0) &
            (df['inverter_power'] > 0) &
            (df['Plant Capacity'] > 0)
        ].copy()
        
        # Aggregate to daily level
        print_substep("Aggregating to daily level...")
        df_grouped = df_valid.groupby('date').agg(
            total_inverter_power=('inverter_power', 'sum'),  # Wh
            total_radiation_intensity=('radiation_intensity', 'sum'),  # kWh/m²
            plant_capacity_kw=('Plant Capacity', 'first')  # kW
        ).reset_index()
        
        # Convert power from Wh to kWh
        df_grouped['total_inverter_power'] /= 1000
        
        # Compute Performance Ratio (NS)
        print_substep("Computing performance ratio...")
        df_grouped['performance_ratio'] = np.where(
            df_grouped['total_radiation_intensity'] > 0,
            df_grouped['total_inverter_power'] / 
            (df_grouped['total_radiation_intensity'] * df_grouped['plant_capacity_kw']),
            np.nan
        )
        
        # Drop invalid PR values
        df_grouped = df_grouped.dropna(subset=['performance_ratio'])
        
        return df, df_grouped
    
    def detect_anomalies_gmm(self,
                             df_grouped: pd.DataFrame,
                             n_trials: int = 50,
                             relaxation_offset: float = 1.0) -> pd.DataFrame:
        """
        Detect anomalous days using GMM with Optuna optimization
        
        Uses single feature (performance_ratio) as per original notebook
        
        Args:
            df_grouped: Daily aggregated DataFrame with 'performance_ratio'
            n_trials: Number of Optuna trials
            relaxation_offset: Threshold relaxation (higher = fewer anomalies)
        
        Returns:
            DataFrame with 'anomaly' and 'log_likelihood' columns added
        """
        df = df_grouped.copy()
        
        # Prepare features - single feature as per original
        X = df[['performance_ratio']].values
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Optuna objective function
        def objective(trial):
            n_components = trial.suggest_int("n_components", 2, 2)  # Fixed at 2
            covariance_type = trial.suggest_categorical(
                "covariance_type", 
                ["full", "tied", "diag", "spherical"]
            )
            
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type=covariance_type,
                random_state=42
            )
            gmm.fit(X_scaled)
            
            return gmm.bic(X_scaled)  # Minimize BIC
        
        # Run optimization
        print_progress(f"Running GMM optimization ({n_trials} trials)...")
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        
        # Get best parameters
        best_params = study.best_params
        
        # Train final model
        gmm = GaussianMixture(
            n_components=best_params["n_components"],
            covariance_type=best_params["covariance_type"],
            random_state=42
        )
        gmm.fit(X_scaled)
        
        # Calculate log-likelihood scores
        log_likelihood = gmm.score_samples(X_scaled)
        
        # Calculate threshold (median-based as per original)
        thresholds = np.linspace(np.min(log_likelihood), np.max(log_likelihood), 1000)
        threshold = thresholds[np.argmin(np.abs(thresholds - np.median(log_likelihood)))]
        
        # Apply relaxation and flag anomalies
        df['log_likelihood'] = log_likelihood
        df['anomaly'] = log_likelihood < (threshold - relaxation_offset)
        
        # Store GMM parameters for logging
        self.current_state['gmm_params'] = {
            'n_components': best_params['n_components'],
            'covariance_type': best_params['covariance_type'],
            'relaxation_offset': relaxation_offset,
            'bic_score': study.best_value,
            'threshold': threshold
        }
        
        return df
    
    def filter_hours_by_alignment(self,
                                   df: pd.DataFrame,
                                   non_anomalous_dates: set,
                                   std_co: float = 0.9) -> pd.DataFrame:
        """
        Filter hours based on radiation-power alignment
        
        Args:
            df: Hourly DataFrame
            non_anomalous_dates: Set of dates to keep (non-anomalous)
            std_co: Standard deviation coefficient for threshold
        
        Returns:
            Filtered DataFrame with alignment columns
        """
        # Filter to non-anomalous days only
        df_filtered = df[df['date'].isin(non_anomalous_dates)].copy()
        
        # Filter valid records
        df_filtered = df_filtered[
            (df_filtered['radiation_intensity'] > 0) &
            (df_filtered['inverter_power'] > 0)
        ].copy()
        
        if len(df_filtered) == 0:
            return df_filtered
        
        # Extract temporal features
        df_filtered['timestamp'] = pd.to_datetime(df_filtered['timestamp'])
        df_filtered['day'] = df_filtered['timestamp'].dt.date
        df_filtered['hour'] = df_filtered['timestamp'].dt.hour
        
        # Normalize radiation and power (Min-Max scaling)
        df_filtered['radiation_norm'] = (
            (df_filtered['radiation_intensity'] - df_filtered['radiation_intensity'].min()) /
            (df_filtered['radiation_intensity'].max() - df_filtered['radiation_intensity'].min() + 1e-8)
        )
        df_filtered['power_norm'] = (
            (df_filtered['inverter_power'] - df_filtered['inverter_power'].min()) /
            (df_filtered['inverter_power'].max() - df_filtered['inverter_power'].min() + 1e-8)
        )
        
        # Calculate alignment difference
        df_filtered['diff'] = (df_filtered['radiation_norm'] - df_filtered['power_norm']).abs()
        
        # Calculate threshold
        threshold = df_filtered['diff'].mean() + std_co * df_filtered['diff'].std()
        
        # Flag aligned hours
        df_filtered['is_aligned'] = df_filtered['diff'] <= threshold
        
        # Store stats
        self.current_state['alignment_threshold'] = threshold
        
        return df_filtered
    
    def interactive_day_review(self,
                               df_grouped: pd.DataFrame,
                               plant_name: str) -> pd.DataFrame:
        """
        Interactive loop for reviewing and adjusting day-level anomaly detection
        
        Args:
            df_grouped: DataFrame with anomaly flags
            plant_name: Name of the plant
        
        Returns:
            Updated DataFrame after user review
        """
        self.manual_additions = []
        self.manual_removals = []
        
        while True:
            # Calculate current stats
            total = len(df_grouped)
            anomalous = df_grouped['anomaly'].sum()
            normal = total - anomalous
            
            # Show summary
            print_anomaly_summary(total, anomalous, normal)
            
            # Show plot
            print_info("Opening anomaly visualization in browser...")
            print_info("(Review the plot, then return here to continue)")
            
            fig = self.visualizer.plot_anomalies(df_grouped, plant_name)
            self.visualizer.show(fig)
            
            # Prompt for action
            print_divider()
            print(f"{Colors.BOLD}🔄 INTERACTIVE REVIEW{Colors.END}")
            print_divider()
            print(f"Current: {Colors.RED}{anomalous} anomalous{Colors.END} │ "
                  f"{Colors.GREEN}{normal} normal{Colors.END}")
            
            choice = prompt_choice(
                "\nWhat would you like to do?",
                [
                    "[Y] Accept and continue to hour filtering",
                    "[A] Add dates to anomalies",
                    "[R] Remove dates from anomalies",
                    "[V] View specific date details",
                    "[G] Re-run GMM with different relaxation offset",
                    "[L] List all current anomalous dates"
                ],
                default='Y'
            )
            
            if choice == 'Y':
                print_success("Day-level filtering accepted!")
                return df_grouped
            
            elif choice == 'A':
                dates = prompt_dates("Enter dates to ADD as anomalies (YYYY-MM-DD, comma-separated):")
                if dates:
                    for d in dates:
                        df_grouped.loc[df_grouped['date'].astype(str) == d, 'anomaly'] = True
                        if d not in self.manual_additions:
                            self.manual_additions.append(d)
                    print_success(f"Added {len(dates)} date(s) to anomalies")
            
            elif choice == 'R':
                dates = prompt_dates("Enter dates to REMOVE from anomalies (YYYY-MM-DD, comma-separated):")
                if dates:
                    for d in dates:
                        df_grouped.loc[df_grouped['date'].astype(str) == d, 'anomaly'] = False
                        if d not in self.manual_removals:
                            self.manual_removals.append(d)
                    print_success(f"Removed {len(dates)} date(s) from anomalies")
            
            elif choice == 'V':
                date_str = prompt_input("Enter date to view (YYYY-MM-DD)")
                if date_str:
                    row = df_grouped[df_grouped['date'].astype(str) == date_str]
                    if len(row) > 0:
                        row = row.iloc[0]
                        print_box(f"Details for {date_str}", {
                            'Performance Ratio': f"{row['performance_ratio']:.4f}",
                            'Inverter Power (kWh)': f"{row['total_inverter_power']:.2f}",
                            'Radiation (kWh/m²)': f"{row['total_radiation_intensity']:.2f}",
                            'Log Likelihood': f"{row['log_likelihood']:.4f}",
                            'Is Anomaly': str(row['anomaly'])
                        }, emoji="📅")
                    else:
                        print_warning(f"Date {date_str} not found in data")
            
            elif choice == 'G':
                new_offset = prompt_float(
                    "Enter new relaxation offset (higher = fewer anomalies)",
                    default=1.0,
                    min_val=0.0,
                    max_val=5.0
                )
                
                # Re-run GMM
                print_progress("Re-running GMM with new relaxation...")
                df_clean = df_grouped.drop(columns=['log_likelihood', 'anomaly'], errors='ignore')
                df_grouped = self.detect_anomalies_gmm(df_clean, relaxation_offset=new_offset)
                print_success(f"GMM re-run with relaxation_offset={new_offset}")
            
            elif choice == 'L':
                anomalous_dates = df_grouped[df_grouped['anomaly']]['date'].astype(str).tolist()
                print(f"\n📅 Anomalous dates ({len(anomalous_dates)} total):")
                # Print in columns
                for i in range(0, len(anomalous_dates), 5):
                    chunk = anomalous_dates[i:i+5]
                    print("   " + "  ".join(chunk))
    
    def interactive_hour_review(self,
                                df_filtered: pd.DataFrame,
                                df_raw: pd.DataFrame,
                                non_anomalous_dates: set,
                                plant_name: str,
                                initial_std_co: float = 0.9) -> Tuple[pd.DataFrame, float]:
        """
        Interactive loop for tuning STD threshold for hour filtering
        
        Args:
            df_filtered: Filtered DataFrame with alignment columns
            df_raw: Raw hourly DataFrame (for re-filtering)
            non_anomalous_dates: Set of non-anomalous dates
            plant_name: Name of the plant
            initial_std_co: Starting STD coefficient
        
        Returns:
            Tuple of (cleaned DataFrame, final std_co value)
        """
        std_co = initial_std_co
        
        while True:
            # Apply current threshold
            df_filtered = self.filter_hours_by_alignment(df_raw, non_anomalous_dates, std_co)
            
            if len(df_filtered) == 0:
                print_error("No data remaining after filtering!")
                return df_filtered, std_co
            
            # Calculate stats
            total = len(df_filtered)
            aligned = df_filtered['is_aligned'].sum()
            removed = total - aligned
            
            # Show summary
            print_hour_filter_summary(total, aligned, removed, std_co)
            
            # Show plot
            print_info("Opening hour alignment visualization in browser...")
            fig = self.visualizer.plot_hour_alignment(df_filtered, plant_name, std_co)
            self.visualizer.show(fig)
            
            # Prompt for action
            print_divider()
            print(f"{Colors.BOLD}🔄 STD THRESHOLD TUNING{Colors.END}")
            print_divider()
            print(f"Current: std_co = {std_co} │ {aligned:,} hours ({aligned/total*100:.1f}%)")
            
            choice = prompt_choice(
                "\nAdjust std_co?",
                [
                    f"[Y] Accept std_co = {std_co} and save",
                    "[+] Increase by 0.1 (less strict → keep more hours)",
                    "[-] Decrease by 0.1 (more strict → remove more hours)",
                    "[C] Enter custom value",
                    "[P] Preview a different value (without applying)"
                ],
                default='Y'
            )
            
            if choice == 'Y':
                df_cleaned = df_filtered[df_filtered['is_aligned'] == True].copy()
                df_cleaned.reset_index(drop=True, inplace=True)
                print_success(f"Hour filtering accepted with std_co = {std_co}")
                return df_cleaned, std_co
            
            elif choice == '+':
                std_co = round(std_co + 0.1, 1)
                print_info(f"Increased std_co to {std_co}")
            
            elif choice == '-':
                std_co = max(0.1, round(std_co - 0.1, 1))
                print_info(f"Decreased std_co to {std_co}")
            
            elif choice == 'C':
                std_co = prompt_float(
                    "Enter custom std_co value",
                    default=std_co,
                    min_val=0.1,
                    max_val=3.0
                )
            
            elif choice == 'P':
                preview_std = prompt_float(
                    "Enter std_co value to preview",
                    default=std_co,
                    min_val=0.1,
                    max_val=3.0
                )
                
                # Preview without changing state
                df_preview = self.filter_hours_by_alignment(df_raw, non_anomalous_dates, preview_std)
                preview_aligned = df_preview['is_aligned'].sum()
                preview_total = len(df_preview)
                
                print_info(f"Preview with std_co={preview_std}: "
                          f"{preview_aligned:,} aligned ({preview_aligned/preview_total*100:.1f}%)")
    
    def save_results(self,
                     df_cleaned: pd.DataFrame,
                     plant_name: str,
                     std_co: float) -> str:
        """
        Save cleaned data to CSV
        
        Args:
            df_cleaned: Cleaned DataFrame
            plant_name: Plant name
            std_co: STD coefficient used
        
        Returns:
            Output file path
        """
        safe_name = self.normalize_plant_name(plant_name, to_db=True)
        filename = f"{safe_name}_filtered_data_Plant_with_Hours_with_{std_co}.csv"
        output_path = self.plant_output_dir / filename
        
        df_cleaned.to_csv(output_path, index=False)
        
        return str(output_path)
    
    def log_preprocessing_run(self,
                              plant_name: str,
                              df_raw: pd.DataFrame,
                              df_grouped: pd.DataFrame,
                              df_cleaned: pd.DataFrame,
                              std_co: float,
                              start_date: str,
                              end_date: str,
                              processing_time: float) -> Dict[str, Any]:
        """
        Create comprehensive log entry and append to tracking CSV
        
        Args:
            plant_name: Plant name
            df_raw: Raw DataFrame
            df_grouped: Daily grouped DataFrame
            df_cleaned: Final cleaned DataFrame
            std_co: STD coefficient used
            start_date: Start date
            end_date: End date
            processing_time: Processing time in seconds
        
        Returns:
            Log entry dictionary
        """
        # Calculate stats
        raw_rows = len(df_raw)
        valid_days = len(df_grouped)
        gmm_anomalous = self.current_state.get('gmm_params', {}).get('gmm_anomalous', 0)
        final_anomalous = df_grouped['anomaly'].sum()
        final_normal = valid_days - final_anomalous
        cleaned_rows = len(df_cleaned)
        
        # Get plant info from raw data
        capacity_kw = df_raw['Plant Capacity'].iloc[0] if 'Plant Capacity' in df_raw.columns else 0
        city = df_raw['City'].iloc[0] if 'City' in df_raw.columns else ''
        province = df_raw['Province'].iloc[0] if 'Province' in df_raw.columns else ''
        
        # Build log entry
        log_entry = {
            # Session info
            'run_id': str(uuid.uuid4())[:8],
            'run_timestamp': datetime.now().isoformat(),
            
            # Input info
            'plant_name': plant_name,
            'date_start': start_date,
            'date_end': end_date,
            'raw_rows_fetched': raw_rows,
            
            # Plant info
            'capacity_kw': capacity_kw,
            'city': city,
            'province': province,
            
            # Day-level stats
            'valid_days': valid_days,
            'gmm_anomalous_days': final_anomalous - len(self.manual_additions) + len(self.manual_removals),
            'manual_added': len(self.manual_additions),
            'manual_removed': len(self.manual_removals),
            'final_anomalous_days': final_anomalous,
            'final_normal_days': final_normal,
            
            # GMM parameters
            'gmm_n_components': self.current_state.get('gmm_params', {}).get('n_components', 2),
            'gmm_covariance_type': self.current_state.get('gmm_params', {}).get('covariance_type', 'full'),
            'gmm_relaxation_offset': self.current_state.get('gmm_params', {}).get('relaxation_offset', 1.0),
            'gmm_bic_score': self.current_state.get('gmm_params', {}).get('bic_score', 0),
            
            # Hour-level stats
            'std_co_used': std_co,
            'alignment_threshold': self.current_state.get('alignment_threshold', 0),
            'final_rows_cleaned': cleaned_rows,
            
            # Output info
            'processing_time_seconds': round(processing_time, 2),
            
            # Manual adjustments
            'dates_manually_added': '|'.join(self.manual_additions),
            'dates_manually_removed': '|'.join(self.manual_removals),
        }
        
        # Append to CSV
        log_path = self.tracking_dir / "preprocessing_log.csv"
        df_log = pd.DataFrame([log_entry])
        
        if log_path.exists():
            df_log.to_csv(log_path, mode='a', header=False, index=False)
        else:
            df_log.to_csv(log_path, index=False)
        
        return log_entry
    
    def preprocess_plant(self,
                         plant_name: str,
                         start_date: str,
                         end_date: str,
                         n_trials: int = 50) -> Dict[str, Any]:
        """
        Main preprocessing function for a single plant
        
        Args:
            plant_name: Plant name
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            n_trials: Number of Optuna trials for GMM
        
        Returns:
            Dictionary with results and statistics
        """
        start_time = datetime.now()
        self.current_state = {}
        self.manual_additions = []
        self.manual_removals = []
        
        # STEP 3: Data Fetch
        print_step(3, 7, "Data Fetch")
        df_raw = self.fetch_plant_data(plant_name, start_date, end_date)
        
        if len(df_raw) == 0:
            print_error("No data fetched. Aborting.")
            return {'success': False, 'error': 'No data fetched'}
        
        print_success("Data fetched successfully!")
        
        # Show raw data summary
        capacity = df_raw['Plant Capacity'].iloc[0] if 'Plant Capacity' in df_raw.columns else 0
        city = df_raw['City'].iloc[0] if 'City' in df_raw.columns else 'Unknown'
        province = df_raw['Province'].iloc[0] if 'Province' in df_raw.columns else 'Unknown'
        
        print_box("RAW DATA SUMMARY", {
            'Plant Name': plant_name,
            'Capacity (kW)': f"{capacity:,.2f}",
            'Location': f"{city}, {province}",
            'Date Range': f"{start_date} → {end_date}",
            'Raw Records': f"{len(df_raw):,} hourly rows",
            'Unique Days': df_raw['timestamp'].nunique() if 'timestamp' in df_raw.columns else 'N/A'
        }, emoji="📥")
        
        # STEP 4: Performance Ratio Calculation
        print_step(4, 7, "Performance Ratio Calculation")
        df_raw, df_grouped = self.transform_and_compute_pr(df_raw)
        
        print_success("Daily aggregation complete!")
        
        # Show PR stats
        pr_stats = df_grouped['performance_ratio'].describe()
        print_box("DAILY PERFORMANCE RATIO STATS", {
            'Valid Days': f"{len(df_grouped):,}",
            'PR Mean': f"{pr_stats['mean']:.4f}",
            'PR Std Dev': f"{pr_stats['std']:.4f}",
            'PR Min': f"{pr_stats['min']:.4f}",
            'PR Max': f"{pr_stats['max']:.4f}",
            'Days with PR < 0.5': f"{(df_grouped['performance_ratio'] < 0.5).sum()}",
            'Days with PR > 1.0': f"{(df_grouped['performance_ratio'] > 1.0).sum()}"
        }, emoji="📊")
        
        # STEP 5: GMM Anomaly Detection
        print_step(5, 7, "GMM Anomaly Detection")
        df_grouped = self.detect_anomalies_gmm(df_grouped, n_trials=n_trials)
        
        print_success("GMM training complete!")
        
        # Show GMM results
        gmm_params = self.current_state.get('gmm_params', {})
        print_box("GMM RESULTS", {
            'Best Parameters': f"n={gmm_params.get('n_components', 2)}, "
                              f"cov={gmm_params.get('covariance_type', 'full')}",
            'BIC Score': f"{gmm_params.get('bic_score', 0):.2f}",
            'Relaxation Offset': f"{gmm_params.get('relaxation_offset', 1.0):.4f}",
            'Threshold': f"{gmm_params.get('threshold', 0):.4f}"
        }, emoji="🧠")
        
        # Interactive day review
        df_grouped = self.interactive_day_review(df_grouped, plant_name)
        
        # STEP 6: Hour-Level Alignment Filter
        print_step(6, 7, "Hour-Level Alignment Filter")
        
        # Get non-anomalous dates
        non_anomalous_dates = set(df_grouped[~df_grouped['anomaly']]['date'])
        
        print_progress(f"Filtering to {len(non_anomalous_dates)} non-anomalous days...")
        
        # Initial filtering
        df_filtered = self.filter_hours_by_alignment(df_raw, non_anomalous_dates, std_co=0.9)
        
        # Interactive hour review
        df_cleaned, std_co = self.interactive_hour_review(
            df_filtered, df_raw, non_anomalous_dates, plant_name
        )
        
        # STEP 7: Save & Export
        print_step(7, 7, "Save & Export")
        
        print_progress("Saving cleaned data...")
        output_path = self.save_results(df_cleaned, plant_name, std_co)
        print_success(f"Saved to: {output_path}")
        
        print_progress("Updating tracking log...")
        processing_time = (datetime.now() - start_time).total_seconds()
        log_entry = self.log_preprocessing_run(
            plant_name, df_raw, df_grouped, df_cleaned,
            std_co, start_date, end_date, processing_time
        )
        print_success("Tracking log updated!")
        
        # Show output files
        print_output_files([
            {
                'name': Path(output_path).name,
                'path': str(Path(output_path).parent),
                'size': f"{Path(output_path).stat().st_size / 1024:.1f} KB"
            },
            {
                'name': 'preprocessing_log.csv',
                'path': str(self.tracking_dir)
            }
        ])
        
        # Final summary
        final_stats = {
            'plant_name': plant_name,
            'date_range': f"{start_date} → {end_date}",
            'raw_rows': len(df_raw),
            'cleaned_rows': len(df_cleaned),
            'retention_pct': len(df_cleaned) / len(df_raw) * 100 if len(df_raw) > 0 else 0,
            'valid_days': len(df_grouped),
            'normal_days': len(df_grouped) - df_grouped['anomaly'].sum(),
            'day_retention_pct': (len(df_grouped) - df_grouped['anomaly'].sum()) / len(df_grouped) * 100 
                                 if len(df_grouped) > 0 else 0,
            'anomalous_days': df_grouped['anomaly'].sum(),
            'gmm_anomalous': df_grouped['anomaly'].sum() - len(self.manual_additions) + len(self.manual_removals),
            'manual_added': len(self.manual_additions),
            'manual_removed': len(self.manual_removals),
            'std_co': std_co,
            'processing_time': processing_time
        }
        
        print_final_summary(final_stats)
        
        return {
            'success': True,
            'df_cleaned': df_cleaned,
            'df_grouped': df_grouped,
            'std_co': std_co,
            'stats': final_stats,
            'output_path': output_path,
            'log_entry': log_entry
        }
