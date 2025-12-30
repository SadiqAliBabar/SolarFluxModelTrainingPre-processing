#!/usr/bin/env python3
"""
🌞 Solar Flux: Interactive Data Preprocessing Pipeline
======================================================

An interactive CLI tool to preprocess solar plant data for model training.
Supports both Plant-level and Inverter-level preprocessing.

Usage:
    python main.py
    
Or with arguments:
    python main.py --plant CoCa_Cola_Multan --level plant
"""

import os
import sys
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import questionary
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint
from rich.markdown import Markdown

# Optional imports (will check availability)
try:
    from pymongo import MongoClient
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

console = Console()

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the preprocessing pipeline"""
    # Plant info
    plant_name: str = ""
    level: str = "plant"  # "plant" or "inverter"
    
    # MongoDB connection
    mongo_uri: str = "mongodb://admin:nexa%40Dbs@3.7.12.126:27017/"
    
    # Date range
    start_date: str = ""
    end_date: str = ""
    
    # GMM parameters
    gmm_n_components: int = 2
    gmm_covariance_type: str = "full"
    gmm_relaxation_offset: float = 1.00020
    
    # STD filtering
    std_co: float = 0.9
    
    # Manual adjustments
    manual_anomaly_dates: List[str] = field(default_factory=list)
    dates_to_remove_from_anomalies: List[str] = field(default_factory=list)
    
    # Output paths
    output_base_path: str = "./output"
    
    def get_db_name(self) -> str:
        return f"shams_{self.plant_name}"
    
    def get_plant_collection(self) -> str:
        return "HR_PL_PRD"
    
    def get_inverter_collection(self) -> str:
        return "ALL_HR_ILMP_PRD_AVAIL"


# ============================================================================
# DATA FETCHING
# ============================================================================

class DataFetcher:
    """Handles MongoDB data fetching"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.client = None
        
    def connect(self) -> bool:
        """Establish MongoDB connection"""
        if not MONGO_AVAILABLE:
            console.print("[red]❌ pymongo not installed. Run: pip install pymongo[/red]")
            return False
        try:
            self.client = MongoClient(self.config.mongo_uri, serverSelectionTimeoutMS=5000)
            self.client.server_info()  # Test connection
            return True
        except Exception as e:
            console.print(f"[red]❌ MongoDB connection failed: {e}[/red]")
            return False
    
    def get_available_plants(self) -> List[str]:
        """Get list of available plant databases"""
        if not self.client:
            return []
        try:
            dbs = self.client.list_database_names()
            plants = [db.replace("shams_", "") for db in dbs if db.startswith("shams_") and db != "shams_admin" and db != "shams_all"]
            return sorted(plants)
        except Exception as e:
            console.print(f"[yellow]⚠️ Could not list databases: {e}[/yellow]")
            return []
    
    def fetch_plant_data(self) -> pd.DataFrame:
        """Fetch plant-level hourly data from MongoDB"""
        if not self.client:
            return pd.DataFrame()
        
        db_name = self.config.get_db_name()
        collection_name = self.config.get_plant_collection()
        
        try:
            db = self.client[db_name]
            collection = db[collection_name]
            
            plant_name_query = self.config.plant_name.replace("_", " ")
            
            query = {
                "Plant": plant_name_query,
                "timestamp": {
                    "$gte": f"{self.config.start_date} 00:00:00",
                    "$lte": f"{self.config.end_date} 23:59:59"
                }
            }
            
            data = list(collection.find(query))
            
            if not data:
                return pd.DataFrame()
            
            df = pd.DataFrame(data).drop(columns=["_id"], errors="ignore")
            
            # Flatten nested dataItemMap if present
            if "dataItemMap" in df.columns:
                df = df.join(pd.json_normalize(df["dataItemMap"], sep="_"))
                df = df.drop(columns=["dataItemMap"])
            
            return df
            
        except Exception as e:
            console.print(f"[red]❌ Error fetching data: {e}[/red]")
            return pd.DataFrame()
    
    def fetch_inverter_data(self, df_cleaned: pd.DataFrame) -> pd.DataFrame:
        """Fetch inverter-level data matching cleaned plant timestamps"""
        if not self.client or df_cleaned.empty:
            return pd.DataFrame()
        
        try:
            db = self.client["shams_admin"]
            collection = db[self.config.get_inverter_collection()]
            
            # Prepare timestamps
            df_cleaned_copy = df_cleaned.copy()
            if 'timestamp' in df_cleaned_copy.columns:
                df_cleaned_copy['timestamp'] = pd.to_datetime(df_cleaned_copy['timestamp'])
            
            plant_name_query = self.config.plant_name.replace("_", " ")
            min_date = df_cleaned_copy['timestamp'].min()
            max_date = df_cleaned_copy['timestamp'].max()
            
            query = {
                "Plant": plant_name_query,
                "timestamp": {
                    "$gte": min_date.to_pydatetime(),
                    "$lte": max_date.to_pydatetime()
                }
            }
            
            projection = {
                "_id": 0,
                "Plant": 1,
                "sn": 1,
                "timestamp": 1,
                "InverterCapacity": 1,
                "InverterPower": 1,
                "radiation_intensity": 1,
            }
            
            docs = list(collection.find(query, projection))
            
            if not docs:
                return pd.DataFrame()
            
            df_inverter = pd.DataFrame(docs)
            df_inverter['timestamp'] = pd.to_datetime(df_inverter['timestamp'])
            
            # Filter to match cleaned timestamps
            valid_timestamps = set(df_cleaned_copy['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S'))
            df_inverter['ts_str'] = df_inverter['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
            df_filtered = df_inverter[df_inverter['ts_str'].isin(valid_timestamps)].drop(columns=['ts_str'])
            
            return df_filtered
            
        except Exception as e:
            console.print(f"[red]❌ Error fetching inverter data: {e}[/red]")
            return pd.DataFrame()


# ============================================================================
# ANOMALY DETECTION
# ============================================================================

class AnomalyDetector:
    """GMM-based anomaly detection for daily performance ratios"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.df_grouped = None
        self.gmm = None
        self.scaler = None
        
    def prepare_daily_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate hourly data to daily and calculate performance ratio"""
        df = df.copy()
        
        # Ensure timestamp is datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['date'] = df['timestamp'].dt.date
        
        # Filter valid records
        df_valid = df[
            (df['radiation_intensity'] > 0) &
            (df['inverter_power'] > 0) &
            (df['Plant Capacity'] > 0)
        ].copy()
        
        if df_valid.empty:
            return pd.DataFrame()
        
        # Aggregate to daily
        df_grouped = df_valid.groupby('date').agg(
            total_inverter_power=('inverter_power', 'sum'),
            total_radiation_intensity=('radiation_intensity', 'sum'),
            plant_capacity_kw=('Plant Capacity', 'first')
        ).reset_index()
        
        # Convert Wh to kWh
        df_grouped['total_inverter_power'] /= 1000
        
        # Calculate performance ratio
        df_grouped['performance_ratio'] = np.where(
            df_grouped['total_radiation_intensity'] > 0,
            df_grouped['total_inverter_power'] / 
                (df_grouped['total_radiation_intensity'] * df_grouped['plant_capacity_kw']),
            np.nan
        )
        
        df_grouped = df_grouped.dropna(subset=['performance_ratio'])
        self.df_grouped = df_grouped
        
        return df_grouped
    
    def fit_gmm(self, use_optuna: bool = True) -> pd.DataFrame:
        """Fit GMM model and flag anomalies"""
        if self.df_grouped is None or self.df_grouped.empty:
            return pd.DataFrame()
        
        if not SKLEARN_AVAILABLE:
            console.print("[red]❌ scikit-learn not installed[/red]")
            return self.df_grouped
        
        X = self.df_grouped[['performance_ratio']].values
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Optuna optimization (optional)
        if use_optuna and OPTUNA_AVAILABLE:
            def objective(trial):
                n_components = trial.suggest_int("n_components", 2, 2)
                covariance_type = trial.suggest_categorical(
                    "covariance_type", ["full", "tied", "diag", "spherical"]
                )
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=covariance_type,
                    random_state=42
                )
                gmm.fit(X_scaled)
                return gmm.bic(X_scaled)
            
            study = optuna.create_study(direction="minimize")
            study.optimize(objective, n_trials=30, show_progress_bar=False)
            best_params = study.best_params
        else:
            best_params = {
                "n_components": self.config.gmm_n_components,
                "covariance_type": self.config.gmm_covariance_type
            }
        
        # Fit final GMM
        self.gmm = GaussianMixture(
            n_components=best_params["n_components"],
            covariance_type=best_params["covariance_type"],
            random_state=42
        )
        self.gmm.fit(X_scaled)
        
        # Calculate log-likelihood
        log_likelihood = self.gmm.score_samples(X_scaled)
        
        # Determine threshold
        threshold = np.median(log_likelihood)
        adjusted_threshold = threshold - self.config.gmm_relaxation_offset
        
        # Flag anomalies
        self.df_grouped['log_likelihood'] = log_likelihood
        self.df_grouped['anomaly'] = log_likelihood < adjusted_threshold
        
        return self.df_grouped
    
    def add_manual_anomalies(self, dates: List[str]):
        """Add dates to anomaly list"""
        if self.df_grouped is None:
            return
        
        for date_str in dates:
            try:
                date = pd.to_datetime(date_str).date()
                mask = self.df_grouped['date'] == date
                self.df_grouped.loc[mask, 'anomaly'] = True
            except:
                pass
    
    def remove_from_anomalies(self, dates: List[str]):
        """Remove dates from anomaly list"""
        if self.df_grouped is None:
            return
        
        for date_str in dates:
            try:
                date = pd.to_datetime(date_str).date()
                mask = self.df_grouped['date'] == date
                self.df_grouped.loc[mask, 'anomaly'] = False
            except:
                pass
    
    def get_anomaly_stats(self) -> Dict:
        """Get statistics about anomalies"""
        if self.df_grouped is None:
            return {}
        
        total = len(self.df_grouped)
        anomalous = self.df_grouped['anomaly'].sum()
        normal = total - anomalous
        
        return {
            "total_days": total,
            "anomalous_days": int(anomalous),
            "normal_days": int(normal),
            "anomaly_rate": float(anomalous / total) if total > 0 else 0
        }
    
    def get_anomaly_dates(self) -> List[str]:
        """Get list of anomalous dates"""
        if self.df_grouped is None:
            return []
        
        return self.df_grouped[self.df_grouped['anomaly']]['date'].astype(str).tolist()


# ============================================================================
# HOUR-LEVEL FILTERING
# ============================================================================

class HourFilter:
    """STD-based hour-level filtering for radiation-power alignment"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.df_filtered = None
        
    def filter_hours(self, df: pd.DataFrame, non_anomalous_dates: set) -> pd.DataFrame:
        """Apply hour-level filtering based on radiation-power alignment"""
        df = df.copy()
        
        # Filter to non-anomalous days
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['date'] = df['timestamp'].dt.date
        df = df[df['date'].isin(non_anomalous_dates)]
        
        # Filter valid records
        df = df[
            (df['radiation_intensity'] > 0) &
            (df['inverter_power'] > 0) &
            (df['Plant Capacity'] > 0)
        ].copy()
        
        if df.empty:
            return pd.DataFrame()
        
        # Normalize radiation and power
        df['radiation_norm'] = (
            (df['radiation_intensity'] - df['radiation_intensity'].min()) /
            (df['radiation_intensity'].max() - df['radiation_intensity'].min())
        )
        df['power_norm'] = (
            (df['inverter_power'] - df['inverter_power'].min()) /
            (df['inverter_power'].max() - df['inverter_power'].min())
        )
        
        # Calculate alignment difference
        df['diff'] = (df['radiation_norm'] - df['power_norm']).abs()
        
        # Apply threshold
        threshold = df['diff'].mean() + self.config.std_co * df['diff'].std()
        df['is_aligned'] = df['diff'] <= threshold
        
        self.df_filtered = df
        
        return df
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """Get only aligned hours"""
        if self.df_filtered is None:
            return pd.DataFrame()
        
        return self.df_filtered[self.df_filtered['is_aligned']].copy()
    
    def get_filter_stats(self) -> Dict:
        """Get statistics about hour filtering"""
        if self.df_filtered is None:
            return {}
        
        total = len(self.df_filtered)
        aligned = self.df_filtered['is_aligned'].sum()
        removed = total - aligned
        
        return {
            "total_hours": total,
            "aligned_hours": int(aligned),
            "removed_hours": int(removed),
            "alignment_rate": float(aligned / total) if total > 0 else 0
        }


# ============================================================================
# VISUALIZATION
# ============================================================================

class Visualizer:
    """Plotly-based visualization for interactive review"""
    
    @staticmethod
    def plot_anomalies(df_grouped: pd.DataFrame, plant_name: str) -> Optional[go.Figure]:
        """Create anomaly detection plot"""
        if not PLOTLY_AVAILABLE or df_grouped.empty:
            return None
        
        fig = go.Figure()
        
        # Normal days
        normal = df_grouped[~df_grouped['anomaly']]
        fig.add_trace(go.Scatter(
            x=normal['date'].astype(str),
            y=normal['performance_ratio'],
            mode='markers',
            name='Normal Days',
            marker=dict(color='#00CC96', size=8)
        ))
        
        # Anomalous days
        anomalous = df_grouped[df_grouped['anomaly']]
        fig.add_trace(go.Scatter(
            x=anomalous['date'].astype(str),
            y=anomalous['performance_ratio'],
            mode='markers',
            name='Anomalous Days',
            marker=dict(color='#EF553B', size=10, symbol='x')
        ))
        
        fig.update_layout(
            title=f"📊 Performance Ratio by Day - {plant_name}",
            xaxis_title="Date",
            yaxis_title="Performance Ratio (NS)",
            template="plotly_dark",
            height=600
        )
        
        return fig
    
    @staticmethod
    def plot_hour_alignment(df_filtered: pd.DataFrame, std_co: float, plant_name: str) -> Optional[go.Figure]:
        """Create hour alignment plot for a sample of days"""
        if not PLOTLY_AVAILABLE or df_filtered.empty:
            return None
        
        # Get sample of days
        unique_days = df_filtered['date'].unique()[:10]
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set2
        
        for i, day in enumerate(unique_days):
            day_df = df_filtered[df_filtered['date'] == day]
            color = colors[i % len(colors)]
            
            # Radiation
            fig.add_trace(go.Scatter(
                x=day_df['timestamp'],
                y=day_df['radiation_norm'],
                name=f'{day} - Radiation',
                line=dict(color=color),
                opacity=0.7
            ))
            
            # Power
            fig.add_trace(go.Scatter(
                x=day_df['timestamp'],
                y=day_df['power_norm'],
                name=f'{day} - Power',
                line=dict(color=color, dash='dash'),
                opacity=0.7
            ))
        
        fig.update_layout(
            title=f"📈 Radiation vs Power Alignment (std_co={std_co}) - {plant_name}",
            xaxis_title="Time",
            yaxis_title="Normalized Value",
            template="plotly_dark",
            height=600
        )
        
        return fig
    
    @staticmethod
    def show_plot(fig: go.Figure, filename: str = "temp_plot.html"):
        """Save and open plot in browser"""
        if fig is None:
            console.print("[yellow]⚠️ No plot to display[/yellow]")
            return
        
        filepath = Path(filename)
        fig.write_html(str(filepath))
        
        # Try to open in browser
        import webbrowser
        webbrowser.open(f'file://{filepath.absolute()}')
        
        console.print(f"[green]📊 Plot saved to: {filepath.absolute()}[/green]")


# ============================================================================
# INTERACTIVE LOOPS
# ============================================================================

class InteractiveLoop:
    """Manages interactive review loops"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.visualizer = Visualizer()
    
    def day_review_loop(self, detector: AnomalyDetector) -> bool:
        """Interactive loop for reviewing day-level anomalies"""
        
        while True:
            # Show current stats
            stats = detector.get_anomaly_stats()
            
            table = Table(title="📅 Day-Level Anomaly Summary")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            
            table.add_row("Total Days", str(stats.get("total_days", 0)))
            table.add_row("Anomalous Days", f"[red]{stats.get('anomalous_days', 0)}[/red]")
            table.add_row("Normal Days", f"[green]{stats.get('normal_days', 0)}[/green]")
            table.add_row("Anomaly Rate", f"{stats.get('anomaly_rate', 0):.1%}")
            
            console.print(table)
            
            # Show options
            action = questionary.select(
                "What would you like to do?",
                choices=[
                    "✅ Accept current anomaly detection",
                    "📊 View anomaly plot",
                    "➕ Add dates to anomalies",
                    "➖ Remove dates from anomalies",
                    "📋 View anomalous dates list",
                    "🔄 Re-run GMM with different relaxation",
                    "❌ Cancel and exit"
                ]
            ).ask()
            
            if action is None or "Cancel" in action:
                return False
            
            if "Accept" in action:
                console.print("[green]✅ Day-level filtering accepted![/green]")
                return True
            
            elif "View anomaly plot" in action:
                fig = self.visualizer.plot_anomalies(
                    detector.df_grouped, 
                    self.config.plant_name
                )
                self.visualizer.show_plot(fig, "anomaly_plot.html")
            
            elif "Add dates" in action:
                dates_str = questionary.text(
                    "Enter dates to ADD as anomalies (comma-separated, YYYY-MM-DD):"
                ).ask()
                if dates_str:
                    dates = [d.strip() for d in dates_str.split(",")]
                    detector.add_manual_anomalies(dates)
                    console.print(f"[green]✅ Added {len(dates)} dates to anomalies[/green]")
            
            elif "Remove dates" in action:
                dates_str = questionary.text(
                    "Enter dates to REMOVE from anomalies (comma-separated, YYYY-MM-DD):"
                ).ask()
                if dates_str:
                    dates = [d.strip() for d in dates_str.split(",")]
                    detector.remove_from_anomalies(dates)
                    console.print(f"[green]✅ Removed {len(dates)} dates from anomalies[/green]")
            
            elif "View anomalous dates" in action:
                dates = detector.get_anomaly_dates()
                console.print(Panel(
                    "\n".join(dates[:50]) + ("\n..." if len(dates) > 50 else ""),
                    title=f"Anomalous Dates ({len(dates)} total)"
                ))
            
            elif "Re-run GMM" in action:
                new_offset = questionary.text(
                    f"Enter new relaxation offset (current: {self.config.gmm_relaxation_offset}):",
                    default=str(self.config.gmm_relaxation_offset)
                ).ask()
                try:
                    self.config.gmm_relaxation_offset = float(new_offset)
                    with console.status("[bold green]Re-running GMM..."):
                        detector.fit_gmm(use_optuna=False)
                    console.print("[green]✅ GMM re-run complete![/green]")
                except ValueError:
                    console.print("[red]Invalid value[/red]")
    
    def hour_review_loop(self, hour_filter: HourFilter, df_raw: pd.DataFrame, 
                         non_anomalous_dates: set) -> float:
        """Interactive loop for reviewing hour-level filtering"""
        
        while True:
            # Apply current filter
            with console.status("[bold green]Applying hour filter..."):
                hour_filter.filter_hours(df_raw, non_anomalous_dates)
            
            # Show stats
            stats = hour_filter.get_filter_stats()
            
            table = Table(title=f"⏰ Hour-Level Filter (std_co = {self.config.std_co})")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")
            
            table.add_row("Total Hours", str(stats.get("total_hours", 0)))
            table.add_row("Aligned Hours", f"[green]{stats.get('aligned_hours', 0)}[/green]")
            table.add_row("Removed Hours", f"[red]{stats.get('removed_hours', 0)}[/red]")
            table.add_row("Alignment Rate", f"{stats.get('alignment_rate', 0):.1%}")
            
            console.print(table)
            
            # Show options
            action = questionary.select(
                "What would you like to do?",
                choices=[
                    f"✅ Accept current std_co = {self.config.std_co}",
                    "📊 View alignment plot",
                    "➕ Increase std_co (+0.1) - less strict",
                    "➖ Decrease std_co (-0.1) - more strict",
                    "🔢 Enter custom std_co value",
                    "❌ Cancel and exit"
                ]
            ).ask()
            
            if action is None or "Cancel" in action:
                return -1
            
            if "Accept" in action:
                console.print(f"[green]✅ Hour-level filtering accepted (std_co = {self.config.std_co})[/green]")
                return self.config.std_co
            
            elif "View alignment plot" in action:
                fig = self.visualizer.plot_hour_alignment(
                    hour_filter.df_filtered,
                    self.config.std_co,
                    self.config.plant_name
                )
                self.visualizer.show_plot(fig, "hour_alignment_plot.html")
            
            elif "Increase" in action:
                self.config.std_co = min(2.0, self.config.std_co + 0.1)
                console.print(f"[cyan]std_co updated to {self.config.std_co}[/cyan]")
            
            elif "Decrease" in action:
                self.config.std_co = max(0.3, self.config.std_co - 0.1)
                console.print(f"[cyan]std_co updated to {self.config.std_co}[/cyan]")
            
            elif "custom" in action:
                new_std = questionary.text(
                    "Enter custom std_co value (0.3 - 2.0):",
                    default=str(self.config.std_co)
                ).ask()
                try:
                    val = float(new_std)
                    if 0.3 <= val <= 2.0:
                        self.config.std_co = val
                        console.print(f"[cyan]std_co updated to {self.config.std_co}[/cyan]")
                    else:
                        console.print("[red]Value must be between 0.3 and 2.0[/red]")
                except ValueError:
                    console.print("[red]Invalid value[/red]")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

class SolarPreprocessingPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self):
        self.config = PipelineConfig()
        self.fetcher = None
        self.detector = None
        self.hour_filter = None
        self.df_raw = None
        self.df_cleaned = None
        
    def show_header(self):
        """Display welcome header"""
        console.print(Panel.fit(
            "[bold cyan]🌞 Solar Flux: Data Preprocessing Pipeline[/bold cyan]\n\n"
            "Interactive tool for preprocessing solar plant data\n"
            "for model training at plant or inverter level.",
            border_style="cyan"
        ))
    
    def select_level(self) -> str:
        """Select preprocessing level"""
        level = questionary.select(
            "Select preprocessing level:",
            choices=[
                "🏭 Plant Level - Full preprocessing from raw data",
                "🔌 Inverter Level - Use existing cleaned plant data"
            ]
        ).ask()
        
        if level is None:
            return ""
        
        return "plant" if "Plant" in level else "inverter"
    
    def select_plant(self) -> str:
        """Select plant from available options"""
        # First try to get from MongoDB
        console.print("\n[cyan]Connecting to MongoDB...[/cyan]")
        self.fetcher = DataFetcher(self.config)
        
        if self.fetcher.connect():
            plants = self.fetcher.get_available_plants()
            if plants:
                plant = questionary.select(
                    "Select plant:",
                    choices=plants
                ).ask()
                return plant if plant else ""
        
        # Fallback to manual entry
        plant = questionary.text(
            "Enter plant name (with underscores, e.g., CoCa_Cola_Multan):"
        ).ask()
        
        return plant if plant else ""
    
    def get_date_range(self):
        """Get date range for data fetching"""
        # Default to last 9 months
        default_end = datetime.now().strftime("%Y-%m-%d")
        default_start = (datetime.now() - timedelta(days=270)).strftime("%Y-%m-%d")
        
        start = questionary.text(
            "Enter start date (YYYY-MM-DD):",
            default=default_start
        ).ask()
        
        end = questionary.text(
            "Enter end date (YYYY-MM-DD):",
            default=default_end
        ).ask()
        
        self.config.start_date = start
        self.config.end_date = end
    
    def run_plant_level(self) -> bool:
        """Run plant-level preprocessing"""
        
        # Step 1: Fetch data
        console.print("\n[bold cyan]📡 Step 1: Fetching data from MongoDB...[/bold cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Fetching plant data...", total=None)
            self.df_raw = self.fetcher.fetch_plant_data()
            progress.update(task, completed=True)
        
        if self.df_raw.empty:
            console.print("[red]❌ No data fetched. Check plant name and date range.[/red]")
            return False
        
        console.print(f"[green]✅ Fetched {len(self.df_raw)} records[/green]")
        
        # Step 2: GMM Anomaly Detection
        console.print("\n[bold cyan]🔬 Step 2: Running GMM Anomaly Detection...[/bold cyan]")
        
        self.detector = AnomalyDetector(self.config)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Preparing daily data...", total=None)
            self.detector.prepare_daily_data(self.df_raw)
            progress.update(task, description="Running GMM...")
            self.detector.fit_gmm(use_optuna=OPTUNA_AVAILABLE)
            progress.update(task, completed=True)
        
        console.print("[green]✅ GMM anomaly detection complete[/green]")
        
        # Step 3: Interactive Day Review
        console.print("\n[bold cyan]📅 Step 3: Day-Level Review[/bold cyan]")
        
        loop = InteractiveLoop(self.config)
        if not loop.day_review_loop(self.detector):
            console.print("[yellow]⚠️ Day-level review cancelled[/yellow]")
            return False
        
        # Step 4: Hour-Level Filtering
        console.print("\n[bold cyan]⏰ Step 4: Hour-Level Filtering[/bold cyan]")
        
        non_anomalous_dates = set(
            self.detector.df_grouped[~self.detector.df_grouped['anomaly']]['date'].unique()
        )
        
        self.hour_filter = HourFilter(self.config)
        
        final_std = loop.hour_review_loop(self.hour_filter, self.df_raw, non_anomalous_dates)
        
        if final_std < 0:
            console.print("[yellow]⚠️ Hour-level filtering cancelled[/yellow]")
            return False
        
        # Get cleaned data
        self.df_cleaned = self.hour_filter.get_cleaned_data()
        
        # Step 5: Save outputs
        console.print("\n[bold cyan]💾 Step 5: Saving outputs...[/bold cyan]")
        
        return self.save_plant_outputs()
    
    def run_inverter_level(self) -> bool:
        """Run inverter-level preprocessing"""
        
        # Step 1: Load cleaned plant data
        console.print("\n[bold cyan]📂 Step 1: Load cleaned plant data[/bold cyan]")
        
        # Ask for file path or use default pattern
        use_default = questionary.confirm(
            "Look for cleaned plant data in ./output directory?"
        ).ask()
        
        if use_default:
            pattern = f"./output/{self.config.plant_name}_filtered_plant_*.csv"
            import glob
            files = glob.glob(pattern)
            
            if not files:
                console.print(f"[red]❌ No files matching pattern: {pattern}[/red]")
                return False
            
            if len(files) == 1:
                filepath = files[0]
            else:
                filepath = questionary.select(
                    "Select cleaned plant data file:",
                    choices=files
                ).ask()
        else:
            filepath = questionary.text(
                "Enter path to cleaned plant data CSV:"
            ).ask()
        
        if not filepath or not os.path.exists(filepath):
            console.print("[red]❌ File not found[/red]")
            return False
        
        self.df_cleaned = pd.read_csv(filepath)
        console.print(f"[green]✅ Loaded {len(self.df_cleaned)} records from {filepath}[/green]")
        
        # Step 2: Fetch inverter data
        console.print("\n[bold cyan]📡 Step 2: Fetching inverter data...[/bold cyan]")
        
        if not self.fetcher:
            self.fetcher = DataFetcher(self.config)
            if not self.fetcher.connect():
                return False
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Fetching inverter data...", total=None)
            df_inverter = self.fetcher.fetch_inverter_data(self.df_cleaned)
            progress.update(task, completed=True)
        
        if df_inverter.empty:
            console.print("[red]❌ No inverter data fetched[/red]")
            return False
        
        console.print(f"[green]✅ Fetched {len(df_inverter)} inverter records[/green]")
        
        # Show summary
        unique_inverters = df_inverter['sn'].nunique() if 'sn' in df_inverter.columns else 0
        console.print(f"[cyan]   🔌 Unique inverters: {unique_inverters}[/cyan]")
        
        # Step 3: Save
        return self.save_inverter_outputs(df_inverter)
    
    def save_plant_outputs(self) -> bool:
        """Save plant-level outputs"""
        output_dir = Path(self.config.output_base_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save cleaned data
        filename = f"{self.config.plant_name}_filtered_plant_{self.config.std_co}.csv"
        filepath = output_dir / filename
        self.df_cleaned.to_csv(filepath, index=False)
        console.print(f"[green]✅ Saved: {filepath}[/green]")
        
        # Save GMM results
        gmm_filename = f"{self.config.plant_name}_gmm_results.csv"
        gmm_filepath = output_dir / gmm_filename
        self.detector.df_grouped.to_csv(gmm_filepath, index=False)
        console.print(f"[green]✅ Saved: {gmm_filepath}[/green]")
        
        # Update tracking
        self.update_tracking()
        
        return True
    
    def save_inverter_outputs(self, df_inverter: pd.DataFrame) -> bool:
        """Save inverter-level outputs"""
        output_dir = Path(self.config.output_base_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{self.config.plant_name}_filtered_inverter.csv"
        filepath = output_dir / filename
        df_inverter.to_csv(filepath, index=False)
        console.print(f"[green]✅ Saved: {filepath}[/green]")
        
        return True
    
    def update_tracking(self):
        """Update tracking CSV with run statistics"""
        output_dir = Path(self.config.output_base_path)
        tracking_path = output_dir / "row_tracking.csv"
        
        # Prepare tracking row
        stats = self.detector.get_anomaly_stats()
        hour_stats = self.hour_filter.get_filter_stats()
        
        row = {
            "plant_name": self.config.plant_name,
            "processed_at": datetime.now().isoformat(),
            "start_date": self.config.start_date,
            "end_date": self.config.end_date,
            "raw_rows": len(self.df_raw),
            "valid_days": stats.get("total_days", 0),
            "anomalous_days": stats.get("anomalous_days", 0),
            "normal_days": stats.get("normal_days", 0),
            "std_co": self.config.std_co,
            "total_hours": hour_stats.get("total_hours", 0),
            "aligned_hours": hour_stats.get("aligned_hours", 0),
            "final_rows": len(self.df_cleaned),
        }
        
        # Load or create tracking df
        if tracking_path.exists():
            df_tracking = pd.read_csv(tracking_path)
            df_tracking = df_tracking[df_tracking["plant_name"] != self.config.plant_name]
        else:
            df_tracking = pd.DataFrame()
        
        df_tracking = pd.concat([df_tracking, pd.DataFrame([row])], ignore_index=True)
        df_tracking.to_csv(tracking_path, index=False)
        
        console.print(f"[green]✅ Updated tracking: {tracking_path}[/green]")
    
    def run(self):
        """Main entry point"""
        self.show_header()
        
        # Step 1: Select level
        level = self.select_level()
        if not level:
            console.print("[yellow]Cancelled.[/yellow]")
            return
        
        self.config.level = level
        
        # Step 2: Select plant
        plant = self.select_plant()
        if not plant:
            console.print("[yellow]Cancelled.[/yellow]")
            return
        
        self.config.plant_name = plant
        
        # Step 3: Level-specific processing
        if level == "plant":
            # Get date range for plant level
            self.get_date_range()
            success = self.run_plant_level()
        else:
            success = self.run_inverter_level()
        
        # Final summary
        if success:
            console.print(Panel.fit(
                "[bold green]🎉 Pipeline Complete![/bold green]\n\n"
                f"Plant: {self.config.plant_name}\n"
                f"Level: {self.config.level}\n"
                f"Output: {self.config.output_base_path}",
                border_style="green"
            ))
        else:
            console.print("[red]❌ Pipeline failed or was cancelled.[/red]")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    pipeline = SolarPreprocessingPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
