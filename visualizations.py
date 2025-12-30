# -*- coding: utf-8 -*-
"""
Visualization Module for Solar Data Preprocessing Pipeline
Plotly-based interactive charts for anomaly detection and hour alignment review
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, List
import webbrowser
import tempfile
import os


class PreprocessingVisualizer:
    """Generate interactive Plotly visualizations for preprocessing review"""
    
    def __init__(self, theme: str = 'dark'):
        """
        Initialize visualizer
        
        Args:
            theme: 'dark' or 'light'
        """
        self.theme = theme
        self.template = 'plotly_dark' if theme == 'dark' else 'plotly_white'
        self.bg_color = 'black' if theme == 'dark' else 'white'
        self.font_color = 'white' if theme == 'dark' else 'black'
    
    def plot_performance_ratio_distribution(self, 
                                            df_grouped: pd.DataFrame,
                                            plant_name: str) -> go.Figure:
        """
        Plot histogram of daily performance ratios
        
        Args:
            df_grouped: DataFrame with 'date' and 'performance_ratio' columns
            plant_name: Name of the plant
        
        Returns:
            Plotly Figure object
        """
        fig = px.histogram(
            df_grouped,
            x='performance_ratio',
            nbins=40,
            title=f"📊 {plant_name} - Daily Performance Ratio Distribution",
            color_discrete_sequence=['#c9a0dc']
        )
        
        # Add median line
        median_pr = df_grouped['performance_ratio'].median()
        fig.add_vline(
            x=median_pr,
            line_dash="dash",
            line_color="yellow",
            annotation_text=f"Median: {median_pr:.3f}"
        )
        
        fig.update_layout(
            template=self.template,
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            font_color=self.font_color,
            xaxis_title="Performance Ratio (NS)",
            yaxis_title="Count",
            height=500
        )
        
        return fig
    
    def plot_anomalies(self,
                       df_grouped: pd.DataFrame,
                       plant_name: str) -> go.Figure:
        """
        Plot daily performance ratio with anomaly highlighting
        Shows both normal and anomalous days with different colors
        
        Args:
            df_grouped: DataFrame with 'date', 'performance_ratio', 'anomaly' columns
            plant_name: Name of the plant
        
        Returns:
            Plotly Figure object
        """
        # Ensure date is string for proper x-axis
        df_plot = df_grouped.copy()
        df_plot['date'] = df_plot['date'].astype(str)
        
        # Split normal and anomalous
        normal = df_plot[~df_plot['anomaly']]
        anomalous = df_plot[df_plot['anomaly']]
        
        fig = go.Figure()
        
        # Normal days - line plot
        fig.add_trace(go.Scatter(
            x=normal['date'],
            y=normal['performance_ratio'],
            mode='lines+markers',
            name='✅ Normal Days',
            line=dict(color='#00CC96', width=2),
            marker=dict(size=6, symbol='circle'),
            hovertemplate='Date: %{x}<br>PR: %{y:.4f}<extra>Normal</extra>'
        ))
        
        # Anomalous days - scatter plot with X markers
        fig.add_trace(go.Scatter(
            x=anomalous['date'],
            y=anomalous['performance_ratio'],
            mode='markers',
            name='🚨 Anomalous Days',
            marker=dict(
                color='#EF553B',
                size=12,
                symbol='x',
                line=dict(color='white', width=1)
            ),
            hovertemplate='Date: %{x}<br>PR: %{y:.4f}<extra>ANOMALY</extra>'
        ))
        
        # Add threshold line if log_likelihood exists
        if 'log_likelihood' in df_plot.columns:
            # Add horizontal line at PR threshold (approximate)
            normal_pr = df_plot[~df_plot['anomaly']]['performance_ratio']
            threshold_pr = normal_pr.min() if len(normal_pr) > 0 else 0.5
            
            fig.add_hline(
                y=threshold_pr,
                line_dash="dash",
                line_color="orange",
                annotation_text=f"Approx. Threshold",
                annotation_position="bottom right"
            )
        
        # Count annotations
        n_normal = len(normal)
        n_anomalous = len(anomalous)
        
        fig.update_layout(
            title=dict(
                text=f"📊 {plant_name} - Daily Performance Ratio<br>"
                     f"<sub>Normal: {n_normal} days | Anomalous: {n_anomalous} days</sub>",
                font=dict(size=16)
            ),
            template=self.template,
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            font_color=self.font_color,
            xaxis_title="Date",
            yaxis_title="Performance Ratio (NS)",
            height=600,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            hovermode='x unified'
        )
        
        # Rotate x-axis labels for readability
        fig.update_xaxes(tickangle=45)
        
        return fig
    
    def plot_anomalies_detailed(self,
                                df_grouped: pd.DataFrame,
                                plant_name: str) -> go.Figure:
        """
        Plot anomalous days with power and radiation comparison
        
        Args:
            df_grouped: DataFrame with anomaly data
            plant_name: Name of the plant
        
        Returns:
            Plotly Figure object
        """
        # Filter anomalous only
        df_anomalous = df_grouped[df_grouped['anomaly'] == True].copy()
        df_anomalous['date'] = df_anomalous['date'].astype(str)
        
        if len(df_anomalous) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No anomalous days detected!", 
                             xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        # Normalize for comparison
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        
        scaled = scaler.fit_transform(
            df_anomalous[['total_inverter_power', 'total_radiation_intensity']]
        )
        df_anomalous['scaled_power'] = scaled[:, 0]
        df_anomalous['scaled_radiation'] = scaled[:, 1]
        
        fig = go.Figure()
        
        # Inverter Power
        fig.add_trace(go.Scatter(
            x=df_anomalous['date'],
            y=df_anomalous['scaled_power'],
            mode='lines+markers',
            name='⚡ Inverter Power (scaled)',
            line=dict(color='#FFA07A', width=2),
            marker=dict(size=6)
        ))
        
        # Radiation
        fig.add_trace(go.Scatter(
            x=df_anomalous['date'],
            y=df_anomalous['scaled_radiation'],
            mode='lines+markers',
            name='☀️ Radiation (scaled)',
            line=dict(color='#FF7F7F', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title=f"🚨 {plant_name} - Anomalous Days: Power vs Radiation (Scaled)",
            template=self.template,
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            font_color=self.font_color,
            xaxis_title="Date",
            yaxis_title="Scaled Values (0-1)",
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5)
        )
        
        fig.update_xaxes(tickangle=45)
        
        return fig
    
    def plot_hour_alignment(self,
                           df_filtered: pd.DataFrame,
                           plant_name: str,
                           std_co: float) -> go.Figure:
        """
        Plot hourly radiation vs power alignment with day slider
        
        Args:
            df_filtered: Filtered DataFrame with hour-level data
            plant_name: Name of the plant
            std_co: STD coefficient used for filtering
        
        Returns:
            Plotly Figure with slider
        """
        df_plot = df_filtered.copy()
        
        # Ensure we have the day column
        if 'day' not in df_plot.columns:
            df_plot['day'] = pd.to_datetime(df_plot['timestamp']).dt.date
        
        # Get unique days
        unique_days = sorted(df_plot['day'].unique())
        
        if len(unique_days) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No data to display!", 
                             xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        fig = go.Figure()
        
        # Colors
        color_radiation = '#87CEFA'  # Light blue
        color_power = '#FFA07A'       # Light orange
        
        # Add traces for each day
        for i, day in enumerate(unique_days):
            day_df = df_plot[df_plot['day'] == day]
            aligned_df = day_df[day_df['is_aligned'] == True] if 'is_aligned' in day_df.columns else day_df
            
            if len(aligned_df) == 0:
                continue
            
            # Sort by timestamp
            aligned_df = aligned_df.sort_values('timestamp')
            
            # Radiation trace
            fig.add_trace(go.Scatter(
                x=aligned_df['timestamp'],
                y=aligned_df['radiation_norm'],
                name=f'Radiation - {day}',
                line=dict(color=color_radiation, width=2),
                visible=(i == 0),
                hovertemplate='Time: %{x}<br>Radiation (norm): %{y:.3f}<extra></extra>'
            ))
            
            # Power trace
            fig.add_trace(go.Scatter(
                x=aligned_df['timestamp'],
                y=aligned_df['power_norm'],
                name=f'Power - {day}',
                line=dict(color=color_power, width=2),
                visible=(i == 0),
                hovertemplate='Time: %{x}<br>Power (norm): %{y:.3f}<extra></extra>'
            ))
        
        # Create slider steps
        steps = []
        for i, day in enumerate(unique_days):
            # Each day has 2 traces (radiation + power)
            visibility = [False] * (2 * len(unique_days))
            visibility[2*i] = True
            visibility[2*i + 1] = True
            
            steps.append(dict(
                method="update",
                args=[
                    {"visible": visibility},
                    {"title": f"⚡ {plant_name} - Hour Alignment (std_co={std_co}) — {day}"}
                ],
                label=str(day)
            ))
        
        # Slider configuration
        sliders = [dict(
            active=0,
            currentvalue={"prefix": "Day: ", "font": {"size": 14}},
            pad={"t": 50},
            steps=steps
        )]
        
        fig.update_layout(
            title=f"⚡ {plant_name} - Hour Alignment (std_co={std_co}) — {unique_days[0]}",
            template=self.template,
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            font_color=self.font_color,
            xaxis_title="Timestamp",
            yaxis_title="Normalized Value (0-1)",
            sliders=sliders,
            height=600,
            legend=dict(x=1.02, y=1, xanchor='left')
        )
        
        return fig
    
    def plot_single_day(self,
                        df: pd.DataFrame,
                        date: str,
                        plant_name: str) -> go.Figure:
        """
        Plot detailed view of a single day's data
        
        Args:
            df: DataFrame with hourly data
            date: Date string (YYYY-MM-DD)
            plant_name: Name of the plant
        
        Returns:
            Plotly Figure
        """
        # Filter for specific date
        df_day = df[df['date'].astype(str) == date].copy()
        
        if len(df_day) == 0:
            fig = go.Figure()
            fig.add_annotation(text=f"No data found for {date}!", 
                             xref="paper", yref="paper", x=0.5, y=0.5)
            return fig
        
        # Sort by hour
        if 'hour' in df_day.columns:
            df_day = df_day.sort_values('hour')
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Power & Radiation', 'Performance Ratio'),
            vertical_spacing=0.15
        )
        
        # Plot 1: Power and Radiation
        x_vals = df_day['hour'] if 'hour' in df_day.columns else df_day['timestamp']
        
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=df_day['inverter_power'],
            name='Inverter Power (kW)',
            line=dict(color='#00CC96', width=2)
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=df_day['radiation_intensity'],
            name='Radiation (W/m²)',
            line=dict(color='#FFA15A', width=2),
            yaxis='y2'
        ), row=1, col=1)
        
        fig.update_layout(
            title=f"📅 {plant_name} - {date} Detailed View",
            template=self.template,
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            font_color=self.font_color,
            height=600
        )
        
        return fig
    
    def show(self, fig: go.Figure, open_browser: bool = True):
        """
        Display figure - opens in browser
        
        Args:
            fig: Plotly Figure to display
            open_browser: Whether to open in browser automatically
        """
        if open_browser:
            # Create temp HTML file and open in browser
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
                fig.write_html(f.name, auto_open=True)
        else:
            fig.show()
    
    def save(self, fig: go.Figure, filepath: str):
        """
        Save figure to file
        
        Args:
            fig: Plotly Figure to save
            filepath: Output path (supports .html, .png, .pdf)
        """
        if filepath.endswith('.html'):
            fig.write_html(filepath)
        elif filepath.endswith('.png'):
            fig.write_image(filepath)
        elif filepath.endswith('.pdf'):
            fig.write_image(filepath)
        else:
            fig.write_html(filepath + '.html')
