#!/usr/bin/env python3
"""
🎬 Demo: Solar Preprocessing Interactive Flow
==============================================

This script demonstrates what the interactive pipeline looks like.
Run this to see the UI/UX flow without needing MongoDB.
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()

def demo():
    """Simulate the interactive pipeline flow"""
    
    # Header
    console.print(Panel.fit(
        "[bold cyan]🌞 Solar Flux: Data Preprocessing Pipeline[/bold cyan]\n\n"
        "Interactive tool for preprocessing solar plant data\n"
        "for model training at plant or inverter level.",
        border_style="cyan"
    ))
    
    console.print()
    
    # Step 1: Level Selection
    console.print("[bold yellow]? Select preprocessing level:[/bold yellow]")
    console.print("  [cyan]>[/cyan] 🏭 Plant Level - Full preprocessing from raw data")
    console.print("    🔌 Inverter Level - Use existing cleaned plant data")
    console.print()
    
    console.input("[dim]Press Enter to continue...[/dim]")
    console.print("[green]Selected: Plant Level[/green]\n")
    
    # Step 2: Plant Selection
    console.print("[bold yellow]? Select plant:[/bold yellow]")
    plants = [
        "CoCa_Cola_Multan",
        "Coca_Cola_Faisalabad", 
        "Metro_DHA",
        "Brighto_Paints_Lahore",
        "Shifa_International_Hospital_ISB"
    ]
    for i, plant in enumerate(plants):
        prefix = "[cyan]>[/cyan]" if i == 0 else " "
        console.print(f"  {prefix} {plant}")
    console.print()
    
    console.input("[dim]Press Enter to continue...[/dim]")
    console.print("[green]Selected: CoCa_Cola_Multan[/green]\n")
    
    # Step 3: Date Range
    console.print("[bold yellow]? Enter start date (YYYY-MM-DD):[/bold yellow] [dim]2025-01-01[/dim]")
    console.print("[bold yellow]? Enter end date (YYYY-MM-DD):[/bold yellow] [dim]2025-09-30[/dim]")
    console.print()
    
    console.input("[dim]Press Enter to continue...[/dim]")
    
    # Step 4: Data Fetching
    console.print("\n[bold cyan]📡 Step 1: Fetching data from MongoDB...[/bold cyan]")
    console.print("[green]✅ Fetched 6,522 records[/green]\n")
    
    # Step 5: GMM
    console.print("[bold cyan]🔬 Step 2: Running GMM Anomaly Detection...[/bold cyan]")
    console.print("[green]✅ GMM anomaly detection complete[/green]\n")
    
    # Step 6: Day Review
    console.print("[bold cyan]📅 Step 3: Day-Level Review[/bold cyan]")
    
    table = Table(title="📅 Day-Level Anomaly Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Days", "241")
    table.add_row("Anomalous Days", "[red]71[/red]")
    table.add_row("Normal Days", "[green]170[/green]")
    table.add_row("Anomaly Rate", "29.5%")
    console.print(table)
    console.print()
    
    console.print("[bold yellow]? What would you like to do?[/bold yellow]")
    options = [
        ("✅ Accept current anomaly detection", True),
        ("📊 View anomaly plot", False),
        ("➕ Add dates to anomalies", False),
        ("➖ Remove dates from anomalies", False),
        ("📋 View anomalous dates list", False),
        ("🔄 Re-run GMM with different relaxation", False),
    ]
    for text, selected in options:
        prefix = "[cyan]>[/cyan]" if selected else " "
        console.print(f"  {prefix} {text}")
    console.print()
    
    console.input("[dim]Press Enter to accept...[/dim]")
    console.print("[green]✅ Day-level filtering accepted![/green]\n")
    
    # Step 7: Hour Filtering
    console.print("[bold cyan]⏰ Step 4: Hour-Level Filtering[/bold cyan]")
    
    table = Table(title="⏰ Hour-Level Filter (std_co = 0.9)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Hours", "2,273")
    table.add_row("Aligned Hours", "[green]1,986[/green]")
    table.add_row("Removed Hours", "[red]287[/red]")
    table.add_row("Alignment Rate", "87.4%")
    console.print(table)
    console.print()
    
    console.print("[bold yellow]? What would you like to do?[/bold yellow]")
    options = [
        ("✅ Accept current std_co = 0.9", True),
        ("📊 View alignment plot", False),
        ("➕ Increase std_co (+0.1) - less strict", False),
        ("➖ Decrease std_co (-0.1) - more strict", False),
        ("🔢 Enter custom std_co value", False),
    ]
    for text, selected in options:
        prefix = "[cyan]>[/cyan]" if selected else " "
        console.print(f"  {prefix} {text}")
    console.print()
    
    console.input("[dim]Press Enter to accept...[/dim]")
    console.print("[green]✅ Hour-level filtering accepted (std_co = 0.9)[/green]\n")
    
    # Step 8: Save
    console.print("[bold cyan]💾 Step 5: Saving outputs...[/bold cyan]")
    console.print("[green]✅ Saved: output/CoCa_Cola_Multan_filtered_plant_0.9.csv[/green]")
    console.print("[green]✅ Saved: output/CoCa_Cola_Multan_gmm_results.csv[/green]")
    console.print("[green]✅ Updated tracking: output/row_tracking.csv[/green]")
    console.print()
    
    # Final
    console.print(Panel.fit(
        "[bold green]🎉 Pipeline Complete![/bold green]\n\n"
        "Plant: CoCa_Cola_Multan\n"
        "Level: plant\n"
        "Output: ./output",
        border_style="green"
    ))
    
    console.print("\n" + "="*60)
    console.print("[bold cyan]📝 Summary of What Just Happened:[/bold cyan]")
    console.print("""
    1. Selected PLANT level (vs inverter)
    2. Selected plant: CoCa_Cola_Multan
    3. Fetched 6,522 raw hourly records from MongoDB
    4. GMM detected 71 anomalous days out of 241
    5. [INTERACTIVE] Reviewed and accepted day-level filtering
    6. STD filtering (std_co=0.9) kept 1,986 aligned hours
    7. [INTERACTIVE] Reviewed and accepted hour-level filtering
    8. Saved cleaned data + tracking CSV
    
    [bold yellow]Key Interactive Points:[/bold yellow]
    - At step 5, you could add/remove dates manually
    - At step 6, you could adjust std_co until satisfied
    - Both loops repeat until you click "Accept"
    """)


if __name__ == "__main__":
    demo()
