# -*- coding: utf-8 -*-
"""
Console Utilities for Solar Data Preprocessing Pipeline
Pretty console output with colors, boxes, and formatted tables
"""

import sys
from datetime import datetime
from typing import Dict, Any, List, Optional


class Colors:
    """ANSI color codes for terminal output"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    END = '\033[0m'
    
    @classmethod
    def disable(cls):
        """Disable colors for non-supporting terminals"""
        cls.HEADER = ''
        cls.BLUE = ''
        cls.CYAN = ''
        cls.GREEN = ''
        cls.YELLOW = ''
        cls.RED = ''
        cls.BOLD = ''
        cls.DIM = ''
        cls.END = ''


# Check if terminal supports colors
if sys.platform == 'win32':
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except:
        Colors.disable()


def print_banner():
    """Print main application banner"""
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║        🌞 SOLAR DATA PREPROCESSING PIPELINE v1.0                  ║
║           Plant-Level Data Cleaning & Anomaly Detection           ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(f"{Colors.CYAN}{banner}{Colors.END}")


def print_header(title: str):
    """Print main section header"""
    width = 68
    print(f"\n{Colors.BOLD}{'╔' + '═' * width + '╗'}")
    print(f"{'║'}{title.center(width)}{'║'}")
    print(f"{'╚' + '═' * width + '╝'}{Colors.END}")


def print_step(step: int, total: int, title: str):
    """Print step header with step number"""
    print(f"\n{Colors.BOLD}{Colors.CYAN}📋 STEP {step}/{total}: {title}{Colors.END}")
    print("─" * 68)


def print_substep(message: str):
    """Print substep or progress message"""
    print(f"   {Colors.DIM}▸ {message}{Colors.END}")


def print_box(title: str, content: Dict[str, Any], emoji: str = "📊"):
    """Print information box with title and key-value pairs"""
    width = 65
    print(f"┌{'─' * width}┐")
    print(f"│ {emoji} {title}{' ' * (width - len(title) - 4)}│")
    print(f"├{'─' * width}┤")
    
    for key, value in content.items():
        # Format the value
        if isinstance(value, float):
            value_str = f"{value:,.4f}" if value < 10 else f"{value:,.2f}"
        elif isinstance(value, int):
            value_str = f"{value:,}"
        else:
            value_str = str(value)
        
        line = f"│ {key:<20}: {value_str:<{width - 24}}"
        print(line + "│")
    
    print(f"└{'─' * width}┘")


def print_stats_box(title: str, stats: Dict[str, Any], emoji: str = "📊"):
    """Print statistics box with aligned values"""
    print_box(title, stats, emoji)


def print_success(message: str):
    """Print success message with checkmark"""
    print(f"{Colors.GREEN}✓ {message}{Colors.END}")


def print_error(message: str):
    """Print error message with X"""
    print(f"{Colors.RED}✗ ERROR: {message}{Colors.END}")


def print_warning(message: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")


def print_info(message: str):
    """Print info message"""
    print(f"{Colors.BLUE}ℹ {message}{Colors.END}")


def print_progress(message: str):
    """Print progress/loading message"""
    print(f"⏳ {message}")


def print_divider(char: str = "─", width: int = 68):
    """Print horizontal divider"""
    print(char * width)


def print_table(headers: List[str], rows: List[List[Any]], 
                col_widths: Optional[List[int]] = None):
    """
    Print formatted table with headers and rows
    
    Args:
        headers: List of column headers
        rows: List of row data (each row is a list)
        col_widths: Optional list of column widths
    """
    # Calculate column widths if not provided
    if col_widths is None:
        col_widths = [len(str(h)) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(str(cell)))
    
    # Add padding
    col_widths = [w + 2 for w in col_widths]
    
    # Print header
    header_line = "  " + " │ ".join(
        str(h).center(col_widths[i]) for i, h in enumerate(headers)
    )
    separator = "  " + "─┼─".join("─" * w for w in col_widths)
    
    print(f"\n{header_line}")
    print(separator)
    
    # Print rows
    for row in rows:
        row_line = "  " + " │ ".join(
            str(c).ljust(col_widths[i]) for i, c in enumerate(row)
        )
        print(row_line)
    
    print()


def print_plant_table(plants: List[Dict[str, Any]]):
    """Print formatted table of available plants"""
    headers = ["#", "Plant Name", "Database"]
    rows = []
    
    for i, plant in enumerate(plants, 1):
        rows.append([
            str(i),
            plant.get('name', 'Unknown'),
            plant.get('db_name', 'Unknown')
        ])
    
    print_table(headers, rows, col_widths=[3, 30, 28])


def print_anomaly_summary(total: int, anomalous: int, normal: int):
    """Print anomaly detection summary"""
    pct_anomalous = (anomalous / total * 100) if total > 0 else 0
    pct_normal = (normal / total * 100) if total > 0 else 0
    
    print(f"\n┌{'─' * 50}┐")
    print(f"│ {'🧠 GMM ANOMALY DETECTION RESULTS':<48} │")
    print(f"├{'─' * 50}┤")
    print(f"│ {'Total Days Analyzed':<25}: {total:>20,} │")
    print(f"│ {Colors.RED}{'🚨 Anomalous Days':<25}{Colors.END}: {anomalous:>14,} ({pct_anomalous:>4.1f}%) │")
    print(f"│ {Colors.GREEN}{'✅ Normal Days':<25}{Colors.END}: {normal:>14,} ({pct_normal:>4.1f}%) │")
    print(f"└{'─' * 50}┘")


def print_hour_filter_summary(before: int, aligned: int, removed: int, std_co: float):
    """Print hour filtering summary"""
    pct_aligned = (aligned / before * 100) if before > 0 else 0
    pct_removed = (removed / before * 100) if before > 0 else 0
    
    print(f"\n┌{'─' * 55}┐")
    print(f"│ {'⏰ HOUR ALIGNMENT RESULTS':<53} │")
    print(f"│ {'STD Coefficient: '}{std_co:<36.1f} │")
    print(f"├{'─' * 55}┤")
    print(f"│ {'Hours Before Filter':<30}: {before:>20,} │")
    print(f"│ {Colors.GREEN}{'Hours Aligned ✓':<30}{Colors.END}: {aligned:>14,} ({pct_aligned:>4.1f}%) │")
    print(f"│ {Colors.RED}{'Hours Removed ✗':<30}{Colors.END}: {removed:>14,} ({pct_removed:>4.1f}%) │")
    print(f"└{'─' * 55}┘")


def print_final_summary(stats: Dict[str, Any]):
    """Print final preprocessing summary"""
    print(f"""
{Colors.BOLD}╔══════════════════════════════════════════════════════════════════╗
║                    ✅ PREPROCESSING COMPLETE                      ║
╠══════════════════════════════════════════════════════════════════╣{Colors.END}
║                                                                   ║
║  📊 FINAL SUMMARY                                                 ║
║  ─────────────────────────────────────────────────────────────    ║
║  Plant             : {stats.get('plant_name', 'N/A'):<43} ║
║  Date Range        : {stats.get('date_range', 'N/A'):<43} ║
║                                                                   ║
║  Raw Records       : {stats.get('raw_rows', 0):>6,} → Cleaned: {stats.get('cleaned_rows', 0):>6,} ({stats.get('retention_pct', 0):>4.1f}% retained)   ║
║  Valid Days        : {stats.get('valid_days', 0):>6,} → Normal: {stats.get('normal_days', 0):>6,} ({stats.get('day_retention_pct', 0):>4.1f}% retained)    ║
║  Anomalous Days    : {stats.get('anomalous_days', 0):>6,} (GMM: {stats.get('gmm_anomalous', 0)}, Manual: +{stats.get('manual_added', 0)}, -{stats.get('manual_removed', 0)})          ║
║  STD Coefficient   : {stats.get('std_co', 0.9):<43.1f} ║
║                                                                   ║
║  Processing Time   : {stats.get('processing_time', 0):>6.1f} seconds                                ║
║                                                                   ║
{Colors.BOLD}╚══════════════════════════════════════════════════════════════════╝{Colors.END}
""")


def print_output_files(files: List[Dict[str, str]]):
    """Print output files information"""
    print(f"\n┌{'─' * 65}┐")
    print(f"│ {'💾 OUTPUT FILES':<63} │")
    print(f"├{'─' * 65}┤")
    
    for f in files:
        print(f"│ 📄 {f.get('name', ''):<59} │")
        print(f"│    📍 {f.get('path', ''):<56} │")
        if 'size' in f:
            print(f"│    📦 Size: {f.get('size', ''):<49} │")
        print(f"│{' ' * 63}│")
    
    print(f"└{'─' * 65}┘")


def prompt_choice(prompt: str, options: List[str], default: str = None) -> str:
    """
    Show prompt with options and get user choice
    
    Args:
        prompt: Question to ask
        options: List of option strings (e.g., ["[Y] Yes", "[N] No"])
        default: Default choice if user presses enter
    
    Returns:
        User's choice (uppercase)
    """
    print(f"\n{prompt}")
    for opt in options:
        print(f"  {opt}")
    
    default_hint = f" [{default}]" if default else ""
    user_input = input(f"\n? Enter choice{default_hint}: ").strip().upper()
    
    if not user_input and default:
        return default.upper()
    return user_input


def prompt_input(prompt: str, default: str = None) -> str:
    """
    Simple input prompt with optional default
    
    Args:
        prompt: Question to ask
        default: Default value if user presses enter
    
    Returns:
        User's input or default
    """
    default_hint = f" [{default}]" if default else ""
    user_input = input(f"? {prompt}{default_hint}: ").strip()
    
    if not user_input and default is not None:
        return default
    return user_input


def prompt_dates(prompt: str) -> List[str]:
    """
    Prompt for comma-separated dates with validation
    
    Args:
        prompt: Question to ask
    
    Returns:
        List of valid date strings (YYYY-MM-DD)
    """
    print(f"\n? {prompt}")
    user_input = input("  > ").strip()
    
    if not user_input:
        return []
    
    dates = [d.strip() for d in user_input.split(',')]
    valid_dates = []
    
    for d in dates:
        try:
            # Validate date format
            datetime.strptime(d, '%Y-%m-%d')
            valid_dates.append(d)
        except ValueError:
            print_warning(f"Invalid date format: '{d}' (expected YYYY-MM-DD) - skipped")
    
    return valid_dates


def prompt_float(prompt: str, default: float = None,
                 min_val: float = None, max_val: float = None) -> float:
    """
    Prompt for float value with validation
    
    Args:
        prompt: Question to ask
        default: Default value
        min_val: Minimum allowed value
        max_val: Maximum allowed value
    
    Returns:
        Validated float value
    """
    default_hint = f" [{default}]" if default is not None else ""
    
    while True:
        user_input = input(f"? {prompt}{default_hint}: ").strip()
        
        if not user_input and default is not None:
            return default
        
        try:
            value = float(user_input)
            
            if min_val is not None and value < min_val:
                print_warning(f"Value must be >= {min_val}")
                continue
            if max_val is not None and value > max_val:
                print_warning(f"Value must be <= {max_val}")
                continue
            
            return value
        except ValueError:
            print_warning("Please enter a valid number")


def prompt_int(prompt: str, default: int = None,
               min_val: int = None, max_val: int = None) -> int:
    """
    Prompt for integer value with validation
    
    Args:
        prompt: Question to ask
        default: Default value
        min_val: Minimum allowed value
        max_val: Maximum allowed value
    
    Returns:
        Validated integer value
    """
    default_hint = f" [{default}]" if default is not None else ""
    
    while True:
        user_input = input(f"? {prompt}{default_hint}: ").strip()
        
        if not user_input and default is not None:
            return default
        
        try:
            value = int(user_input)
            
            if min_val is not None and value < min_val:
                print_warning(f"Value must be >= {min_val}")
                continue
            if max_val is not None and value > max_val:
                print_warning(f"Value must be <= {max_val}")
                continue
            
            return value
        except ValueError:
            print_warning("Please enter a valid integer")


def confirm(prompt: str, default: bool = True) -> bool:
    """
    Simple yes/no confirmation
    
    Args:
        prompt: Question to ask
        default: Default choice (True=Yes, False=No)
    
    Returns:
        True if user confirms, False otherwise
    """
    default_str = "Y/n" if default else "y/N"
    user_input = input(f"? {prompt} [{default_str}]: ").strip().upper()
    
    if not user_input:
        return default
    
    return user_input in ('Y', 'YES')


def clear_line():
    """Clear current line (for progress updates)"""
    print('\r' + ' ' * 80 + '\r', end='')


def print_progress_bar(current: int, total: int, prefix: str = '', width: int = 40):
    """
    Print progress bar
    
    Args:
        current: Current progress value
        total: Total value
        prefix: Prefix text
        width: Bar width in characters
    """
    pct = current / total if total > 0 else 0
    filled = int(width * pct)
    bar = '█' * filled + '░' * (width - filled)
    
    print(f'\r{prefix} │{bar}│ {pct*100:>5.1f}% ({current}/{total})', end='', flush=True)
    
    if current >= total:
        print()  # New line when complete
