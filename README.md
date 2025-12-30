# 🌞 Solar Flux: Interactive Data Preprocessing Pipeline

An interactive CLI tool to preprocess solar plant data for model training. Supports both **Plant-level** and **Inverter-level** preprocessing.

## 🚀 Quick Start

```bash
# Install dependencies
pip install questionary rich pymongo pandas numpy scikit-learn optuna plotly

# Run the pipeline
python main.py
```

## 📋 Features

### Two Processing Levels

| Level | Description |
|-------|-------------|
| **🏭 Plant Level** | Full preprocessing from raw MongoDB data |
| **🔌 Inverter Level** | Fetch inverter data using cleaned plant timestamps |

### Interactive Workflow

1. **Select Level** → Plant or Inverter
2. **Select Plant** → From MongoDB or manual entry
3. **GMM Anomaly Detection** → Auto-detect bad days
4. **Interactive Review Loop**:
   - View plots
   - Add/remove anomalous dates
   - Adjust parameters
   - Repeat until satisfied
5. **STD-Based Hour Filtering** → Align radiation & power
6. **Save Outputs** → CSV files + tracking

## 🎮 Usage Example

```
$ python main.py

🌞 Solar Flux: Data Preprocessing Pipeline

? Select preprocessing level: 
  > 🏭 Plant Level - Full preprocessing from raw data
    🔌 Inverter Level - Use existing cleaned plant data

? Select plant:
  > CoCa_Cola_Multan
    Coca_Cola_Faisalabad
    Metro_DHA

? Enter start date (YYYY-MM-DD): 2025-01-01
? Enter end date (YYYY-MM-DD): 2025-09-30

📡 Step 1: Fetching data from MongoDB...
✅ Fetched 6,522 records

🔬 Step 2: Running GMM Anomaly Detection...
✅ GMM anomaly detection complete

📅 Step 3: Day-Level Review
┏━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Metric         ┃ Value  ┃
┡━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ Total Days     │ 241    │
│ Anomalous Days │ 71     │
│ Normal Days    │ 170    │
│ Anomaly Rate   │ 29.5%  │
└────────────────┴────────┘

? What would you like to do?
  > ✅ Accept current anomaly detection
    📊 View anomaly plot
    ➕ Add dates to anomalies
    ➖ Remove dates from anomalies
    📋 View anomalous dates list
    🔄 Re-run GMM with different relaxation
```

## 🔧 Configuration

### Default MongoDB Connection
```python
mongo_uri = "mongodb://admin:nexa%40Dbs@3.7.12.126:27017/"
```

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gmm_relaxation_offset` | 1.00020 | Higher = fewer anomalies |
| `std_co` | 0.9 | Higher = less strict filtering |

## 📁 Output Files

```
output/
├── {plant}_filtered_plant_{std_co}.csv   # Cleaned plant data
├── {plant}_gmm_results.csv               # GMM anomaly results
├── {plant}_filtered_inverter.csv         # Inverter data (if level=inverter)
└── row_tracking.csv                      # Processing statistics
```

## 🔄 Pipeline Flow

```
┌─────────────────────────────────────────────────────────────┐
│                     PLANT LEVEL                              │
├─────────────────────────────────────────────────────────────┤
│  MongoDB → Raw Data (6,522 rows)                            │
│      ↓                                                       │
│  Aggregate Daily → Calculate Performance Ratio               │
│      ↓                                                       │
│  GMM Anomaly Detection → Flag 71 anomalous days             │
│      ↓                                                       │
│  ┌─────────────────────────────────────┐                    │
│  │  INTERACTIVE REVIEW LOOP            │                    │
│  │  - View plot                        │                    │
│  │  - Add/remove dates                 │                    │
│  │  - Adjust GMM offset                │                    │
│  │  - Accept when satisfied            │                    │
│  └─────────────────────────────────────┘                    │
│      ↓                                                       │
│  Remove Anomalous Days → 170 clean days                     │
│      ↓                                                       │
│  STD-Based Hour Filtering (std_co=0.9)                      │
│      ↓                                                       │
│  ┌─────────────────────────────────────┐                    │
│  │  INTERACTIVE REVIEW LOOP            │                    │
│  │  - View alignment plot              │                    │
│  │  - Adjust std_co (0.3-2.0)          │                    │
│  │  - Accept when satisfied            │                    │
│  └─────────────────────────────────────┘                    │
│      ↓                                                       │
│  Final Output → 1,986 clean hourly records                  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    INVERTER LEVEL                            │
├─────────────────────────────────────────────────────────────┤
│  Load Cleaned Plant CSV (1,986 rows)                        │
│      ↓                                                       │
│  Extract Valid Timestamps                                    │
│      ↓                                                       │
│  Fetch Inverter Data from MongoDB                           │
│      ↓                                                       │
│  Filter to Matching Timestamps                              │
│      ↓                                                       │
│  Final Output → 15,888 inverter records (8 inverters)       │
└─────────────────────────────────────────────────────────────┘
```

## 🛠️ Customization

### Adjusting GMM Sensitivity

During the review loop, select **"Re-run GMM with different relaxation"**:
- **Higher offset** (e.g., 1.5) → Fewer days flagged as anomalies
- **Lower offset** (e.g., 0.5) → More aggressive anomaly detection

### Adjusting Hour Filtering

During the hour review loop:
- **Increase std_co** → Keep more hours (less strict)
- **Decrease std_co** → Remove more misaligned hours (stricter)

### Adding Custom Plants

If your plant isn't in MongoDB, enter the name manually when prompted.

## 📊 Tracking

Each run updates `row_tracking.csv` with:

| Field | Description |
|-------|-------------|
| `plant_name` | Plant identifier |
| `processed_at` | Timestamp |
| `raw_rows` | Original record count |
| `valid_days` | Days with valid data |
| `anomalous_days` | GMM-detected anomalies |
| `std_co` | Threshold used |
| `final_rows` | Cleaned record count |

## 🐛 Troubleshooting

### MongoDB Connection Failed
- Check network connectivity
- Verify MongoDB URI and credentials
- Ensure the database exists

### No Data Fetched
- Verify plant name spelling (underscores vs spaces)
- Check date range
- Ensure collection name is correct

### Plots Not Opening
- Install a web browser
- Check that Plotly is installed: `pip install plotly`
- Plots are saved as HTML files in current directory

## 📝 Dependencies

```
questionary>=1.10.0
rich>=13.0.0
pymongo>=4.0.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
optuna>=3.0.0
plotly>=5.10.0
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

MIT License
