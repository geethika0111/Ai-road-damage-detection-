# AI-Based Road Damage Detection System

## Project Description

This project uses Artificial Intelligence and YOLO object detection to identify road damages from uploaded road images.

## Features

- Upload road images.
- Detect road damages using YOLO.
- Classify damage severity as Low, Medium, or High.
- Display damage analysis and statistics.
- Detect addresses using GPS coordinates.
- Generate PDF inspection reports.
- Save inspection records in an SQLite database.
- View inspection history and dashboard.
- Display road damage locations on a map.
- Export inspection records to CSV.
- Delete inspection records.

## Technologies Used

- Python
- Streamlit
- YOLO
- PIL
- SQLite
- Folium
- Geopy
- ReportLab

## How to Run

1. Install the required Python libraries.
2. Open the project folder in the terminal.
3. Run:

```bash
streamlit run app.py
```

4. Open the local URL displayed in the terminal.

## Model File

Place the trained YOLO model inside the `model` folder:

`model/yolo11l_640_best.pt`

## Database

Inspection records are stored in `road_inspections.db`.

## Project Title

AI-Based Road Damage Detection System