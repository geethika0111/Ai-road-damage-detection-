# 🛣️ AI-Based Road Damage Detection & Severity Analysis

## 📌 Project Overview

AI-Based Road Damage Detection & Severity Analysis is an intelligent road inspection system that uses Artificial Intelligence and Deep Learning to identify road damages such as potholes, cracks, bumps, and other surface defects.

The system uses a **YOLOv11 object detection model** to analyze uploaded road images, highlight damaged areas, classify damage severity, and generate detailed inspection reports.

It also maintains inspection history, displays road damage locations on an interactive map, and provides an advanced dashboard for monitoring road conditions.

## 🎯 Objectives

- Detect potholes, cracks, and other road damages automatically.
- Highlight detected damages using bounding boxes.
- Estimate damage severity as Low, Medium, or High.
- Identify road locations using GPS coordinates.
- Generate downloadable PDF inspection reports.
- Maintain inspection records for future reference.
- Visualize road damage statistics through a dashboard.
- Display inspection locations on an interactive map.

## ✨ Key Features

### 1. Road Damage Detection
- Upload road images in JPG, JPEG, and PNG formats.
- Detect road damages using the YOLOv11 model.
- Display detected damages with bounding boxes.
- Show confidence scores for individual detections.

### 2. Severity Analysis
Classifies detected damages into three severity levels:

| Severity | Bounding Box Area |
|---|---|
| Low | Less than 1% |
| Medium | 1% to less than 5% |
| High | 5% or above |

*Note: Severity is estimated using bounding-box area. These thresholds are preliminary.*

### 3. GPS Location & Address Detection
- Enter road name and area details.
- Provide GPS latitude and longitude.
- Automatically identify the address using reverse geocoding.
- Display detected address information.

### 4. PDF Inspection Report
Generate downloadable PDF reports containing:
- Inspection date and time.
- Road name and area.
- GPS coordinates and detected address.
- Total damages detected.
- Severity summary.
- Individual damage details.

### 5. Advanced Dashboard
The dashboard provides:
- Total inspections.
- Total damages detected.
- High-severity damage count.
- Damage severity distribution.
- Damage category analysis.

### 6. Inspection History
- Save inspection records in an SQLite database.
- Search records by road, area, address, or date.
- Filter inspections by severity.
- Filter records using date ranges.

### 7. Individual Inspection Details
- View complete information about a selected inspection.
- Display damage categories and severity statistics.
- View the selected inspection location on a map.

### 8. Interactive Road Damage Map
- Display saved inspection locations.
- Use colored markers to represent severity.
- View inspection information by selecting map markers.

### 9. Data Management
- Delete selected inspection records.
- Export inspection history as CSV.
- Preview exported inspection data.
- Download annotated road images.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| YOLOv11 | Road damage detection |
| Ultralytics | YOLO model integration |
| OpenCV | Image processing support |
| SQLite | Inspection history storage |
| Folium | Interactive maps |
| Streamlit-Folium | Map integration with Streamlit |
| Geopy | GPS reverse geocoding |
| Pillow (PIL) | Image processing |
| ReportLab | PDF report generation |
| HTML | Report and interface content |

## 📂 Project Structure

```text
AI_Road_Damage_Detection/
│
├── app.py
│
├── model/
│   └── yolo11l_640_best.pt
│
├── dataset/
│   └── test_road.jpg
│
├── road_inspections.db
│
├── requirements.txt
│
└── README.md
```

*The database file is created automatically when the application runs.*

## ⚙️ Installation and Setup

### Step 1: Clone or Download the Project

Download the project and open its folder in VS Code.

### Step 2: Create a Virtual Environment

```bash
py -3.12 -m venv venv
```

### Step 3: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

### Step 6: Open the Application

Open the local URL displayed in the terminal:

```text
http://localhost:8501
```

## 📦 Requirements

Create a `requirements.txt` file with:

```text
streamlit
ultralytics
opencv-python
pillow
folium
streamlit-folium
geopy
reportlab
```

## 🚀 How to Use the Application

1. Open the Road Damage Detection application.
2. Upload a road image.
3. Enter the road name and area.
4. Enter GPS coordinates.
5. Click **Detect Address from GPS** to retrieve the address.
6. Click **Detect Road Damage**.
7. View the annotated image and detection results.
8. Analyze damage categories and severity levels.
9. Download the detected road image.
10. Generate and download the PDF inspection report.
11. Save the inspection record.
12. Explore the dashboard, inspection history, and interactive map.

## 🧠 AI Model Information

The application uses a pretrained and fine-tuned **YOLOv11 road damage detection model**.

The model identifies multiple road damage categories, including:

- Longitudinal and Transverse Cracks
- Alligator Cracks
- Block Cracks
- Patching
- Potholes
- Weathering and Raveling
- Lane and Shoulder Drop-Off
- Marking and Manhole
- Edge Cracks
- Bumps and Sags

The detection confidence threshold is set to 0.25.

## 🗄️ Database Information

The application uses SQLite to store road inspection records.

The database maintains:

- Inspection ID
- Inspection date
- Road location
- Area name
- Total damages
- Low, Medium, and High severity counts
- Damage categories
- GPS latitude and longitude
- Detected address

## 🔮 Future Enhancements

- Real-time road damage detection using mobile cameras.
- Automatic GPS location tracking.
- Integration with government road maintenance systems.
- AI-based road repair cost estimation.
- Priority-based road maintenance recommendations.
- Mobile application development.
- More accurate severity estimation using additional visual and physical measurements.

## ⚠️ Limitations

- Detection accuracy depends on image quality and model performance.
- Severity classification currently uses bounding-box area as a preliminary estimate.
- GPS coordinates must be entered manually.
- Address detection requires an internet connection and an available geocoding service.
- The application currently processes uploaded images rather than continuous video streams.

## 👩‍💻 Project Domain

Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision | Smart Infrastructure

## 🏁 Conclusion

The AI-Based Road Damage Detection & Severity Analysis system provides an intelligent approach to identifying and monitoring road damages.

By combining YOLOv11, Streamlit, GPS-based location identification, SQLite database management, interactive maps, and automated PDF reporting, the application helps simplify road inspection and supports data-driven road maintenance planning.

**Built with Python, YOLOv11, and Streamlit.** 🛣️
