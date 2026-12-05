
import os
import io
import csv
import html
import json
import uuid
import hashlib
import sqlite3

from datetime import datetime

from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

import streamlit as st
import folium
from streamlit_folium import st_folium

from PIL import Image
from ultralytics import YOLO

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Road Damage Detection",
    page_icon="🛣️",
    layout="wide",
)

MODEL_PATH = os.path.join("model", "yolo11l_640_best.pt")
DB_PATH = "road_inspections.db"


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


# =========================================================
# INITIALIZE DATABASE
# =========================================================

def initialize_database():

    with get_connection() as conn:

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                inspection_date TEXT,
                road_location TEXT,
                area_name TEXT,
                total_damages INTEGER,
                low_severity INTEGER,
                medium_severity INTEGER,
                high_severity INTEGER,
                damage_categories TEXT,
                latitude REAL,
                longitude REAL,
                address TEXT
            )
            """
        )

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(inspections)"
            )
        }

        if "latitude" not in columns:
            conn.execute(
                "ALTER TABLE inspections ADD COLUMN latitude REAL"
            )

        if "longitude" not in columns:
            conn.execute(
                "ALTER TABLE inspections ADD COLUMN longitude REAL"
            )

        if "address" not in columns:
            conn.execute(
                "ALTER TABLE inspections ADD COLUMN address TEXT"
            )


initialize_database()


# =========================================================
# AUTOMATIC ADDRESS DETECTION
# =========================================================

@st.cache_data(ttl=3600)
def get_address(latitude, longitude):

    try:

        geolocator = Nominatim(
            user_agent="ai_road_damage_detection_app"
        )

        location = geolocator.reverse(
            (latitude, longitude),
            exactly_one=True,
            timeout=10,
        )

        if location:
            return location.address

        return "Address not found"

    except (GeocoderTimedOut, GeocoderServiceError):

        return "Address service unavailable"

    except Exception:

        return "Unable to detect address"


# =========================================================
# LOAD YOLO MODEL
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model():

    if not os.path.isfile(MODEL_PATH):

        raise FileNotFoundError(
            f"YOLO model was not found at: {MODEL_PATH}. "
            "Check that the model folder contains "
            "yolo11l_640_best.pt."
        )

    return YOLO(MODEL_PATH)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "inspection": None,
    "image_signature": None,
    "latitude": 0.0,
    "longitude": 0.0,
    "detected_address": "",
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# HEADER
# =========================================================

st.title("🛣️ AI-Based Road Damage Detection")

st.markdown(
    """
    Welcome to the AI Road Damage Detection System!

    Upload a road image to detect potholes, cracks, and other road damage.

    The app estimates severity from detected bounding-box area and can
    save inspection records, create PDF reports, and show saved
    locations on a map.
    """
)

st.divider()


# =========================================================
# IMAGE UPLOAD AND INSPECTION
# =========================================================

st.subheader("📤 Upload Road Image")

uploaded_file = st.file_uploader(
    "Choose a road image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

    except Exception as exc:

        st.error(f"Could not open this image: {exc}")
        st.stop()

    signature = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    if signature != st.session_state.image_signature:

        st.session_state.inspection = None
        st.session_state.image_signature = signature
        st.session_state.detected_address = ""

    st.image(
        image,
        caption="Uploaded Road Image",
        use_container_width=True,
    )

    st.divider()

    # -----------------------------------------------------
    # ROAD LOCATION DETAILS
    # -----------------------------------------------------

    st.subheader("📍 Road Location Details")

    road_location = st.text_input(
        "Enter Road Name / Location",
        placeholder="Example: MG Road",
        key="road_location",
    )

    area_name = st.text_input(
        "Enter Area / City",
        placeholder="Example: Anna Nagar, Chennai",
        key="area_name",
    )

    # -----------------------------------------------------
    # GPS COORDINATES
    # -----------------------------------------------------

    st.subheader("🌍 GPS Coordinates")

    col1, col2 = st.columns(2)

    with col1:

        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            format="%.6f",
            key="latitude",
        )

    with col2:

        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            format="%.6f",
            key="longitude",
        )

    # -----------------------------------------------------
    # ADDRESS DETECTION
    # -----------------------------------------------------

    if st.button("📍 Detect Address from GPS"):

        if latitude == 0 and longitude == 0:

            st.warning(
                "Please enter valid GPS coordinates."
            )

        else:

            with st.spinner("Finding your road address..."):

                address = get_address(
                    latitude,
                    longitude,
                )

                st.session_state.detected_address = address

                st.success("Address detection completed!")

    if st.session_state.detected_address:

        st.write("🏠 **Detected Address:**")

        st.info(
            st.session_state.detected_address
        )

    st.caption(
        "Enter inspection coordinates manually, or copy them "
        "from Google Maps. Coordinates (0, 0) are treated "
        "as not provided."
    )

    # -----------------------------------------------------
    # DETECTION BUTTON
    # -----------------------------------------------------

    if st.button(
        "🔍 Detect Road Damage",
        type="primary",
    ):

        try:

            with st.spinner(
                "Loading YOLO model and analyzing the image..."
            ):

                model = load_model()

                results = model.predict(
                    source=image,
                    imgsz=640,
                    conf=0.25,
                )

                result = results[0]

                damage_counts = {}

                severity_counts = {
                    "Low": 0,
                    "Medium": 0,
                    "High": 0,
                }

                damage_details = []

                image_width, image_height = image.size

                total_image_area = max(
                    image_width * image_height,
                    1,
                )

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0])

                        confidence = float(box.conf[0])

                        damage_name = str(
                            model.names[class_id]
                        )

                        x1, y1, x2, y2 = (
                            box.xyxy[0].tolist()
                        )

                        box_area = (
                            max(0, x2 - x1)
                            * max(0, y2 - y1)
                        )

                        area_percentage = (
                            box_area / total_image_area
                        ) * 100

                        # SEVERITY CLASSIFICATION

                        if area_percentage < 1:

                            severity = "Low"

                        elif area_percentage < 5:

                            severity = "Medium"

                        else:

                            severity = "High"

                        damage_counts[damage_name] = (
                            damage_counts.get(
                                damage_name,
                                0,
                            ) + 1
                        )

                        severity_counts[severity] += 1

                        damage_details.append(
                            {
                                "Damage": damage_name.replace(
                                    "_", " "
                                ).title(),

                                "Confidence": (
                                    f"{confidence * 100:.2f}%"
                                ),

                                "Area": (
                                    f"{area_percentage:.2f}%"
                                ),

                                "Severity": severity,
                            }
                        )

                annotated_image = (
                    result.plot()[:, :, ::-1]
                )

                st.session_state.inspection = {

                    "id": str(uuid.uuid4()),

                    "saved": False,

                    "total": len(damage_details),

                    "damage_counts": damage_counts,

                    "severity_counts": severity_counts,

                    "damage_details": damage_details,

                    "annotated_image": Image.fromarray(
                        annotated_image
                    ),

                    "road_location": road_location,

                    "area_name": area_name,

                    "latitude": float(latitude),

                    "longitude": float(longitude),

                    "address": st.session_state.get(
                        "detected_address",
                        "",
                    ),
                }

            st.success(
                "Road damage detection completed!"
            )

        except Exception as exc:

            st.error(
                "The detection could not be completed."
            )

            st.exception(exc)

    # =====================================================
    # DISPLAY DETECTION RESULTS
    # =====================================================

    inspection = st.session_state.inspection

    if inspection is not None:

        st.divider()

        st.subheader("🎯 Detection Result")

        # -------------------------------------------------
        # DISPLAY ANNOTATED IMAGE
        # -------------------------------------------------

        st.image(
            inspection["annotated_image"],
            caption="Detected Road Damages",
            use_container_width=True,
        )

        # -------------------------------------------------
        # STEP 22 - DOWNLOAD ANNOTATED IMAGE
        # -------------------------------------------------

        st.subheader("📥 Download Detected Image")

        image_buffer = io.BytesIO()

        inspection["annotated_image"].save(
            image_buffer,
            format="PNG",
        )

        image_buffer.seek(0)

        st.download_button(
            label="⬇️ Download Detected Road Image",
            data=image_buffer.getvalue(),
            file_name="detected_road_damage.png",
            mime="image/png",
            key="download_detected_image",
        )

        # -------------------------------------------------
        # DAMAGE ANALYSIS
        # -------------------------------------------------

        st.subheader("📊 Damage Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Damages",
            inspection["total"],
        )

        c2.metric(
            "Damage Categories",
            len(inspection["damage_counts"]),
        )

        c3.metric(
            "High Severity",
            inspection["severity_counts"]["High"],
        )

        # -------------------------------------------------
        # DAMAGE CATEGORIES
        # -------------------------------------------------

        st.subheader("Detected Damage Categories")

        if inspection["damage_counts"]:

            for damage_name, count in (
                inspection["damage_counts"].items()
            ):

                st.write(
                    f"**{damage_name.replace('_', ' ').title()}**: "
                    f"{count}"
                )

        else:

            st.info(
                "No damage was detected in this image."
            )

        # -------------------------------------------------
        # SEVERITY ANALYSIS
        # -------------------------------------------------

        st.subheader("🚦 Severity Analysis")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "🟢 Low",
            inspection["severity_counts"]["Low"],
        )

        s2.metric(
            "🟠 Medium",
            inspection["severity_counts"]["Medium"],
        )

        s3.metric(
            "🔴 High",
            inspection["severity_counts"]["High"],
        )

        # -------------------------------------------------
        # INDIVIDUAL DAMAGE DETAILS
        # -------------------------------------------------

        st.subheader("Individual Damage Details")

        if inspection["damage_details"]:

            st.dataframe(
                inspection["damage_details"],
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.write(
                "No individual damage detections to display."
            )

        st.caption(
            "Severity is estimated from bounding-box area: "
            "Low < 1%, Medium 1–5%, High ≥ 5%. "
            "These thresholds are preliminary."
        )

        # =================================================
        # PDF REPORT
        # =================================================

        st.divider()

        st.subheader("📄 Generate Inspection Report")

        if st.button("Generate PDF Report"):

            try:

                pdf_buffer = io.BytesIO()

                document = SimpleDocTemplate(
                    pdf_buffer,
                    pagesize=A4,
                )

                styles = getSampleStyleSheet()

                content = []

                safe_road = html.escape(
                    inspection["road_location"] or "Not Provided"
                )

                safe_area = html.escape(
                    inspection["area_name"] or "Not Provided"
                )

                safe_address = html.escape(
                    inspection.get("address") or "Not Provided"
                )

                content.append(
                    Paragraph(
                        "AI-Based Road Damage Inspection Report",
                        styles["Title"],
                    )
                )

                content.append(Spacer(1, 18))

                content.append(
                    Paragraph(
                        f"Report Date: "
                        f"{datetime.now().strftime('%d-%m-%Y %H:%M')}",
                        styles["Normal"],
                    )
                )

                content.append(Spacer(1, 10))

                content.append(
                    Paragraph(
                        f"Road Location: {safe_road}",
                        styles["Normal"],
                    )
                )

                content.append(
                    Paragraph(
                        f"Area / City: {safe_area}",
                        styles["Normal"],
                    )
                )

                content.append(
                    Paragraph(
                        f"Detected Address: {safe_address}",
                        styles["Normal"],
                    )
                )

                content.append(
                    Paragraph(
                        f"Latitude: {inspection['latitude']:.6f}",
                        styles["Normal"],
                    )
                )

                content.append(
                    Paragraph(
                        f"Longitude: {inspection['longitude']:.6f}",
                        styles["Normal"],
                    )
                )

                content.append(Spacer(1, 14))

                content.append(
                    Paragraph(
                        f"Total Damages Detected: "
                        f"{inspection['total']}",
                        styles["Heading2"],
                    )
                )

                content.append(Spacer(1, 8))

                content.append(
                    Paragraph(
                        "Severity Summary",
                        styles["Heading2"],
                    )
                )

                severity_data = [
                    ["Severity", "Number of Damages"],
                    ["Low", inspection["severity_counts"]["Low"]],
                    ["Medium", inspection["severity_counts"]["Medium"]],
                    ["High", inspection["severity_counts"]["High"]],
                ]

                severity_table = Table(severity_data)

                severity_table.setStyle(
                    TableStyle(
                        [
                            (
                                "BACKGROUND",
                                (0, 0),
                                (-1, 0),
                                colors.grey,
                            ),
                            (
                                "TEXTCOLOR",
                                (0, 0),
                                (-1, 0),
                                colors.white,
                            ),
                            (
                                "GRID",
                                (0, 0),
                                (-1, -1),
                                1,
                                colors.black,
                            ),
                            (
                                "PADDING",
                                (0, 0),
                                (-1, -1),
                                8,
                            ),
                        ]
                    )
                )

                content.append(severity_table)

                content.append(Spacer(1, 16))

                content.append(
                    Paragraph(
                        "Individual Damage Details",
                        styles["Heading2"],
                    )
                )

                report_data = [
                    [
                        "Damage",
                        "Confidence",
                        "Area",
                        "Severity",
                    ]
                ]

                for item in inspection["damage_details"]:

                    report_data.append(
                        [
                            item["Damage"],
                            item["Confidence"],
                            item["Area"],
                            item["Severity"],
                        ]
                    )

                if not inspection["damage_details"]:

                    report_data.append(
                        [
                            "No damage detected",
                            "-",
                            "-",
                            "-",
                        ]
                    )

                damage_table = Table(
                    report_data,
                    repeatRows=1,
                )

                damage_table.setStyle(
                    TableStyle(
                        [
                            (
                                "BACKGROUND",
                                (0, 0),
                                (-1, 0),
                                colors.darkblue,
                            ),
                            (
                                "TEXTCOLOR",
                                (0, 0),
                                (-1, 0),
                                colors.white,
                            ),
                            (
                                "GRID",
                                (0, 0),
                                (-1, -1),
                                1,
                                colors.black,
                            ),
                            (
                                "FONTSIZE",
                                (0, 0),
                                (-1, -1),
                                8,
                            ),
                            (
                                "PADDING",
                                (0, 0),
                                (-1, -1),
                                6,
                            ),
                        ]
                    )
                )

                content.append(damage_table)

                content.append(Spacer(1, 14))

                content.append(
                    Paragraph(
                        "Note: Severity is estimated using detected "
                        "bounding-box area. These are preliminary estimates.",
                        styles["Italic"],
                    )
                )

                document.build(content)

                pdf_buffer.seek(0)

                st.download_button(
                    "⬇️ Download PDF Report",
                    data=pdf_buffer.getvalue(),
                    file_name="Road_Damage_Report.pdf",
                    mime="application/pdf",
                    key="download_pdf_report",
                )

            except Exception as exc:

                st.error(
                    "Could not generate the PDF report."
                )

                st.exception(exc)

        # =================================================
        # SAVE INSPECTION
        # =================================================

        st.divider()

        st.subheader("💾 Save Inspection Record")

        if not inspection["saved"]:

            if st.button("Save Inspection to History"):

                if not (
                    inspection["road_location"] or ""
                ).strip():

                    st.error(
                        "Please enter the road name before saving."
                    )

                elif not (
                    inspection["area_name"] or ""
                ).strip():

                    st.error(
                        "Please enter the area/city before saving."
                    )

                elif (
                    inspection["latitude"] == 0
                    and inspection["longitude"] == 0
                ):

                    st.error(
                        "Please enter valid GPS coordinates before saving."
                    )

                else:

                    try:

                        with get_connection() as conn:

                            conn.execute(
                                """
                                INSERT INTO inspections (
                                    id,
                                    inspection_date,
                                    road_location,
                                    area_name,
                                    total_damages,
                                    low_severity,
                                    medium_severity,
                                    high_severity,
                                    damage_categories,
                                    latitude,
                                    longitude,
                                    address
                                )
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    inspection["id"],
                                    datetime.now().strftime(
                                        "%d-%m-%Y %H:%M"
                                    ),
                                    inspection["road_location"],
                                    inspection["area_name"],
                                    inspection["total"],
                                    inspection["severity_counts"]["Low"],
                                    inspection["severity_counts"]["Medium"],
                                    inspection["severity_counts"]["High"],
                                    json.dumps(
                                        inspection["damage_counts"]
                                    ),
                                    inspection["latitude"],
                                    inspection["longitude"],
                                    inspection.get("address", ""),
                                ),
                            )

                        st.session_state.inspection["saved"] = True

                        st.success(
                            "Inspection record saved successfully!"
                        )

                        st.rerun()

                    except sqlite3.Error as exc:

                        st.error(
                            f"Could not save inspection: {exc}"
                        )

        else:

            st.success(
                "This inspection is already saved."
            )


# =========================================================
# ADVANCED DASHBOARD
# =========================================================

st.divider()

st.title("📊 Road Damage Dashboard")

try:

    with get_connection() as conn:

        dashboard_data = conn.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(SUM(total_damages), 0),
                COALESCE(SUM(low_severity), 0),
                COALESCE(SUM(medium_severity), 0),
                COALESCE(SUM(high_severity), 0)
            FROM inspections
            """
        ).fetchone()

    total_inspections = dashboard_data[0]
    total_damages = dashboard_data[1]
    low = dashboard_data[2]
    medium = dashboard_data[3]
    high = dashboard_data[4]

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Inspections", total_inspections)
    c2.metric("Total Damages", total_damages)
    c3.metric("High Severity Damages", high)

    # SEVERITY DISTRIBUTION

    st.subheader("🚦 Damage Severity Distribution")

    severity_data = {
        "Severity": ["Low", "Medium", "High"],
        "Number of Damages": [low, medium, high],
    }

    st.bar_chart(
        severity_data,
        x="Severity",
        y="Number of Damages",
    )

    # DAMAGE CATEGORY ANALYSIS

    st.subheader("🛠️ Damage Category Analysis")

    with get_connection() as conn:

        category_rows = conn.execute(
            "SELECT damage_categories FROM inspections"
        ).fetchall()

    category_totals = {}

    for (categories_json,) in category_rows:

        try:

            categories = json.loads(
                categories_json or "{}"
            )

            for name, count in categories.items():

                category_totals[name] = (
                    category_totals.get(name, 0) + int(count)
                )

        except (json.JSONDecodeError, TypeError, ValueError):

            continue

    if category_totals:

        category_data = {
            "Damage Category": list(category_totals.keys()),
            "Count": list(category_totals.values()),
        }

        st.bar_chart(
            category_data,
            x="Damage Category",
            y="Count",
        )

    else:

        st.info(
            "No damage category data available yet."
        )

    # SEVERITY SUMMARY

    st.subheader("📈 Severity Summary")

    s1, s2, s3 = st.columns(3)

    s1.metric("🟢 Low", low)
    s2.metric("🟠 Medium", medium)
    s3.metric("🔴 High", high)

except Exception as exc:

    st.error(
        f"Dashboard could not be loaded: {exc}"
    )


# =========================================================
# INSPECTION HISTORY WITH SEARCH AND FILTER
# =========================================================

st.divider()

st.subheader("📋 Previous Inspection Records")

try:

    with get_connection() as conn:

        records = conn.execute(
            """
            SELECT
                inspection_date,
                road_location,
                area_name,
                total_damages,
                low_severity,
                medium_severity,
                high_severity,
                address
            FROM inspections
            ORDER BY rowid DESC
            """
        ).fetchall()

    if records:

        st.subheader("🔎 Search Inspections")

        search_text = st.text_input(
            "Search by road, area, address or date",
            placeholder="Enter a road name or area...",
            key="history_search",
        )

        severity_filter = st.selectbox(
            "Filter by Damage Severity",
            ["All", "Low", "Medium", "High"],
            key="history_severity_filter",
        )

        enable_date_filter = st.checkbox(
            "Enable Date Filter",
            key="enable_history_date_filter",
        )

        if enable_date_filter:

            from_date = st.date_input(
                "From Date",
                value=datetime.now().date(),
                key="history_from_date",
            )

            to_date = st.date_input(
                "To Date",
                value=datetime.now().date(),
                key="history_to_date",
            )

            valid_date_range = from_date <= to_date

            if not valid_date_range:

                st.error(
                    "From Date cannot be later than To Date."
                )

        else:

            valid_date_range = True
            from_date = None
            to_date = None

        filtered_records = []

        for row in records:

            date = row[0] or ""
            road = row[1] or ""
            area = row[2] or ""
            address = row[7] or ""

            search_match = (
                search_text.lower()
                in f"{date} {road} {area} {address}".lower()
            )

            if severity_filter == "All":

                severity_match = True

            elif severity_filter == "Low":

                severity_match = (row[4] or 0) > 0

            elif severity_filter == "Medium":

                severity_match = (row[5] or 0) > 0

            else:

                severity_match = (row[6] or 0) > 0

            date_match = True

            if enable_date_filter:

                if valid_date_range:

                    try:

                        inspection_datetime = datetime.strptime(
                            date,
                            "%d-%m-%Y %H:%M",
                        ).date()

                        date_match = (
                            from_date
                            <= inspection_datetime
                            <= to_date
                        )

                    except (ValueError, TypeError):

                        date_match = False

                else:

                    date_match = False

            if (
                search_match
                and severity_match
                and date_match
            ):

                filtered_records.append(row)

        st.subheader("📑 Inspection Results")

        st.write(
            f"Showing {len(filtered_records)} "
            f"of {len(records)} inspection records."
        )

        if filtered_records:

            history_data = [
                {
                    "Date": row[0],
                    "Road": row[1],
                    "Area": row[2],
                    "Total Damages": row[3],
                    "Low": row[4],
                    "Medium": row[5],
                    "High": row[6],
                    "Detected Address": row[7],
                }
                for row in filtered_records
            ]

            st.dataframe(
                history_data,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "No matching inspection records found."
            )

    else:

        st.info(
            "No inspection records available yet."
        )

except sqlite3.Error as exc:

    st.error(
        f"Could not read inspection history: {exc}"
    )


# =========================================================
# STEP 19 - INDIVIDUAL INSPECTION DETAILS
# =========================================================

st.divider()

st.title("🔍 Individual Inspection Details")

st.markdown(
    """
    Select a saved inspection record to view its complete
    road damage inspection information.
    """
)

try:

    with get_connection() as conn:

        detail_records = conn.execute(
            """
            SELECT
                id,
                inspection_date,
                road_location,
                area_name,
                total_damages,
                low_severity,
                medium_severity,
                high_severity,
                damage_categories,
                latitude,
                longitude,
                address
            FROM inspections
            ORDER BY rowid DESC
            """
        ).fetchall()

    if detail_records:

        inspection_options = {
            record[0]: record
            for record in detail_records
        }

        selected_id = st.selectbox(
            "Select Inspection Record",
            options=list(inspection_options.keys()),

            format_func=lambda inspection_id: (
                f"{inspection_options[inspection_id][2] or 'Unknown Road'}"
                f" | {inspection_options[inspection_id][1] or 'Unknown Date'}"
                f" | ID: {inspection_id[:8]}"
            ),

            key="individual_inspection_selector",
        )

        selected_record = inspection_options[selected_id]

        (
            inspection_id,
            inspection_date,
            road,
            area,
            total,
            low_count,
            medium_count,
            high_count,
            categories_json,
            latitude,
            longitude,
            address,
        ) = selected_record

        st.subheader("📋 Inspection Information")

        st.write(f"**Inspection ID:** {inspection_id}")

        col1, col2 = st.columns(2)

        with col1:

            st.write(
                f"**Inspection Date:** "
                f"{inspection_date or 'Not Available'}"
            )

            st.write(
                f"**Road Name:** "
                f"{road or 'Not Provided'}"
            )

            st.write(
                f"**Area / City:** "
                f"{area or 'Not Provided'}"
            )

        with col2:

            st.write(
                f"**Latitude:** "
                f"{latitude if latitude is not None else 'Not Provided'}"
            )

            st.write(
                f"**Longitude:** "
                f"{longitude if longitude is not None else 'Not Provided'}"
            )

        st.write(
            f"**Detected Address:** "
            f"{address or 'Not Provided'}"
        )

        st.divider()

        st.subheader("📊 Damage Summary")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Damages", total or 0)
        c2.metric("🟢 Low", low_count or 0)
        c3.metric("🟠 Medium", medium_count or 0)
        c4.metric("🔴 High", high_count or 0)

        st.divider()

        st.subheader("🛠️ Damage Category Details")

        try:

            categories = json.loads(
                categories_json or "{}"
            )

            if categories:

                category_data = [
                    {
                        "Damage Category": name.replace(
                            "_", " "
                        ).title(),

                        "Number of Damages": count,
                    }
                    for name, count in categories.items()
                ]

                st.dataframe(
                    category_data,
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.info(
                    "No damage category details available."
                )

        except (json.JSONDecodeError, TypeError):

            st.warning(
                "Could not read the damage category information."
            )

        # SELECTED INSPECTION MAP

        if (
            latitude is not None
            and longitude is not None
            and not (latitude == 0 and longitude == 0)
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):

            st.divider()

            st.subheader("📍 Selected Inspection Location")

            detail_map = folium.Map(
                location=[latitude, longitude],
                zoom_start=16,
            )

            folium.Marker(
                location=[latitude, longitude],
                tooltip=road or "Inspection Location",

                popup=(
                    f"Road: {html.escape(str(road or 'Unknown'))}"
                    f"<br>Area: {html.escape(str(area or 'Unknown'))}"
                ),

                icon=folium.Icon(
                    color="red",
                    icon="info-sign",
                ),
            ).add_to(detail_map)

            st_folium(
                detail_map,
                width=None,
                height=350,
                key="individual_inspection_map",
            )

        else:

            st.info(
                "GPS location is not available for this inspection."
            )

    else:

        st.info(
            "No saved inspection records available. "
            "Please complete and save an inspection first."
        )

except sqlite3.Error as exc:

    st.error(
        f"Could not load individual inspection details: {exc}"
    )

except Exception as exc:

    st.error(
        f"An error occurred while displaying inspection details: {exc}"
    )


# =========================================================
# ROAD DAMAGE MAP
# =========================================================

st.divider()

st.subheader("🗺️ Road Damage Location Map")

st.markdown(
    "This map displays saved inspection locations. "
    "Select a marker to view its inspection details."
)

try:

    with get_connection() as conn:

        map_records = conn.execute(
            """
            SELECT
                road_location,
                area_name,
                total_damages,
                low_severity,
                medium_severity,
                high_severity,
                latitude,
                longitude,
                inspection_date,
                address
            FROM inspections
            WHERE latitude IS NOT NULL
              AND longitude IS NOT NULL
              AND NOT (latitude = 0 AND longitude = 0)
            """
        ).fetchall()

    road_map = folium.Map(
        location=[13.0827, 80.2707],
        zoom_start=12,
    )

    valid_map_records = []

    for record in map_records:

        road = record[0] or "Unknown Road"
        area = record[1] or "Unknown Area"

        total = record[2] or 0
        low = record[3] or 0
        medium = record[4] or 0
        high = record[5] or 0

        lat, lon = record[6], record[7]

        date = record[8] or "Unknown Date"
        address = record[9] or "Not Provided"

        if (
            lat is None
            or lon is None
            or not (-90 <= lat <= 90)
            or not (-180 <= lon <= 180)
        ):

            continue

        valid_map_records.append(record)

        if high > 0:

            marker_color = "red"
            severity = "High"

        elif medium > 0:

            marker_color = "orange"
            severity = "Medium"

        else:

            marker_color = "green"
            severity = "Low"

        popup_html = f"""
        <div style="width:220px;">
            <h4>Road Inspection</h4>
            <b>Road:</b> {html.escape(str(road))}<br>
            <b>Area:</b> {html.escape(str(area))}<br>
            <b>Address:</b> {html.escape(str(address))}<br>
            <b>Date:</b> {html.escape(str(date))}<br>
            <hr>
            <b>Total Damages:</b> {total}<br>
            <b>Low:</b> {low}<br>
            <b>Medium:</b> {medium}<br>
            <b>High:</b> {high}<br>
            <b>Overall Severity:</b> {severity}
        </div>
        """

        folium.Marker(
            location=[lat, lon],

            popup=folium.Popup(
                popup_html,
                max_width=300,
            ),

            tooltip=f"{road} - {severity} Severity",

            icon=folium.Icon(
                color=marker_color,
                icon="warning",
                prefix="glyphicon",
            ),
        ).add_to(road_map)

    if valid_map_records:

        road_map.fit_bounds(
            [
                [row[6], row[7]]
                for row in valid_map_records
            ]
        )

        st.success(
            f"{len(valid_map_records)} saved inspection location(s) displayed."
        )

    else:

        st.info(
            "No GPS inspection locations saved yet. "
            "Save an inspection with valid coordinates "
            "to display a marker."
        )

    st_folium(
        road_map,
        width=None,
        height=550,
        key="road_damage_map",
    )

except Exception as exc:

    st.error(
        "The inspection map could not be displayed."
    )

    st.exception(exc)


# =========================================================
# STEP 20 - DELETE INSPECTION RECORDS
# =========================================================

st.divider()

st.header("🗑️ Delete Inspection Records")

try:

    with get_connection() as conn:

        delete_records = conn.execute(
            """
            SELECT id, inspection_date, road_location
            FROM inspections
            ORDER BY rowid DESC
            """
        ).fetchall()

    if delete_records:

        delete_options = {
            record[0]: record
            for record in delete_records
        }

        selected_delete_id = st.selectbox(
            "Select an inspection to delete",

            options=list(delete_options.keys()),

            format_func=lambda x: (
                f"{delete_options[x][2] or 'Unknown Road'}"
                f" - {delete_options[x][1] or 'Unknown Date'}"
            ),

            key="delete_inspection_select",
        )

        st.warning(
            "Deleting an inspection is permanent. "
            "The record cannot be recovered."
        )

        confirm_delete = st.checkbox(
            "I confirm that I want to delete this inspection.",
            key="confirm_delete_inspection",
        )

        if st.button(
            "🗑️ Delete Selected Inspection",
            disabled=not confirm_delete,
            key="delete_inspection_button",
        ):

            with get_connection() as conn:

                conn.execute(
                    "DELETE FROM inspections WHERE id = ?",
                    (selected_delete_id,),
                )

            st.success(
                "Inspection record deleted successfully!"
            )

            st.rerun()

    else:

        st.info(
            "No inspection records available to delete."
        )

except sqlite3.Error as exc:

    st.error(
        f"Database error while deleting inspection: {exc}"
    )


# =========================================================
# STEP 21 - EXPORT INSPECTION DATA TO CSV
# =========================================================

st.divider()

st.header("📥 Export Inspection Data")

try:

    with get_connection() as conn:

        export_records = conn.execute(
            """
            SELECT *
            FROM inspections
            ORDER BY rowid DESC
            """
        ).fetchall()

        export_columns = [
            description[0]
            for description in conn.execute(
                "SELECT * FROM inspections LIMIT 0"
            ).description
        ]

    if export_records:

        csv_buffer = io.StringIO()

        csv_writer = csv.writer(csv_buffer)

        csv_writer.writerow(export_columns)

        csv_writer.writerows(export_records)

        csv_data = csv_buffer.getvalue().encode("utf-8-sig")

        st.success(
            f"{len(export_records)} inspection records are ready to export."
        )

        st.download_button(
            label="📥 Download Inspection Data (CSV)",
            data=csv_data,
            file_name="road_damage_inspections.csv",
            mime="text/csv",
            key="download_inspection_csv",
        )

        st.subheader("📋 Export Preview")

        st.dataframe(
            [
                dict(zip(export_columns, record))
                for record in export_records
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No inspection records available to export."
        )

except Exception as exc:

    st.error(
        f"Error exporting inspection data: {exc}"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p>AI-Based Road Damage Detection &amp; Severity Analysis</p>
        <p>Powered by YOLOv11, OpenCV and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)
