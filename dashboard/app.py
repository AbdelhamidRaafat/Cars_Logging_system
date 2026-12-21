
from pathlib import Path

import streamlit as st


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "data" / "captures" / "logs"


st.set_page_config(
    page_title="Park Logging Dashboard",
    page_icon="🚗",
    layout="wide"
)


def load_vehicle_logs():
    records = []

    if not LOGS_DIR.exists():
        return records

    for text_file in sorted(LOGS_DIR.glob("*.txt")):
        image_file = text_file.with_suffix(".jpg")

        if not image_file.exists():
            continue

        plate_number = text_file.read_text(
            encoding="utf-8"
        ).strip()

        records.append({
            "id": text_file.stem,
            "plate": plate_number,
            "image": image_file
        })

    return records


# Header
st.title("🚗 Park Logging System")
st.caption("License Plate Recognition & Vehicle Logs")

st.divider()

# Load records
records = load_vehicle_logs()

# Statistics
total_vehicles = len(records)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Logged Plates", total_vehicles)

with col2:
    st.metric("Captured Images", total_vehicles)

st.divider()

# Search
st.subheader("Vehicle Records")

search = st.text_input(
    "Search by license plate",
    placeholder="Enter plate number..."
).strip().lower()

filtered_records = [
    record for record in records
    if search in record["plate"].lower()
]

# Refresh
if st.button("🔄 Refresh Records"):
    st.rerun()

# Display records
if not filtered_records:
    st.info("No matching vehicle records found.")

else:
    columns = st.columns(3)

    for index, record in enumerate(filtered_records):
        with columns[index % 3]:
            st.image(
                str(record["image"]),
                use_container_width=True
            )

            st.subheader(record["plate"])

            st.caption(f"Record: {record['id']}")

            with st.expander("View details"):
                st.write("**Plate number:**", record["plate"])
                st.write("**Image:**", record["image"].name)
                st.write("**Text file:**", f"{record['id']}.txt")
