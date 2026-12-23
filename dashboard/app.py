import sys
import uuid
from pathlib import Path

import streamlit as st


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from src.main import main as process_video


CAPTURES_DIR = PROJECT_ROOT / "data" / "captures"
LOGS_DIR = CAPTURES_DIR / "logs"
PROCESSED_DIR = CAPTURES_DIR / "processed"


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


# Video Upload
st.header("🎥 Upload & Process Video")

uploaded_video = st.file_uploader(
    "Choose a video",
    type=["mp4", "avi", "mov"]
)


if uploaded_video is not None:

    st.video(uploaded_video)

    if st.button("▶️ Process Video", type="primary"):

        session_id = uuid.uuid4().hex[:8]

        session_dir = PROCESSED_DIR / f"session_{session_id}"

        session_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        video_path = session_dir / uploaded_video.name

        video_path.write_bytes(
            uploaded_video.getvalue()
        )

        try:

            with st.spinner(
                "Processing video... Please wait."
            ):

                result = process_video(
                    video_path=video_path,
                    output_dir=session_dir
                )

            st.session_state["processing_result"] = result

            st.success("Video processing completed!")

        except Exception as error:

            st.error(f"Processing failed: {error}")


# Display processing results
if "processing_result" in st.session_state:

    result = st.session_state["processing_result"]

    st.divider()

    st.subheader("Processed Video")

    st.video(result["output_video"])

    st.metric(
        "Recognized Vehicles",
        result["total_vehicles"]
    )

    st.metric(
        "Processed Frames",
        result["frames_processed"]
    )

    st.subheader("Recognized License Plates")

    plates = result["recognized_plates"]

    if plates:

        for index, plate in enumerate(plates, start=1):

            with st.container(border=True):

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.write(f"**Plate {index}**")
                    st.write(plate["plate"])

                with col2:
                    st.write("**OCR Confidence**")
                    st.write(
                        f"{plate['confidence']:.2%}"
                    )

                with col3:
                    st.write("**Track ID**")
                    st.write(plate["track_id"])

    else:

        st.info("No license plates were recognized.")


st.divider()


# Existing Vehicle Records
st.header("Vehicle Records")

records = load_vehicle_logs()

total_vehicles = len(records)

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Logged Plates", total_vehicles)

with col2:
    st.metric("Captured Images", total_vehicles)


st.divider()


# Search
st.subheader("Search Vehicle Records")

search = st.text_input(
    "Search by license plate",
    placeholder="Enter plate number..."
).strip().lower()


filtered_records = [
    record for record in records
    if search in record["plate"].lower()
]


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

                st.write(
                    "**Plate number:**",
                    record["plate"]
                )

                st.write(
                    "**Image:**",
                    record["image"].name
                )

                st.write(
                    "**Text file:**",
                    f"{record['id']}.txt"
                )