import os

# ---- OpenMP fix for PyTorch / NumPy conflict on Windows ----
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import tempfile
import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
from pathlib import Path

st.set_page_config(page_title="YOLO Speed Estimator", layout="wide")

st.title("YOLO (Ultralytics) Car Detection + Tracking + Speed Estimation")
st.markdown(
    """
Upload your YOLO `.pt` model and a video. The app will run tracking and give a processed MP4 with bounding boxes and speed (km/h).
**Notes:** Processing can be slow without a GPU.
"""
)

# --- Sidebar controls ---
st.sidebar.header("Settings")
meters_per_pixel = st.sidebar.number_input("Meters per pixel", value=0.06, format="%.6f")
min_history = st.sidebar.slider("Track history length (frames)", 5, 300, 30)
confidence_thres = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.01)
use_local_paths = st.sidebar.checkbox("Use local file paths instead of uploads", value=False)

# --- Upload model & video ---
model_file = None
video_file = None

if use_local_paths:
    st.sidebar.info("Provide local filesystem paths (server must have access).")
    local_model_path = st.sidebar.text_input("Local model path (e.g. C:/models/best.pt)")
    local_video_path = st.sidebar.text_input("Local video path (e.g. C:/videos/input.mp4)")
    if local_model_path:
        if Path(local_model_path).exists():
            model_file = local_model_path
        else:
            st.sidebar.error("Local model path not found.")
    if local_video_path:
        if Path(local_video_path).exists():
            video_file = local_video_path
        else:
            st.sidebar.error("Local video path not found.")
else:
    uploaded_model = st.file_uploader("Upload YOLO `.pt` model", type=["pt"])
    uploaded_video = st.file_uploader(
        "Upload video (mp4, avi, etc.)",
        type=["mp4", "avi", "mov", "mkv"]
    )
    if uploaded_model is not None:
        # save to temp file
        tmp_model = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
        tmp_model.write(uploaded_model.read())
        tmp_model.flush()
        tmp_model.close()
        model_file = tmp_model.name
    if uploaded_video is not None:
        tmp_video = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(uploaded_video.name).suffix
        )
        tmp_video.write(uploaded_video.read())
        tmp_video.flush()
        tmp_video.close()
        video_file = tmp_video.name

st.markdown("---")

run_button = st.button("Start processing")

# Helper: load model (with feedback)
def load_yolo_model(model_path):
    st.info(f"Loading model from `{model_path}` ...")
    try:
        model = YOLO(model_path)
        st.success("Model loaded.")
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

# Main processing
if run_button:
    if not model_file or not video_file:
        st.error("Please provide both a model and a video (either upload or local path).")
    else:
        model = load_yolo_model(model_file)
        if model is None:
            st.stop()

        # Prepare video capture
        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            st.error("Cannot open the video file.")
            st.stop()

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_rate = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        output_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        output_path = output_temp.name
        output_temp.close()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, frame_rate, (frame_width, frame_height))

        # Placeholders
        progress_bar = st.progress(0)
        status_text = st.empty()
        preview = st.empty()

        # Tracking and speed storage
        track_history = defaultdict(lambda: [])
        average_speed_history = defaultdict(lambda: (0.0, 0))

        frame_idx = 0

        # Process frames
        try:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break

                # Run YOLO track (use confidence slider)
                results = model.track(
                    frame,
                    persist=True,
                    conf=confidence_thres
                )

                if len(results) > 0 and len(results[0].boxes) > 0:
                    boxes = results[0].boxes.xywh.cpu().numpy()  # center x, center y, w, h
                    ids = results[0].boxes.id.int().cpu().tolist()
                    annotated_frame = results[0].plot(conf=False, labels=False)  # BGR image
                else:
                    annotated_frame = frame.copy()
                    boxes = []
                    ids = []

                # Estimate speeds for each tracked box
                for box, track_id in zip(boxes, ids):
                    x, y, w, h = box
                    tx, ty = float(x), float(y)  # center
                    track = track_history[track_id]
                    track.append((tx, ty))
                    # limit history
                    if len(track) > min_history:
                        track.pop(0)

                    if len(track) > 1:
                        prev_x, prev_y = track[-2]
                        curr_x, curr_y = track[-1]
                        pixel_distance = np.sqrt(
                            (curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2
                        )
                        if pixel_distance < 0.9:
                            pixel_distance = 0.0

                        real_distance = pixel_distance * meters_per_pixel
                        time_interval = 1.0 / frame_rate
                        speed_mps = real_distance / time_interval
                        speed_kmph = speed_mps * 3.6

                        prev_avg, count = average_speed_history[track_id]
                        new_count = count + 1
                        new_avg = (prev_avg * count + speed_kmph) / new_count
                        average_speed_history[track_id] = (new_avg, new_count)

                        # draw text and rectangle
                        x1 = int(x - w / 2)
                        y1 = int(y - h / 2)
                        x2 = int(x + w / 2)
                        y2 = int(y + h / 2)
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
                        cv2.putText(
                            annotated_frame,
                            f"ID {track_id} | {new_avg:.2f} km/h",
                            (x1, max(y1 - 6, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),
                            2,
                        )
                    else:
                        # draw a simple rectangle for first-seen objects
                        x1 = int(x - w / 2)
                        y1 = int(y - h / 2)
                        x2 = int(x + w / 2)
                        y2 = int(y + h / 2)
                        cv2.rectangle(
                            annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 1
                        )

                # write frame to output
                out.write(annotated_frame)

                # show preview (convert BGR->RGB)
                rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                preview.image(rgb, channels="RGB", use_container_width=True)

                frame_idx += 1
                if total_frames > 0:
                    progress = int(frame_idx / total_frames * 100)
                else:
                    # approximate progress if count unknown
                    progress = min(99, int(frame_idx % 100))
                progress_bar.progress(progress)
                status_text.text(
                    f"Processing frame {frame_idx} / "
                    f"{total_frames if total_frames > 0 else 'unknown'}"
                )

            # finish
            cap.release()
            out.release()
            progress_bar.progress(100)
            status_text.success("Processing complete.")
            st.video(output_path)

            # Let user download the resulting file
            with open(output_path, "rb") as f:
                video_bytes = f.read()
                st.download_button(
                    label="Download processed video",
                    data=video_bytes,
                    file_name="processed_output_video.mp4",
                    mime="video/mp4",
                )
        except Exception as e:
            st.error(f"Error during processing: {e}")
            try:
                cap.release()
                out.release()
            except Exception:
                pass
