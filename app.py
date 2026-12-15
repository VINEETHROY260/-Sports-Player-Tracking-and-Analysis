"""Streamlit web UI for the Sports Person Tracking System."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from main import load_config, run_tracking, setup_logging

st.set_page_config(
    page_title="Sports Person Tracking System",
    page_icon="⚽",
    layout="wide",
)

st.title("Sports Person Tracking System")
st.caption("YOLO + ByteTrack + ResNet50 Re-ID + Camera Motion Compensation")

cfg_base = load_config(str(Path(__file__).parent / "config.yaml"))

with st.sidebar:
    st.header("Input Source")
    input_mode = st.radio(
        "Source Type", ["Upload Video", "URL / RTSP / YouTube"], horizontal=True
    )
    uploaded_file = None
    url_source = ""
    if input_mode == "Upload Video":
        uploaded_file = st.file_uploader(
            "Choose a sports video", type=["mp4", "mov", "avi", "mkv", "webm"]
        )
    else:
        url_source = st.text_input(
            "Stream / YouTube URL", placeholder="https://youtube.com/watch?v=..."
        )

    st.header("Model & Tracker")
    model_choice = st.selectbox(
        "YOLO Model",
        [
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt",
            "yolo11l.pt",
            "yolo11x.pt",
            "yolov8n.pt",
            "yolov8s.pt",
            "yolov8m.pt",
        ],
        index=2,
    )
    device_choice = st.selectbox("Device", ["auto", "cuda", "mps", "cpu"], index=0)
    conf_thresh = st.slider("Base Detection Confidence", 0.05, 0.70, 0.15, 0.05)
    high_conf_thresh = st.slider("Stage-1 High Confidence", 0.25, 0.90, 0.50, 0.05)
    use_reid = st.checkbox("Enable ResNet50 Re-ID", value=True)
    use_cmc = st.checkbox("Enable Camera Motion Compensation", value=True)
    frame_skip = st.number_input("Frame Skip", min_value=1, max_value=10, value=1)

    st.header("Teams & Analytics")
    team_opt = st.selectbox(
        "Team Clustering", ["Off", "2 Teams", "3 Clusters (2 Teams + Ref)"]
    )
    field_preset = st.selectbox(
        "Field Preset",
        ["None", "football", "basketball", "tennis", "kabaddi", "cricket"],
    )
    show_minimap = st.checkbox("Overlay 2D Minimap", value=False)
    run_btn = st.button("Run Tracking", type="primary", use_container_width=True)

if run_btn:
    source_str = ""
    temp_dir = None

    if input_mode == "Upload Video":
        if uploaded_file is None:
            st.error("Please upload a video file first.")
            st.stop()
        temp_dir = tempfile.TemporaryDirectory()
        tmp_video = Path(temp_dir.name) / uploaded_file.name
        tmp_video.write_bytes(uploaded_file.read())
        source_str = str(tmp_video)
    else:
        if not url_source.strip():
            st.error("Please enter a stream or YouTube URL.")
            st.stop()
        source_str = url_source.strip()

    cfg = copy.deepcopy(cfg_base)
    cfg["device"] = device_choice
    cfg["detector"]["model_path"] = model_choice
    cfg["detector"]["conf_thresh"] = float(conf_thresh)
    cfg["tracker"]["high_conf_thresh"] = float(high_conf_thresh)
    cfg["reid"]["enabled"] = bool(use_reid)
    cfg["camera_motion"]["enabled"] = bool(use_cmc)
    cfg["video"]["frame_skip"] = int(frame_skip)
    cfg["analytics"]["minimap"]["enabled"] = bool(show_minimap)

    if team_opt == "2 Teams":
        cfg["team_classifier"]["enabled"] = True
        cfg["team_classifier"]["num_teams"] = 2
    elif team_opt.startswith("3"):
        cfg["team_classifier"]["enabled"] = True
        cfg["team_classifier"]["num_teams"] = 3
    else:
        cfg["team_classifier"]["enabled"] = False

    cfg["analytics"]["field_preset"] = None if field_preset == "None" else field_preset
    out_dir = Path(cfg["output"]["dir"])

    setup_logging("INFO")
    progress_bar = st.progress(0.0, text="Initializing models...")
    preview_slot = st.empty()

    def _on_frame(done: int, total: int | None, frame_bgr) -> None:
        if total and total > 0:
            progress_bar.progress(
                min(1.0, done / float(total)),
                text=f"Processed frame {done}/{total}",
            )
        if done % 5 == 0 or done == 1:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            preview_slot.image(rgb, caption=f"Frame {done}", use_container_width=True)

    with st.spinner("Running sports tracker..."):
        result = run_tracking(
            source=source_str,
            cfg=cfg,
            show=False,
            progress_callback=_on_frame,
        )

    if temp_dir is not None:
        temp_dir.cleanup()

    progress_bar.progress(1.0, text="Tracking complete!")
    st.success(
        f"Processed {result['frames_processed']} frames | "
        f"Unique players tracked: {result['summary'].get('total_unique_players', 0)}"
    )

    tab_video, tab_stats, tab_heatmaps = st.tabs(
        ["Annotated Video", "Player Analytics", "Heatmaps"]
    )

    with tab_video:
        video_path = Path(result["artifacts"].get("video", out_dir / "annotated.mp4"))
        if video_path.exists():
            st.video(str(video_path))
            st.download_button(
                "Download Annotated Video",
                data=video_path.read_bytes(),
                file_name=video_path.name,
                mime="video/mp4",
            )
        else:
            st.warning("Annotated video was not generated.")

    with tab_stats:
        players = result["summary"].get("players", {})
        if players:
            df_stats = pd.DataFrame(list(players.values()))
            st.dataframe(df_stats, use_container_width=True)
        csv_path = Path(result["artifacts"].get("csv", out_dir / "tracks.csv"))
        json_path = Path(result["artifacts"].get("json", out_dir / "stats.json"))
        col1, col2 = st.columns(2)
        if csv_path.exists():
            col1.download_button(
                "Download tracks.csv",
                data=csv_path.read_bytes(),
                file_name="tracks.csv",
                mime="text/csv",
            )
        if json_path.exists():
            col2.download_button(
                "Download stats.json",
                data=json_path.read_bytes(),
                file_name="stats.json",
                mime="application/json",
            )

    with tab_heatmaps:
        hm_list = result["artifacts"].get("heatmaps", [])
        if hm_list:
            cols = st.columns(2)
            for idx, hm in enumerate(hm_list[:10]):
                cols[idx % 2].image(hm, caption=Path(hm).name, use_container_width=True)
        else:
            st.info("No heatmaps generated.")
