# app.py
import streamlit as st
import os
import shutil
import tempfile
import zipfile
import io
from pathlib import Path
from PIL import Image
import json

# Import your existing pipeline
# Make sure thumbnailer.py is in the same folder or importable (e.g. package)
try:
    from thumbnailer import process_video, ensure_dir
except Exception as e:
    st.error("Could not import pipeline from thumbnailer.py. Make sure thumbnailer.py is in the same folder.\n\n" + str(e))
    st.stop()

st.set_page_config(page_title="AI Thumbnail Generator", layout="wide")

st.title("AI Video Thumbnail Generator — Web App")
st.write("Upload a video or select from existing `videos/` folder, set options, then click **Generate**.")

# Ensure folders exist
base_dir = Path.cwd()
videos_dir = base_dir / "videos"
out_base = base_dir / "out"
videos_dir.mkdir(exist_ok=True)
out_base.mkdir(exist_ok=True)

# Sidebar options
with st.sidebar:
    st.header("Options")
    samples_per_video = st.slider("Samples per video", 10, 120, 30, step=5)
    show_metadata = st.checkbox("Show metadata JSON", value=True)
    title_text = st.text_input("Optional title text for thumbnails", "")
    keep_outputs = st.checkbox("Keep outputs in out/ (otherwise temporary)", value=True)

st.subheader("1) Choose video")

# List videos from videos_dir
existing = sorted([f.name for f in videos_dir.iterdir() if f.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")])
selected_existing = None
if existing:
    selected_existing = st.selectbox("Select existing video (from videos/)", ["(none)"] + existing)
else:
    st.info("No videos found in ./videos folder. Upload a new video below.")

uploaded_file = st.file_uploader("Or upload a video file (mp4/mov/mkv/avi)", type=["mp4","mov","mkv","avi"])

video_path = None
temp_video_path = None
if uploaded_file is not None:
    # Save uploaded file to temp location inside videos/
    safe_name = uploaded_file.name
    save_path = videos_dir / safe_name
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"Uploaded and saved to {save_path}")
    video_path = str(save_path)
elif selected_existing and selected_existing != "(none)":
    video_path = str(videos_dir / selected_existing)

if not video_path:
    st.stop()

st.markdown(f"**Selected video:** `{os.path.basename(video_path)}`")
st.markdown(f"**Samples per video:** {samples_per_video}")

generate_btn = st.button("Generate Thumbnails")

if generate_btn:
    # Prepare output dir
    video_name = Path(video_path).stem
    if keep_outputs:
        out_dir = out_base / video_name
        ensure_dir(str(out_dir))
    else:
        # temporary directory
        tmp = tempfile.mkdtemp(prefix="thumb_out_")
        out_dir = Path(tmp)

    st.info(f"Processing `{video_path}` → outputs will be in `{out_dir}`")
    placeholder = st.empty()

    try:
        with st.spinner("Running thumbnail generator (this may take a while)..."):
            outputs = process_video(video_path, str(out_dir), detector=None, samples_per_video=samples_per_video, title_text=title_text or None)
    except Exception as e:
        st.error("Processing failed:\n\n" + str(e))
        raise

    # Show results
    st.success("Thumbnail generation complete.")
    # Collect images
    image_files = sorted([p for p in out_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    meta_file = out_dir / f"{video_name}_meta.json"
    if meta_file.exists():
        meta_data = json.loads(meta_file.read_text())
    else:
        meta_data = None

    # Display thumbnails in grid
    st.subheader("Generated thumbnails and comparisons")
    cols = st.columns(3)
    idx = 0
    for img_path in image_files:
        # show 3 per row
        col = cols[idx % 3]
        with col:
            st.image(Image.open(img_path), caption=img_path.name, use_column_width=True)
        idx += 1
        if idx % 3 == 0:
            cols = st.columns(3)

    # Metadata display
    if show_metadata and meta_data:
        st.subheader("Metadata (JSON)")
        st.json(meta_data)

    # Provide ZIP download
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
        for f in out_dir.rglob("*"):
            if f.is_file():
                # Write files with relative name inside zip
                arcname = os.path.join(video_name, os.path.relpath(f, out_dir))
                zipf.write(f, arcname=arcname)
    zip_buffer.seek(0)

    st.download_button(
        label="Download all outputs (.zip)",
        data=zip_buffer,
        file_name=f"{video_name}_thumbnails.zip",
        mime="application/zip"
    )

    if not keep_outputs:
        st.info("Cleaning up temporary outputs...")
        try:
            shutil.rmtree(out_dir)
            st.success("Temporary outputs removed.")
        except Exception as e:
            st.warning("Could not remove temp outputs: " + str(e))

st.markdown("---")
st.write("Notes:")
st.write("- For faster detection with YOLO, install `ultralytics` and run with GPU if available.")
st.write("- Large videos may take time; adjust `samples_per_video` to reduce processing time.")
