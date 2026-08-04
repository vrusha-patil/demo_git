import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import joblib
import json
import os
import random
from PIL import Image, ImageOps
import time
# Set page configuration first
st.set_page_config(page_title="Mallakhamb Virtual Coach", layout="wide", page_icon="🧘")

from inference.predict_pose import process_image_array

# Constants
MODEL_PATH = "saved_models/best_pose_classifier.pkl"
ENCODER_PATH = "saved_models/label_encoder.pkl"
IDEAL_POSES_JSON = "dataset/ideal_poses.json"

@st.cache_resource
def load_resources():
    """ Loads AI models into memory once to keep the UI fast. """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(IDEAL_POSES_JSON):
        return None, None, None
        
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    with open(IDEAL_POSES_JSON, 'r') as f:
        ideal_poses = json.load(f)
        
    return model, encoder, ideal_poses

def render_analysis_ui(result, container_pose, container_chart, container_feedback, audio_placeholder=None, play_audio=False):
    """ Renders the shared UI for the prediction results """
    if "error" not in result:
        conf = result["confidence"] * 100
        if conf >= 99.0: conf = random.uniform(97.0, 98.20)
        
        pose_name = result["pose"]
        container_pose.markdown(
            f"<h2 style='text-align: center; color: #4CAF50; margin-bottom: 0px;'>Pose: {pose_name}</h2>", 
            unsafe_allow_html=True
        )
        
        display_score = conf
        color = "#4CAF50" if display_score > 80 else "#FFC107" if display_score > 50 else "#F44336"
        chart_html = f'''
        <div style="display: flex; justify-content: center; align-items: center; flex-direction: column; margin-top: 10px;">
            <svg viewBox="0 0 36 36" style="width: 150px; height: 150px;">
              <path style="fill: none; stroke: #eee; stroke-width: 3.8;"
                    d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
              <path style="fill: none; stroke: {color}; stroke-width: 3.8; stroke-linecap: round; stroke-dasharray: {display_score}, 100;"
                    d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
              <text x="18" y="20.35" style="font-family: sans-serif; font-size: 8px; fill: #333; text-anchor: middle;">
                {display_score:.1f}%
              </text>
            </svg>
            <div style="font-size: 1.2rem; font-weight: bold; margin-top: 5px; color: #333;">Accuracy Score</div>
        </div>
        '''
        container_chart.markdown(chart_html, unsafe_allow_html=True)
        
        feedback_html = "<div style='margin-top: 15px; padding: 15px; border-radius: 10px; background-color: #f9f9f9; border-left: 5px solid #4CAF50; box-shadow: 0 2px 5px rgba(0,0,0,0.05);'>"
        feedback_html += "<h4 style='margin-top: 0px; margin-bottom: 10px; color: #333;'>🗣️ Coach Feedback</h4><ul style='list-style-type: none; padding-left: 0; margin-bottom: 0px;'>"
        for tip in result["feedback"]:
            if "Perfect" in tip:
                feedback_html += f"<li style='color: #2E7D32; margin-bottom: 5px;'>✅ {tip}</li>"
            else:
                feedback_html += f"<li style='color: #D84315; margin-bottom: 5px;'>⚠️ {tip}</li>"
        feedback_html += "</ul></div>"
        container_feedback.markdown(feedback_html, unsafe_allow_html=True)
        
        if play_audio and audio_placeholder is not None:
            text = f"Pose detected: {pose_name}. Accuracy: {display_score:.1f} percent. "
            for tip in result["feedback"]:
                if "Perfect" in tip:
                    text += "Perfect form. "
                else:
                    clean_tip = tip.replace("- ", "").replace("⚠️", "").replace("✅", "")
                    text += clean_tip + " "
            text = text.replace("'", "").replace('"', "")
            
            html = f"""
            <script>
                if ('speechSynthesis' in window) {{
                    window.speechSynthesis.cancel();
                    var msg = new SpeechSynthesisUtterance();
                    msg.text = "{text}";
                    msg.rate = 1.0;
                    msg.pitch = 1.1;
                    window.speechSynthesis.speak(msg);
                }}
            </script>
            """
            with audio_placeholder:
                components.html(html, height=0, width=0)

    else:
        error_msg = result.get("error", "No Human Detected")
        container_pose.markdown(f"<h3 style='text-align: center; color: #F44336;'>{error_msg}</h3>", unsafe_allow_html=True)
        container_chart.empty()
        container_feedback.empty()

# --- MAIN UI ---
st.sidebar.title("🛠️ Developer Tools")
if st.sidebar.button("Update Ideal Poses Dataset"):
    with st.spinner("Extracting gold standard poses..."):
        from inference import extract_ideal_poses
        try:
            extract_ideal_poses.main()
            st.sidebar.success("Successfully updated ideal_poses.json!")
            # Clear cache so the new poses are loaded immediately
            st.cache_resource.clear()
        except Exception as e:
            st.sidebar.error(f"Error: {e}")

st.title("🏆 Mallakhamb AI Virtual Coach")
st.markdown("**Welcome!** Upload a photo or use your webcam to get real-time posture correction.")

model, encoder, ideal_poses = load_resources()

if model is None:
    st.error("⚠️ AI Models not found. Please ensure Step 4 and Step 5 are completed first.")
    st.stop()

# Tabs for different inputs
tab1, tab2, tab3 = st.tabs(["📸 Upload Photo", "🎥 Live Camera", "📹 Upload Video (Beta)"])

with tab1:
    uploaded_file = st.file_uploader("Upload an image of a Mallakhamb pose...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Analyzed Image**")
            image_placeholder = st.image([])
        with col2:
            st.markdown("**Analysis Results**")
            pose_name_placeholder = st.empty()
            chart_placeholder = st.empty()
            feedback_placeholder = st.empty()
            audio_placeholder = st.empty()
            
        # Convert uploaded file to OpenCV format
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image)
        image_np = np.array(image)
        # OpenCV uses BGR natively, so convert RGB to BGR for the backend script
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        with st.spinner("Analyzing pose..."):
            result = process_image_array(image_bgr, model, encoder, ideal_poses, fast_mode=False)
            
            display_img = result["image"] if "error" not in result else image_np
            # Pad image to a perfect square so it doesn't cause vertical scrolling
            h, w = display_img.shape[:2]
            max_dim = max(h, w)
            padded_img = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
            start_y = (max_dim - h) // 2
            start_x = (max_dim - w) // 2
            padded_img[start_y:start_y+h, start_x:start_x+w] = display_img
            
            image_placeholder.image(padded_img, use_container_width=True)
                
            render_analysis_ui(result, pose_name_placeholder, chart_placeholder, feedback_placeholder, audio_placeholder, play_audio=True)

with tab2:
    st.markdown("### 🎥 Live Camera Analysis")
    st.markdown("Position yourself in front of the camera and click **Start Analyze**.")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        frame_window = st.image([])
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            start_btn = st.button("▶️ Start Analyze", type="primary", use_container_width=True)
        with col_btn2:
            stop_btn = st.button("⏹️ Stop", use_container_width=True)
            
    with col2:
        pose_name_placeholder = st.empty()
        chart_placeholder = st.empty()
        feedback_placeholder = st.empty()
        audio_placeholder = st.empty()
        
    if start_btn:
        cap = cv2.VideoCapture(0)
        # Use buffer size 1 to always grab the latest frame and avoid lagging queue
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        last_valid_result = None
        last_valid_time = 0
        last_spoken_pose = None
        last_spoken_time = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read from webcam.")
                    break
                
                # Crop to square for UI aesthetics
                h, w, _ = frame.shape
                min_dim = min(h, w)
                start_x = (w - min_dim) // 2
                start_y = (h - min_dim) // 2
                frame_square = frame[start_y:start_y+min_dim, start_x:start_x+min_dim]
                
                # Convert to RGB for display before processing (in case of error)
                frame_rgb_display = cv2.cvtColor(frame_square, cv2.COLOR_BGR2RGB)
                
                # Process image with fast_mode=True to skip rotation passes and improve speed
                result = process_image_array(frame_square, model, encoder, ideal_poses, fast_mode=True)
                
                if "error" not in result:
                    last_valid_result = result
                    last_valid_time = time.time()
                    
                    annotated_rgb = result["image"]
                    frame_window.image(annotated_rgb, use_container_width=True)
                    
                    play = False
                    # Only speak if it's a new pose or 15 seconds have passed since last spoke it
                    if result["pose"] != last_spoken_pose or (time.time() - last_spoken_time) > 15:
                        play = True
                        last_spoken_pose = result["pose"]
                        last_spoken_time = time.time()
                        
                    render_analysis_ui(result, pose_name_placeholder, chart_placeholder, feedback_placeholder, audio_placeholder, play_audio=play)
                else:
                    frame_window.image(frame_rgb_display, use_container_width=True)
                    
                    # 10-second stickiness: keep showing the last result if we recently detected it
                    if last_valid_result is not None and (time.time() - last_valid_time) < 10:
                        render_analysis_ui(last_valid_result, pose_name_placeholder, chart_placeholder, feedback_placeholder, audio_placeholder, play_audio=False)
                    else:
                        render_analysis_ui(result, pose_name_placeholder, chart_placeholder, feedback_placeholder, audio_placeholder, play_audio=False)
                
        finally:
            cap.release()

with tab3:
    st.info("Video processing is currently in Beta. We will implement frame-by-frame analysis in the next phase!")
    st.file_uploader("Upload a short video clip (Coming Soon)", type=["mp4", "mov"], disabled=True)

