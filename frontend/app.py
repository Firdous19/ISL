import streamlit as st
import cv2
import sys
import os
import time
import pyttsx3
from textblob import TextBlob
from threading import Thread

# Fix path to allow importing backend
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
try:
    from predictor import ISLPredictor
except ImportError:
    st.error("Backend files not found. Please make sure predictor.py exists.")

MODEL_PATH = os.path.join('..', 'backend', 'isl_model.h5')
LABEL_PATH = os.path.join('..', 'backend', 'label_encoder.pkl')

st.set_page_config(page_title="ISL Smart Communicator", layout="wide", page_icon="🗣️")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .stApp { background: #0E1117; color: white; }
    .word-box {
        background: #1E1E1E; border: 2px solid #4CAF50; 
        border-radius: 10px; padding: 20px; font-size: 30px; 
        text-align: center; color: #4CAF50; font-weight: bold;
        box-shadow: 0 0 15px rgba(76, 175, 80, 0.3);
    }
    .sentence-box {
        background: #262730; border-radius: 10px; padding: 15px;
        font-size: 20px; color: #FFF; margin-top: 10px; border: 1px solid #444;
    }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE ---
if 'sentence' not in st.session_state:
    st.session_state.sentence = ""
if 'current_word' not in st.session_state:
    st.session_state.current_word = ""

# --- TEXT TO SPEECH ---
def speak_text(text):
    def _speak():
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except:
            pass
    thread = Thread(target=_speak)
    thread.start()

@st.cache_resource
def load_model():
    return ISLPredictor(MODEL_PATH, LABEL_PATH)

try:
    predictor = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    predictor = None

# --- SIDEBAR SETTINGS ---
with st.sidebar:
    st.title("⚙️ Sensitivity")
    # Lower this if it's not detecting
    CONF_THRESHOLD = st.slider("Confidence Threshold", 0.0, 1.0, 0.55, 0.05, help="Minimum confidence to accept a sign.")
    # Lower this to make typing faster
    STABILITY_FRAMES = st.slider("Stability Frames", 5, 30, 10, help="How many frames to hold the sign.")

st.title("🗣️ ISL Smart Word Recognition")

col_cam, col_text = st.columns([2, 1])

# --- UI LAYOUT ---
with col_text:
    st.markdown("### 📝 Text Construction")
    
    st.markdown("Current Word:")
    # Placeholder for dynamic updates
    word_placeholder = st.empty()
    
    st.markdown("---")
    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    
    # We use empty containers for buttons to handle logic inside the loop if needed, 
    # but Streamlit buttons cause reruns. We handle state below.
    with col_btn1:
        add_space = st.button("Add Space")
    with col_btn2:
        clear_all = st.button("Clear All")
    with col_btn3:
        speak = st.button("🔊 Speak")
    with col_btn4:
        clear_curr = st.button("Clear word")


    st.markdown("### 📜 Full Sentence")
    # Placeholder for the sentence
    sentence_placeholder = st.empty()

# Handle Button Logic (State Updates)
if add_space:
    if st.session_state.current_word:
        blob = TextBlob(st.session_state.current_word)
        # strict=False allows correction, but sometimes changes names. Use with caution.
        # corrected = str(blob.correct()) 
        corrected = st.session_state.current_word # simple append
        st.session_state.sentence += corrected + " "
        st.session_state.current_word = ""

if clear_all:
    st.session_state.sentence = ""
    st.session_state.current_word = ""

if speak:
    speak_text(st.session_state.sentence)
    
if clear_curr:
    st.session_state.current_word = ""

# Initial Render of Text Areas
word_html = f"<div class='word-box'>{st.session_state.current_word if st.session_state.current_word else '...'}</div>"
word_placeholder.markdown(word_html, unsafe_allow_html=True)
sentence_placeholder.markdown(f"<div class='sentence-box'>{st.session_state.sentence}</div>", unsafe_allow_html=True)

with col_cam:
    run = st.checkbox("Start Communication Mode", value=False)
    frame_window = st.image([])

# --- VARIABLES ---
last_pred = None
consecutive_frames = 0

if run and predictor:
    camera = cv2.VideoCapture(0)
    
    while run:
        ret, frame = camera.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        
        # Predict
        processed_frame, label, conf = predictor.predict(frame)
        
        # --- LOGIC ---
        # Ignore "..." or "Waiting" (No hand detected)
        valid_sign = label not in ["...", "Waiting..."]
        
        if valid_sign and conf > CONF_THRESHOLD:
            if label == last_pred:
                consecutive_frames += 1
            else:
                consecutive_frames = 0
                last_pred = label
            
            # Progress Bar Visual on Video
            progress = min(consecutive_frames / STABILITY_FRAMES, 1.0)
            
            # Draw Green Loading Bar
            h, w, _ = processed_frame.shape
            cv2.rectangle(processed_frame, (50, h-40), (int(50 + 200 * progress), h-20), (0, 255, 0), -1)
            cv2.rectangle(processed_frame, (50, h-40), (250, h-20), (255, 255, 255), 2)
            cv2.putText(processed_frame, f"Next: {label}", (50, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # If threshold reached, add letter
            if consecutive_frames == STABILITY_FRAMES:
                if label == "Space": 
                    st.session_state.sentence += st.session_state.current_word + " "
                    st.session_state.current_word = ""
                elif label == "Del" or label == "Delete":
                    st.session_state.current_word = st.session_state.current_word[:-1]
                elif label == "Nothing":
                    pass # Ignore 'Nothing' class if it exists
                else:
                    st.session_state.current_word += label
                
                # Reset
                consecutive_frames = 0
                
                # Update the UI *immediately* using placeholders
                word_html = f"<div class='word-box'>{st.session_state.current_word}</div>"
                word_placeholder.markdown(word_html, unsafe_allow_html=True)
                
                sentence_placeholder.markdown(f"<div class='sentence-box'>{st.session_state.sentence}</div>", unsafe_allow_html=True)
        else:
            consecutive_frames = 0
            
        # Display Video
        frame_window.image(processed_frame, channels="BGR")

    camera.release()