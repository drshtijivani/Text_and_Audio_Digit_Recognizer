import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import os
import string

# Try importing speech recognition (Handle case where dependencies aren't installed)
try:
    import speech_recognition as sr
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False

# Set page config
st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="🔢")

# --- Helper Functions ---

@st.cache_resource
def load_model():
    """Load the trained model from disk."""
    try:
        model = tf.keras.models.load_model('digit_recog_model.keras')
        return model
    except Exception as e:
        st.error(f"Error loading model. Make sure you ran 'train_model.py' first! \nError: {e}")
        return None

def preprocess_single_digit(digit_img):
    """
    Takes a cropped binary image of a single digit and applies 
    the smart centering logic (resize to 20x20, center in 28x28).
    """
    # Prepare a blank 28x28 black canvas
    processed_img = np.zeros((28, 28), dtype=np.uint8)
    
    h, w = digit_img.shape
    
    # Resize logic to fit within 20x20 (leaving 4px padding) while keeping aspect ratio
    if w > h:
        new_w = 20
        new_h = int(h * (20 / w))
    else:
        new_h = 20
        new_w = int(w * (20 / h))
        
    # Ensure dimensions are at least 1 pixel
    new_w = max(1, new_w)
    new_h = max(1, new_h)
        
    # Resize the digit
    try:
        resized_digit = cv2.resize(digit_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except Exception:
        return np.zeros((28, 28, 1), dtype='float32')
        
    # Calculate centering offsets
    x_offset = 4 + (20 - new_w) // 2
    y_offset = 4 + (20 - new_h) // 2
    
    # Place digit on canvas
    processed_img[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_digit
    
    # Normalize and Reshape
    final_img = processed_img.astype('float32') / 255.0
    final_img = final_img.reshape(28, 28, 1)
    return final_img

def get_digits_from_image(image_input, is_canvas=False):
    """
    1. Preprocess full image (Gray, Invert, Threshold)
    2. Find Contours (individual digits)
    3. Sort left-to-right
    4. Extract and process each digit
    Returns: Batch of images (N, 28, 28, 1)
    """
    # Convert PIL Image to numpy array if it isn't already
    if isinstance(image_input, Image.Image):
        img = np.array(image_input)
    else:
        img = image_input

    # 1. Convert to grayscale
    if len(img.shape) > 2:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Handle Color Inversion (Ensure White text on Black background)
    if not is_canvas:
        corners = [img[0,0], img[0,-1], img[-1,0], img[-1,-1]]
        if np.mean(corners) > 127:
            img = cv2.bitwise_not(img)

    # 3. Threshold to strictly black/white
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    
    # 4. Dilate to connect broken strokes and thicken lines
    # Reduced kernel size to prevents merging of digits that are drawn close together
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    # 5. Find Contours
    # RETR_EXTERNAL gets the outer contours (digits)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_images = []
    
    if contours:
        # Sort contours from left to right (based on x-coordinate)
        contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
        
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            
            # Filter small noise (dots/specks) - lower threshold to catch smaller/fainter last digits
            if w * h < 50: 
                continue
            
            # Additional filter: Ignore lines that are too thin to be digits
            if w < 3 or h < 3:
                continue
                
            # Crop the digit from the DILATED image
            # Add a small padding (1px) to ensure we capture the full edge of the stroke
            pad = 1
            y_start = max(0, y - pad)
            y_end = min(dilated.shape[0], y + h + pad)
            x_start = max(0, x - pad)
            x_end = min(dilated.shape[1], x + w + pad)
            
            digit_crop = dilated[y_start:y_end, x_start:x_end]
            
            # Process this specific digit
            processed = preprocess_single_digit(digit_crop)
            digit_images.append(processed)
            
    # If no contours found (or all filtered out), return None
    if not digit_images:
        return None
        
    return np.array(digit_images)

def process_voice_input():
    """
    Listens to microphone and returns text digits.
    """
    if not SPEECH_AVAILABLE:
        st.error("Speech Recognition libraries not found. Please install `SpeechRecognition` and `pyaudio`.")
        return None

    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    
    # Explicitly try to handle microphone connection errors
    try:
        # We don't specify device_index to let it pick default, but we catch errors if it fails
        with sr.Microphone() as source:
            status_placeholder = st.empty()
            
            # 1. Calibration Phase
            status_placeholder.info("⏳ Calibrating background noise... (1s)")
            recognizer.adjust_for_ambient_noise(source, duration=1.0)
            
            # 2. Listening Phase
            status_placeholder.info("🎙️ Listening... Speak digits (e.g., 'One Two Three')")
            
            try:
                # Timeout: wait 5s for speech to start
                # Phrase limit: stop listening 10s after speech starts
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
                status_placeholder.info("Processing audio...")
                
                # Use Google Web Speech API
                text = recognizer.recognize_google(audio, language='en-US')
                return text
                
            except sr.WaitTimeoutError:
                status_placeholder.warning("Listening timed out. No speech detected within 5 seconds.")
                return None
            except sr.UnknownValueError:
                status_placeholder.error("Could not understand audio. Please speak clearly.")
                return None
            except sr.RequestError as e:
                status_placeholder.error(f"API Error: {e}")
                return None
                
    except OSError as e:
        # This catches "No Default Input Device Available" usually caused by missing PyAudio or mic issues
        st.error(f"Microphone Error: {e}")
        st.warning("Try installing PyAudio: `pip install pipwin && pipwin install pyaudio` (Windows) or `brew install portaudio && pip install pyaudio` (Mac)")
        return None
    except Exception as e:
        st.error(f"Unexpected Audio Error: {e}")
        return None

def text_to_digits(text):
    """
    Converts recognized text words to digit string.
    e.g. "one two three" -> "123"
    """
    # Expanded map for homophones and common misrecognitions
    word_map = {
        'zero': '0', 'hero': '0', 'oh': '0',
        'one': '1', 'won': '1', 'on': '1',
        'two': '2', 'to': '2', 'too': '2',
        'three': '3', 'tree': '3', 'free': '3',
        'four': '4', 'for': '4', 'fore': '4',
        'five': '5', 'hive': '5',
        'six': '6', 'sex': '6',
        'seven': '7',
        'eight': '8', 'ate': '8',
        'nine': '9', 'none': '9', 'night': '9'
    }
    
    # Remove punctuation
    clean_text = text.translate(str.maketrans('', '', string.punctuation))
    
    result_digits = ""
    words = clean_text.lower().split()
    
    for word in words:
        # Check if the word is a digit number (e.g. "1")
        if word.isdigit():
            result_digits += word
        # Check if word is a number word or homophone
        elif word in word_map:
            result_digits += word_map[word]
            
    return result_digits

# --- Main UI ---

st.title("🔢 AI Digit Recognizer")
st.markdown("Draw, Upload, or Speak digits to recognize them!")

# Load model
model = load_model()

# Tabs for input method
tab1, tab2, tab3 = st.tabs(["✍️ Draw Digits", "📤 Upload Image", "🎙️ Speak Digits"])

result_string = ""
confidences = []
input_type = None

with tab1:
    st.write("Draw digits below (keep them separated):")
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        update_streamlit=True,
        height=280,
        width=500,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas_result.image_data is not None and model is not None:
        if np.sum(canvas_result.image_data[:, :, -1]) > 0:
            if st.button("Predict Drawing"):
                digits_batch = get_digits_from_image(canvas_result.image_data, is_canvas=True)
                
                if digits_batch is not None:
                    preds = model.predict(digits_batch)
                    result_string = "".join([str(np.argmax(p)) for p in preds])
                    confidences = [np.max(p) for p in preds]
                    input_type = "image"
                else:
                    st.warning("Could not detect any clear digits.")

with tab2:
    st.write("Upload an image of handwritten digits:")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None and model is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', width=300)
        
        if st.button("Predict Upload"):
            digits_batch = get_digits_from_image(image, is_canvas=False)
            
            if digits_batch is not None:
                preds = model.predict(digits_batch)
                result_string = "".join([str(np.argmax(p)) for p in preds])
                confidences = [np.max(p) for p in preds]
                input_type = "image"
            else:
                st.warning("Could not detect any clear digits.")

with tab3:
    st.write("Speak digits (e.g., 'One Two Three'). Ensure your microphone is active.")
    
    if st.button("🎤 Start Recording"):
        raw_text = process_voice_input()
        
        if raw_text:
            # Show raw text for debugging
            st.info(f"Raw speech detected: '{raw_text}'")
            
            digits = text_to_digits(raw_text)
            if digits:
                result_string = digits
                input_type = "audio"
                confidences = [1.0] * len(digits) 
            else:
                st.warning(f"I heard '{raw_text}', but couldn't find any digit words in it.")

# --- Display Results ---

if result_string:
    st.divider()
    st.markdown(f"### Result: **{result_string}**")
    
    if input_type == "image":
        # Show confidence for each digit from the CNN model
        cols = st.columns(len(result_string))
        for idx, (digit, conf) in enumerate(zip(result_string, confidences)):
            with cols[idx]:
                st.metric(label=f"Digit {idx+1}", value=digit, delta=f"{conf*100:.1f}%")
    
    elif input_type == "audio":
        st.success("Audio processed successfully!")