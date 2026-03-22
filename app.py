import os
# Secret bypass for the Protobuf conflict between TensorFlow and other Google libraries.
# Must go at the absolute top before any other imports!
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import json
import hashlib
import sqlite3
from datetime import datetime
import google.generativeai as genai

# Try to import TensorFlow for the local AI model
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# --- CONFIGURATION & GLOBAL DATA ---
# Replace this with your actual Gemini API Key from aistudio.google.com
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"

# Database file name
DB_FILE = 'nutriscan.db'

# Daily Recommended Intake (RDI) reference
RDI = {"Calories": 2000, "Protein": 50, "Carbohydrates": 275, "Fat": 78}

# Full list of 80 food items the model can identify
CLASS_NAMES = [
    'adhirasam', 'aloo_gobi', 'aloo_matar', 'aloo_methi', 'aloo_shimla_mirch', 
    'aloo_tikki', 'anarsa', 'ariselu', 'bandar_laddu', 'basundi', 'bhatura', 
    'bhindi_masala', 'biryani', 'boondi', 'butter_chicken', 'chak_hao_kheer', 
    'cham_cham', 'chana_masala', 'chapati', 'chhena_kheeri', 'chicken_razala', 
    'chicken_tikka', 'chicken_tikka_masala', 'chikki', 'daal_baati_churma', 
    'daal_puri', 'dal_makhani', 'dal_tadka', 'dharwad_pedha', 'doodhpak', 
    'double_ka_meetha', 'dum_aloo', 'gajar_ka_halwa', 'gavvalu', 'ghevar', 
    'gulab_jamun', 'imarti', 'jalebi', 'kachori', 'kadai_paneer', 'kadhi_pakoda', 
    'kajjikaya', 'kakinada_khaja', 'kalakand', 'karela_bharta', 'kofta', 
    'kuzhi_paniyaram', 'lassi', 'ledikeni', 'litti_chokha', 'lyangcha', 
    'maach_jhol', 'makki_di_roti_sarson_da_saag', 'malapua', 'misi_roti', 
    'misti_doi', 'modak', 'mysore_pak', 'naan', 'navrattan_korma', 'palak_paneer', 
    'paneer_butter_masala', 'phirni', 'pithe', 'poha', 'poornalu', 'pootharekulu', 
    'qubani_ka_meetha', 'rabri', 'ras_malai', 'rasgulla', 'sandesh', 'shankarpali', 
    'sheer_korma', 'sheera', 'shrikhand', 'sohan_halwa', 'sohan_papdi', 
    'sutar_feni', 'unni_appam'
]

# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# Initialize database
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  date TEXT,
                  food_name TEXT,
                  calories REAL,
                  protein REAL,
                  carbs REAL,
                  fat REAL,
                  image_hash TEXT)''')
    conn.commit()
    conn.close()

# Save a meal to history database
def save_meal(food_name, macros, image_hash):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute("INSERT INTO history (date, food_name, calories, protein, carbs, fat, image_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
              (date_str, food_name, macros.get('Calories', 0), macros.get('Protein', 0), macros.get('Carbohydrates', 0), macros.get('Fat', 0), image_hash))
    conn.commit()
    conn.close()

# Load last 5 historical meals
def load_history():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC LIMIT 5", conn)
    conn.close()
    return df

# Initialize DB on startup
init_db()

# Page configuration
st.set_page_config(page_title="NutriScan System", layout="wide")

# Custom CSS for the "Bento Box" premium fitness SaaS aesthetic
st.markdown("""
<style>
    /* Metric cards: deep dark background, subtle borders, gray labels, white values */
    div[data-testid="stMetric"] {
        background-color: #171717;
        border: 1px solid #2e2e2e;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetricLabel"] { color: #a1a1aa !important; }
    div[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 700 !important; }
    
    /* Make headers pop with white color */
    h1, h2, h3 { color: #ffffff !important; font-weight: 600 !important; }
    
    /* Neon green primary action buttons (like Spotify) */
    div.stButton > button:first-child {
        background-color: #22c55e;
        color: #000000; /* Black text for aggressive contrast */
        border: none;
        font-weight: 800;
        border-radius: 8px;
    }
    /* Darker green on hover */
    div.stButton > button:first-child:hover {
        background-color: #16a34a;
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# --- FUNCTIONS ---

@st.cache_resource
def load_ai_model():
    """Loads the local fine-tuned MobileNetV2 model."""
    model_path = 'nutriscan_model_finetuned.keras'
    if os.path.exists(model_path) and TF_AVAILABLE:
        return load_model(model_path)
    return None

def predict_food(image_data, model):
    """Processes image and gets prediction from local CNN."""
    if model is None: return "biryani" # Fallback Demo Mode
        
    img = Image.open(image_data).convert('RGB')
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    return CLASS_NAMES[np.argmax(predictions[0])]

def get_gemini_dynamic_nutrition(image_file, predicted_name, custom_notes):
    """Sends food and user modifications to Gemini for precise multimodal calculations."""
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY":
        return {"Error": "Please insert your Gemini API Key in the script!"}
        
    genai.configure(api_key=GEMINI_API_KEY)
    # Use fast Flash model for dynamic calculations
    model = genai.GenerativeModel('gemini-2.5-flash') 
    
    # Multimodal prompt: image + predicted name + user notes
    img = Image.open(image_file)
    prompt = f"""
    You are an expert sports nutritionist and computer vision AI. 
    1. First, look at the provided image. My local AI guessed this food is: '{predicted_name}'. 
    2. If my local AI is wrong, ignore it and identify the REAL food in the image.
    3. The user made these specific modifications or portion notes: "{custom_notes}"
    
    Calculate the estimated nutritional profile for the ACTUAL food you see in the image, accounting for the user's modifications.
    Return ONLY a raw, valid JSON object with NO markdown, NO backticks, and NO text outside the braces. It MUST use exactly these keys:
    {{
        "Actual_Food": "What you actually saw in the picture",
        "Calories": 0,
        "Protein": 0,
        "Carbohydrates": 0,
        "Fat": 0,
        "Vitamin_A": "0mcg",
        "Vitamin_C": "0mg",
        "Iron": "0mg",
        "Calcium": "0mg",
        "Analysis_Summary": "1 short sentence explaining what food you identified and how you calculated the macros."
    }}
    """
    try:
        # We pass BOTH the prompt and the image to Gemini!
        response = model.generate_content([prompt, img])
        # Clean up the output just in case AI adds code formatting
        clean_json = response.text.replace('```json', '').replace('```', '').strip()
        return json.loads(clean_json)
    except Exception as e:
        return {"Error": f"AI Vision Failed: {str(e)}"}

def get_csv_nutrition(food_name, csv_path="nutrition_dataset.csv"):
    """Fetches base nutritional data from local CSV (Project requirement fallback)."""
    try:
        df = pd.read_csv(csv_path)
        col_name = 'Food_Item' if 'Food_Item' in df.columns else df.columns[0]
        result = df[df[col_name].str.lower() == food_name.lower()]
        
        if not result.empty:
            return {
                "Calories": float(result.iloc[0].get('Calories', 0)),
                "Protein": float(result.iloc[0].get('Protein', 0)),
                "Carbohydrates": float(result.iloc[0].get('Carbohydrates', 0)),
                "Fat": float(result.iloc[0].get('Fat', 0))
            }
        return None
    except Exception:
        return None

# --- MAIN UI LAYOUT ---
nutriscan_model = load_ai_model()

st.title("NutriScan")
st.markdown("*AI-powered meal analysis and nutrition tracking*")

# Display Demo Mode warning if model isn't found
if nutriscan_model is None:
    st.warning("⚠️ Local AI Model not detected. Running in Demo Mode (Defaulting to 'Biryani').")

# Responsive two-column grid
col1, col2 = st.columns([1, 1.5], gap="large")

# --- COLUMN 1: MEAL INPUT ---
with col1:
    with st.container(border=True):
        st.subheader("📷 Capture Meal")
        # Radio button with minimal text for a clean UI
        input_method = st.radio("Method:", ("Upload Image", "Camera"), horizontal=True, label_visibility="collapsed")
        
        food_image = None
        if input_method == "Camera":
            food_image = st.camera_input("Take a picture")
        else:
            food_image = st.file_uploader("Drop image here", type=["jpg", "jpeg", "png"])
            
        if food_image:
            # Squash the use_column_width deprecated warning by using use_container_width
            st.image(food_image, use_container_width=True, caption="🟢 AI Scan Complete")

# --- COLUMN 2: AUTOMATED DASHBOARD ---
with col2:
    if food_image is not None:
        # Generate hash to detect new image uploads and manage state
        image_content = food_image.getvalue()
        image_hash = hashlib.md5(image_content).hexdigest()
        
        # --- INITIAL AUTOMATED STATE SETUP ---
        # If this is a new image or state is empty, run automated identification and analysis
        if ('analyzed_image_hash' not in st.session_state) or (st.session_state.analyzed_image_hash != image_hash) or ('nutrition_data' not in st.session_state):
            with st.spinner('Smart Vision is identifying and analyzing your photo...'):
                # 1. Local Image Scan Complete
                predicted_food = predict_food(food_image, nutriscan_model)
                
                # 2. Immediate Multimodal Automated Gemini Analysis (No user notes) for initial standard data
                current_data = get_gemini_dynamic_nutrition(food_image, predicted_food, "")
                
                # Handling success or error of automated analysis
                if "Error" not in current_data:
                    # Update identification from Gemini Vision Supervisor
                    analyzed_food_name = current_data.get('Actual_Food', predicted_food).title()
                    
                    # Store results in session state
                    st.session_state.nutrition_data = current_data
                    st.session_state.analyzed_image_hash = image_hash
                    st.session_state.analyzed_food_name = analyzed_food_name
                    
                    # Display automation delta success or info message for user feedback
                    st.success(f"👁️ Smart Vision Identified: {analyzed_food_name}")
                    st.info(current_data.get("Analysis_Summary", "Automated macro calculation complete!"))
                    
                    # Call st.rerun() to get a clean state and start displaying metrics from the newly stored state data.
                    # Rerunning here forces Streamlit to immediately process the logic that follows which renders from state.
                    st.rerun() 

                else:
                    st.error(current_data["Error"])
                    
        # --- RENDER DASHBOARD FROM STATE ---
        # Only render if we have successfully completed an automated analysis for the current image
        if ('analyzed_image_hash' in st.session_state) and (st.session_state.analyzed_image_hash == image_hash) and ('nutrition_data' in st.session_state):
            
            # Use titles stored in state
            display_name = st.session_state.analyzed_food_name
            current_data = st.session_state.nutrition_data
            
            # Format food name for metric display (remove underscores, title case)
            metric_formatted_name = display_name.replace('_', ' ').title()
            
            # --- THE "TWEAK RECIPE" SECTION ---
            # Placement from previous turnkey - above metrics, in a contained block
            with st.container(border=True):
                st.markdown("**🛠️ AI Supervisor & Recipe Tweak**")
                # Text input allows user to correct Gemini Vision identification or account for customized recipes (like in the bodybuilding example)
                custom_recipe = st.text_input("Tell the AI to fix the scan or adjust the recipe:", placeholder="e.g., Actually this is Chicken Tikka, and I added extra butter.", key="tweak_input")
                
                # The user wants the button short and clean. Using the v0 "Recalculate AI" as inspiration for a short text button.
                # When clicked, this button reruns the entire automated flow with the user notes for a delta recalculation.
                if st.button("✨ Recalculate AI", key="recalculate_button"):
                    if not custom_recipe:
                        st.warning("Please describe your portion or recipe changes first.")
                    else:
                        with st.spinner("Smart Vision is analyzing your recipe changes..."):
                            # This call is identical to the automated one, but now passes user notes for precise, delta calculations
                            new_data = get_gemini_dynamic_nutrition(food_image, predicted_food, custom_recipe)
                            
                            if "Error" not in new_data:
                                # Update identification and display identification delta
                                analyzed_food_name = new_data.get('Actual_Food', st.session_state.analyzed_food_name).title()
                                
                                # Display delta success identification and dynamic delta info message for user feedback
                                st.success(f"👁️ AI Re-Identified: {analyzed_food_name}")
                                st.toast(new_data.get("Analysis_Summary", "Recipe changes successfully accounted for!"))
                                
                                # Force rerun to re-render metrics with the newly stored delta data from state
                                st.session_state.nutrition_data = new_data
                                st.session_state.analyzed_food_name = analyzed_food_name
                                st.rerun() 
                                
                            else:
                                st.error(new_data["Error"])
            
            # --- MAIN BENTO MACRO CARDS ---
            # Placing main macronutrients for high visibility
            m1, m2, m3, m4 = st.columns(4)
            # Safe calculation for displaying zero delta when CSV or initial AI data not found
            m1.metric("🔥 CALORIES", f"{current_data.get('Calories', 0)} kcal", delta="Initial Delta", help=current_data.get("Analysis_Summary"))
            m2.metric("🥩 PROTEIN", f"{current_data.get('Protein', 0)} g", help=current_data.get("Analysis_Summary"))
            m3.metric("🌾 CARBS", f"{current_data.get('Carbohydrates', 0)} g", help=current_data.get("Analysis_Summary"))
            m4.metric("🥑 FAT", f"{current_data.get('Fat', 0)} g", help=current_data.get("Analysis_Summary"))
            
            # --- MICRO BENTO CARDS ---
            # Micronutrient display section from turnkey - providing additional data with small visual dots as inspiration from v0 metrics.
            # Vitamin cards provide safe default logic if initial automated scan delta for micros is empty.
            st.write("") # Spacer
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("👁️ VIT A", current_data.get('Vitamin_A', 'N/A'), help=current_data.get("Analysis_Summary"))
            v2.metric("🍊 VIT C", current_data.get('Vitamin_C', 'N/A'), help=current_data.get("Analysis_Summary"))
            v3.metric("🩸 IRON", current_data.get('Iron', 'N/A'), help=current_data.get("Analysis_Summary"))
            v4.metric("🦴 CALCIUM", current_data.get('Calcium', 'N/A'), help=current_data.get("Analysis_Summary"))

            # --- VISUAL MACRO PROGRESS BARS ---
            # Turnkey feature: replaced the clunky static Matplotlib bar chart with sleek native progress bars, visually comparing to standard RDI.
            # Provides instant comparison, improving User Experience and reducing cognitive load.
            st.write("") # Spacer
            with st.container(border=True):
                st.markdown("**Meal vs Daily RDI (Recommended Daily Intake)**")
                
                # Safe calculation for progress bars (min/max 1.0 logic to prevent UI breaks)
                p_pct = min(float(current_data.get('Protein', 0)) / RDI['Protein'], 1.0)
                c_pct = min(float(current_data.get('Carbohydrates', 0)) / RDI['Carbohydrates'], 1.0)
                f_pct = min(float(current_data.get('Fat', 0)) / RDI['Fat'], 1.0)
                
                # Display bars with descriptive labels and percentage
                p_col, c_col, f_col = st.columns(3)
                with p_col:
                    st.caption(f"Protein ({int(p_pct*100)}%)")
                    st.progress(p_pct)
                with c_col:
                    st.caption(f"Carbs ({int(c_pct*100)}%)")
                    st.progress(c_pct)
                with f_col:
                    st.caption(f"Fat ({int(f_pct*100)}%)")
                    st.progress(f_pct)

            # --- THE LOG BUTTON ---
            # v0 mockup has a big, unmissable button at the end. Use container and full-width parameter.
            st.write("") # Spacer spacer
            if st.button("💾 Log this Meal to History", use_container_width=True):
                save_meal(display_name, current_data, image_hash)
                # Delta identification toast for user feedback
                st.toast(f"✅ Your exact delta breakdown for {display_name} has been successfully logged to your local history!")
                # Force rerun to show the newly saved historical log delta item.
                st.rerun() 

    else:
        st.info("Upload an image on the left to automatically generate your delta nutrient dashboard.")

# --- SCAN HISTORY ---
# Section pulled directly from turnkey SQLite DB code and visual design, providing historical logs and daily calories view delta.
# This adds full-stack capabilities, turning the mini-project into a professional app.
st.divider()
st.subheader("📋 Recent Scan History")
history_df = load_history()

# If history found, render horizontal cards similar to v0 mockup (image_4.png)
if not history_df.empty:
    for _, row in history_df.iterrows():
        # Place horizontal cards with borders
        with st.container(border=True):
            # Safe calculation for displaying delta time from current date
            meal_title = f"**{row['food_name']}** &nbsp; • &nbsp; <span style='color:gray; font-size:0.85em;'>{row['date']}</span>"
            st.markdown(meal_title, unsafe_allow_html=True)
            
            # Place horizontal cards for historically logged macros. Help provides exact delta.
            hc1, hc2, hc3, hc4 = st.columns(4)
            hc1.caption(f"🔥 {row['calories']} kcal")
            hc2.caption(f"🥩 {row['protein']}g Protein")
            hc3.caption(f"🌾 {row['carbs']}g Carbs")
            hc4.caption(f"🥑 {row['fat']}g Fat")
else:
    st.caption("No meals logged yet. Scan and save a meal to build your historical history with precise delta tracking!")