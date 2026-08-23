import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import json
import re
import hashlib
import sqlite3
from io import BytesIO
from datetime import datetime, date, timedelta

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

# Optional AI imports
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


# =========================================================
# PAGE CONFIG — MUST BE FIRST STREAMLIT COMMAND
# =========================================================
st.set_page_config(page_title="NutriScan", page_icon="🥗", layout="wide")


# =========================================================
# FILES / CONFIG
# =========================================================
USER_FILE = "users.json"
DB_FILE = "nutriscan.db"
MODEL_FILE = "nutriscan_model_finetuned.keras"

# =========================================================
# MOBILENETV2 PREPROCESSING CONFIGURATION
# =========================================================
# IMPORTANT: Preprocessing used during inference MUST match the preprocessing
# method used during model training.
#
# Available modes:
#   - "raw"          : Passes raw float32 pixel values (0 to 255) directly.
#                      (Default: Required for legacy nutriscan_model_finetuned.keras)
#   - "mobilenet_v2" : Applies tf.keras.applications.mobilenet_v2.preprocess_input
#                      which scales pixels to range [-1, 1].
#                      (Use this mode when swapping to the newly retrained MobileNetV2 model!)
#   - "rescale"      : Rescales pixel values to range [0, 1] (division by 255.0).
#
MODEL_PREPROCESSING_MODE = "raw"

RDI = {
    "Calories": 2000,
    "Protein": 50,
    "Carbohydrates": 275,
    "Fat": 78,
}

CLASS_NAMES = [
    "adhirasam", "aloo_gobi", "aloo_matar", "aloo_methi", "aloo_shimla_mirch",
    "aloo_tikki", "anarsa", "ariselu", "bandar_laddu", "basundi", "bhatura",
    "bhindi_masala", "biryani", "boondi", "butter_chicken", "chak_hao_kheer",
    "cham_cham", "chana_masala", "chapati", "chhena_kheeri", "chicken_razala",
    "chicken_tikka", "chicken_tikka_masala", "chikki", "daal_baati_churma",
    "daal_puri", "dal_makhani", "dal_tadka", "dharwad_pedha", "doodhpak",
    "double_ka_meetha", "dum_aloo", "gajar_ka_halwa", "gavvalu", "ghevar",
    "gulab_jamun", "imarti", "jalebi", "kachori", "kadai_paneer", "kadhi_pakoda",
    "kajjikaya", "kakinada_khaja", "kalakand", "karela_bharta", "kofta",
    "kuzhi_paniyaram", "lassi", "ledikeni", "litti_chokha", "lyangcha",
    "maach_jhol", "makki_di_roti_sarson_da_saag", "malapua", "misi_roti",
    "misti_doi", "modak", "mysore_pak", "naan", "navrattan_korma", "palak_paneer",
    "paneer_butter_masala", "phirni", "pithe", "poha", "poornalu", "pootharekulu",
    "qubani_ka_meetha", "rabri", "ras_malai", "rasgulla", "sandesh", "shankarpali",
    "sheer_korma", "sheera", "shrikhand", "sohan_halwa", "sohan_papdi",
    "sutar_feni", "unni_appam"
]


# =========================================================
# HELPERS
# =========================================================
def get_gemini_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "").strip()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def file_hash(data: bytes) -> str:
    """
    Computes an MD5 checksum of raw image bytes for IN-MEMORY SESSION CACHING.
    
    NOTE: This is used solely to prevent unnecessary repeated ML inference
    and Gemini API calls when interacting with Streamlit UI elements (e.g. sliders)
    during the ACTIVE user session. It is NOT a permanent database-level duplicate
    detection mechanism. Upon restarting the app or session, normal analysis occurs.
    """
    return hashlib.md5(data).hexdigest()


def normalize_username(username: str) -> str:
    return username.strip().lower()


def open_image(image_bytes: bytes) -> Image.Image:
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def load_users():
    if not os.path.exists(USER_FILE):
        return {}
    try:
        with open(USER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_users(users):
    with open(USER_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def signup(username, password):
    username = normalize_username(username)
    users = load_users()
    if not username or not password:
        return False, "Please fill in both fields."
    if username in users:
        return False, "User already exists."
    users[username] = hash_password(password)
    save_users(users)
    return True, "Account created successfully."


def login(username, password):
    username = normalize_username(username)
    users = load_users()
    if not username or not password:
        return False
    return users.get(username) == hash_password(password)


def fallback_suggestion(predicted_name: str, notes: str = ""):
    name = (predicted_name or "Unknown Food").lower()
    notes_l = (notes or "").lower()

    if any(k in name for k in ["chicken", "paneer", "dal", "fish", "egg"]):
        suggestion = "Good protein base. Add vegetables or a small salad for a better balance."
    elif any(k in name for k in ["biryani", "naan", "chapati", "rice", "poha", "puri"]):
        suggestion = "Carb-heavy meal. Add a protein side or reduce portion size slightly."
    elif any(k in name for k in ["gulab", "jalebi", "laddu", "kheer", "rabri", "halwa"]):
        suggestion = "Treat-style item. Keep the portion small and pair it with a lighter meal."
    elif "salad" in name or "vegetable" in name:
        suggestion = "Light meal. Add a protein source like paneer, tofu, or dal for fullness."
    else:
        suggestion = "Try balancing this meal with protein and vegetables for a more complete plate."

    if "more protein" in notes_l:
        suggestion = "You asked for more protein — add paneer, curd, eggs, chicken, or dal."
    elif "less oil" in notes_l:
        suggestion = "Less oil requested — a lighter cooking method will keep calories lower."
    elif "smaller portion" in notes_l:
        suggestion = "Smaller portion requested — this will help keep the meal more controlled."

    return suggestion


def fallback_nutrition(predicted_name: str, notes: str = ""):
    """
    LOCAL HEURISTIC FALLBACK NUTRITION ESTIMATION
    
    IMPORTANT NOTE: This function provides approximate, rule-based heuristic
    nutritional estimates when the Gemini Vision API is unavailable or offline.
    These values are local rule-based estimations for demonstration/fallback purposes
    and should NOT be presented as scientifically validated measurements.
    """
    name = (predicted_name or "Unknown Food").lower()
    calories = 280
    protein = 12
    carbs = 32
    fat = 10

    if "paneer" in name or "chicken" in name:
        protein += 10
        calories += 80
    if "biryani" in name or "naan" in name or "chapati" in name:
        carbs += 20
        calories += 90
    if "gulab" in name or "jalebi" in name or "laddu" in name or "halwa" in name:
        carbs += 30
        calories += 140
        fat += 6

    notes_l = (notes or "").lower()
    if "more protein" in notes_l:
        protein += 8
        calories += 40
    if "less oil" in notes_l:
        fat = max(2, fat - 4)
        calories = max(80, calories - 35)
    if "smaller portion" in notes_l:
        calories = int(calories * 0.75)
        protein = int(protein * 0.75)
        carbs = int(carbs * 0.75)
        fat = int(fat * 0.75)

    return {
        "Actual_Food": predicted_name.title() if predicted_name else "Unknown Food",
        "Calories": calories,
        "Protein": protein,
        "Carbohydrates": carbs,
        "Fat": fat,
        "Vitamin_A": "0mcg",
        "Vitamin_C": "0mg",
        "Iron": "0mg",
        "Calcium": "0mg",
        "Suggestion": fallback_suggestion(predicted_name, notes),
        "Analysis_Summary": "Demo nutrition estimate generated locally.",
    }


def extract_json_object(text: str):
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        return match.group(0)
    return None


# =========================================================
# SESSION STATE
# =========================================================
if "user" not in st.session_state:
    st.session_state.user = None

if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "Login"

if "analyzed_hash" not in st.session_state:
    st.session_state.analyzed_hash = None

if "nutrition_data" not in st.session_state:
    st.session_state.nutrition_data = None

if "analyzed_food_name" not in st.session_state:
    st.session_state.analyzed_food_name = None

if "meal_notes" not in st.session_state:
    st.session_state.meal_notes = ""


# =========================================================
# DATABASE
# =========================================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT,
            date TEXT,
            food_name TEXT,
            calories REAL DEFAULT 0,
            protein REAL DEFAULT 0,
            carbs REAL DEFAULT 0,
            fat REAL DEFAULT 0,
            image_hash TEXT,
            notes TEXT DEFAULT ''
        )
    """)

    c.execute("PRAGMA table_info(history)")
    existing = {row[1] for row in c.fetchall()}

    if "user" not in existing:
        c.execute("ALTER TABLE history ADD COLUMN user TEXT")
    if "image_hash" not in existing:
        c.execute("ALTER TABLE history ADD COLUMN image_hash TEXT")
    if "notes" not in existing:
        c.execute("ALTER TABLE history ADD COLUMN notes TEXT DEFAULT ''")

    conn.commit()
    conn.close()


def save_meal(user, food_name, macros, image_hash, notes=""):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute("""
        INSERT INTO history
        (user, date, food_name, calories, protein, carbs, fat, image_hash, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user,
        date_str,
        food_name,
        float(macros.get("Calories", 0) or 0),
        float(macros.get("Protein", 0) or 0),
        float(macros.get("Carbohydrates", 0) or 0),
        float(macros.get("Fat", 0) or 0),
        image_hash,
        notes
    ))
    conn.commit()
    conn.close()


def load_history(user, limit=6):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(
        """
        SELECT date, food_name, calories, protein, carbs, fat, notes
        FROM history
        WHERE user = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        conn,
        params=(user, limit)
    )
    conn.close()
    return df


def load_today_summary(user):
    conn = sqlite3.connect(DB_FILE)
    today = date.today().strftime("%Y-%m-%d")
    df = pd.read_sql_query(
        """
        SELECT calories, protein, carbs, fat
        FROM history
        WHERE user = ? AND date LIKE ?
        """,
        conn,
        params=(user, f"{today}%")
    )
    conn.close()

    if df.empty:
        return {"Calories": 0, "Protein": 0, "Carbohydrates": 0, "Fat": 0}

    return {
        "Calories": float(df["calories"].sum()),
        "Protein": float(df["protein"].sum()),
        "Carbohydrates": float(df["carbs"].sum()),
        "Fat": float(df["fat"].sum()),
    }


def load_today_meal_count(user):
    conn = sqlite3.connect(DB_FILE)
    today = date.today().strftime("%Y-%m-%d")
    df = pd.read_sql_query(
        """
        SELECT COUNT(*) AS count
        FROM history
        WHERE user = ? AND date LIKE ?
        """,
        conn,
        params=(user, f"{today}%")
    )
    conn.close()
    return int(df.loc[0, "count"]) if not df.empty else 0


def load_weekly_calories(user, days=7):
    """
    Loads daily total calorie consumption for the specified user over the last N days.
    
    NOTE: This is an application-level user calorie tracking feature, representing
    total user intake per day. It is NOT model accuracy or experimental ML evaluation data.
    """
    start = date.today() - timedelta(days=days - 1)
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query(
        """
        SELECT substr(date, 1, 10) AS day, SUM(calories) AS calories
        FROM history
        WHERE user = ? AND substr(date, 1, 10) >= ?
        GROUP BY substr(date, 1, 10)
        ORDER BY day ASC
        """,
        conn,
        params=(user, start.strftime("%Y-%m-%d"))
    )
    conn.close()

    # Generate full date range for complete 7-day series (ensures missing days show 0)
    all_days = pd.date_range(start=start, end=date.today(), freq="D")
    
    # Format days as clean YYYY-MM-DD strings for readable X-axis labels
    chart_df = pd.DataFrame({
        "day": [d.strftime("%Y-%m-%d") for d in all_days],
        "calories": 0.0
    })

    if not df.empty:
        mapping = {}
        for _, row in df.iterrows():
            try:
                mapping[str(row["day"])] = float(row["calories"] or 0)
            except Exception:
                pass

        chart_df["calories"] = chart_df["day"].apply(lambda d: mapping.get(d, 0.0))

    return chart_df


init_db()


# =========================================================
# OPTIONAL AI MODEL
# =========================================================
@st.cache_resource
def load_ai_model():
    if TF_AVAILABLE and os.path.exists(MODEL_FILE):
        try:
            return load_model(MODEL_FILE)
        except Exception:
            return None
    return None


def preprocess_image_for_model(img_resized: Image.Image) -> np.ndarray:
    """
    Applies configurable image preprocessing before feeding images to MobileNetV2.
    Controlled by MODEL_PREPROCESSING_MODE constant.
    """
    img_array = np.array(img_resized, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)

    if MODEL_PREPROCESSING_MODE == "mobilenet_v2":
        # MobileNetV2 standard preprocessing: scales pixels to [-1, 1]
        try:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            return preprocess_input(img_array)
        except ImportError:
            return (img_array / 127.5) - 1.0
    elif MODEL_PREPROCESSING_MODE == "rescale":
        # Rescaling mode: scales pixels to [0, 1]
        return img_array / 255.0
    else:
        # "raw" mode: passes raw float32 (0-255) pixels directly
        # Required for legacy nutriscan_model_finetuned.keras
        return img_array


def predict_food(image_bytes, model):
    if model is None:
        return "Unknown Food"

    try:
        img = open_image(image_bytes)
        img_resized = img.resize((224, 224))
        # Preprocessing mode configured via MODEL_PREPROCESSING_MODE
        img_array = preprocess_image_for_model(img_resized)
        predictions = model.predict(img_array, verbose=0)
        return CLASS_NAMES[int(np.argmax(predictions[0]))]
    except Exception:
        return "Unknown Food"


def get_gemini_dynamic_nutrition(image_bytes, predicted_name, custom_notes):
    api_key = get_gemini_api_key()
    if not GEMINI_AVAILABLE or not api_key:
        return fallback_nutrition(predicted_name, custom_notes)

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.5-flash")
        img = open_image(image_bytes)

        prompt = f"""
You are a nutrition assistant for a simple meal tracker.

Local model guess: "{predicted_name}"
User notes: "{custom_notes}"

Return ONLY a valid JSON object with these keys:
{{
  "Actual_Food": "string",
  "Calories": 0,
  "Protein": 0,
  "Carbohydrates": 0,
  "Fat": 0,
  "Vitamin_A": "0mcg",
  "Vitamin_C": "0mg",
  "Iron": "0mg",
  "Calcium": "0mg",
  "Suggestion": "one short practical food suggestion",
  "Analysis_Summary": "one short sentence"
}}

Keep the answer concise and realistic.
"""
        response = model.generate_content([prompt, img])
        raw_text = getattr(response, "text", "") or ""
        json_text = extract_json_object(raw_text) or raw_text.replace("```json", "").replace("```", "").strip()

        data = json.loads(json_text)

        if "Actual_Food" not in data:
            data["Actual_Food"] = predicted_name.title() if predicted_name else "Unknown Food"
        if "Suggestion" not in data:
            data["Suggestion"] = fallback_suggestion(predicted_name, custom_notes)
        if "Analysis_Summary" not in data:
            data["Analysis_Summary"] = "AI analysis completed."
        return data

    except Exception:
        return fallback_nutrition(predicted_name, custom_notes)


nutriscan_model = load_ai_model()


# =========================================================
# STYLES
# =========================================================
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(59,130,246,0.20), transparent 30%),
            radial-gradient(circle at top right, rgba(168,85,247,0.16), transparent 24%),
            linear-gradient(180deg, #09090b 0%, #0a0a0c 100%);
        color: #f4f4f5;
    }

    section[data-testid="stSidebar"] {
        background: rgba(16, 16, 18, 0.92);
        border-right: 1px solid rgba(255,255,255,0.07);
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    h1, h2, h3, h4 {
        color: #ffffff !important;
        letter-spacing: -0.03em;
    }

    .stTextInput input, .stTextArea textarea {
        background: rgba(12,12,14,0.92) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.10) !important;
        border-radius: 14px !important;
    }

    .stRadio > div {
        gap: 0.8rem;
    }

    .stButton > button {
        border-radius: 14px;
        border: none;
        height: 46px;
        font-weight: 800;
        background: linear-gradient(135deg, #f5f5f5 0%, #d4d4d8 100%);
        color: #111827;
        width: 100%;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 16px 30px rgba(255,255,255,0.08);
    }

    div[data-testid="stMetric"] {
        background: rgba(24,24,27,0.72);
        border: 1px solid rgba(255,255,255,0.08);
        padding: 16px 16px 12px 16px;
        border-radius: 20px;
        backdrop-filter: blur(14px);
        box-shadow: 0 12px 35px rgba(0,0,0,0.18);
    }

    div[data-testid="stMetricLabel"] {
        color: #a1a1aa !important;
        font-size: 0.82rem !important;
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    .glass {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 24px;
        padding: 20px;
        backdrop-filter: blur(16px);
        box-shadow: 0 14px 48px rgba(0,0,0,0.28);
    }

    .meal-card {
        background: rgba(24,24,27,0.72);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.20);
    }

    .meal-title {
        font-size: 1.02rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .meal-sub {
        color: #a1a1aa;
        font-size: 0.84rem;
    }

    .pill {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.06);
        font-size: 0.8rem;
        color: #e4e4e7;
        margin-right: 6px;
        margin-top: 8px;
    }

    .sidebar-user {
        font-weight: 800;
        color: #e4e4e7;
        margin: 0.6rem 0 1rem 0;
        word-break: break-word;
    }

    .sidebar-chip {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.06);
        color: #e4e4e7;
        font-size: 0.78rem;
        margin-bottom: 0.8rem;
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 800;
        margin-bottom: 0.8rem;
    }

    .hero {
        margin-bottom: 1rem;
    }

    .hero p {
        color: #a1a1aa;
        margin-top: 0;
        font-size: 0.98rem;
    }

    .auth-panel {
        background: rgba(20, 20, 24, 0.92);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 14px 48px rgba(0,0,0,0.28);
        backdrop-filter: blur(16px);
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# AUTH SCREEN
# =========================================================
if st.session_state.user is None:
    st.markdown("# 🥗 NutriScan")
    st.caption("Simple AI nutrition tracker for your college mini project")

    intro_col, form_col = st.columns([1.2, 0.8], gap="large")

    with intro_col:
        st.markdown("### Track food. Save profile. Stay consistent.")
        st.write(
            "A clean nutrition tracker with login/signup, AI meal analysis, meal cards, and a weekly calorie chart."
        )
        st.markdown("- Separate user profiles")
        st.markdown("- Gemini-powered analysis when API key is present")
        st.markdown("- Local storage for meals and history")

    with form_col:
        with st.container(border=True):
            st.markdown("### Welcome Back")
            st.caption("Login or create an account to continue")

            st.session_state.auth_mode = st.radio(
                "Mode",
                ["Login", "Sign Up"],
                horizontal=True,
                index=0 if st.session_state.auth_mode == "Login" else 1,
                label_visibility="collapsed",
            )

            with st.form("auth_form"):
                username = st.text_input("Email / Username", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                submitted = st.form_submit_button("Continue")

            if submitted:
                if st.session_state.auth_mode == "Login":
                    if login(username, password):
                        st.session_state.user = normalize_username(username)
                        st.success("Logged in successfully.")
                        st.rerun()
                    else:
                        st.error("Invalid credentials")
                else:
                    ok, msg = signup(username, password)
                    if ok:
                        st.session_state.user = normalize_username(username)
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            st.markdown("##### Features")
            st.markdown("- Login & signup system")
            st.markdown("- Save user data locally")
            st.markdown("- Premium dark UI")

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

today_summary = load_today_summary(st.session_state.user)
today_count = load_today_meal_count(st.session_state.user)

st.sidebar.markdown("### NutriScan")
st.sidebar.markdown(
    f"<div class='sidebar-user'>👤 {st.session_state.user}</div>",
    unsafe_allow_html=True
)
st.sidebar.markdown("<div class='sidebar-chip'>Logged in</div>", unsafe_allow_html=True)

if st.sidebar.button("Logout", use_container_width=True):
    st.session_state.user = None
    st.session_state.analyzed_hash = None
    st.session_state.nutrition_data = None
    st.session_state.analyzed_food_name = None
    st.session_state.meal_notes = ""
    st.rerun()

st.sidebar.markdown("### Today")

# ✅ DEFINE FIRST
user_goal = st.sidebar.slider(
    "Daily Calorie Goal",
    min_value=1200,
    max_value=4000,
    value=2000,
    step=50
)

# ✅ THEN CALCULATE (ONLY HERE)
remaining_calories = max(0, user_goal - today_summary["Calories"])

# ✅ DISPLAY
st.sidebar.metric("Calories", f"{today_summary['Calories']:.0f} / {user_goal}")
st.sidebar.metric("Meals", f"{today_count}")
st.sidebar.metric("Remaining", f"{remaining_calories:.0f} kcal")

# =========================================================
# MAIN DASHBOARD
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>Welcome to NutriScan 🥗</h1>
        <p>st.caption"AI-based food recognition and nutrition tracking system"</p>
    </div>
    """,
    unsafe_allow_html=True
)

top1, top2, top3, top4 = st.columns(4)
top1.metric("Calories Today", f"{today_summary['Calories']:.0f}")
top2.metric("Protein", f"{today_summary['Protein']:.0f} g")
top3.metric("Carbs", f"{today_summary['Carbohydrates']:.0f} g")
top4.metric("Fat", f"{today_summary['Fat']:.0f} g")

st.markdown("")

left_col, right_col = st.columns([1.0, 1.1], gap="large")

with left_col:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📷 Capture Meal</div>', unsafe_allow_html=True)

    input_method = st.radio(
        "Method",
        ("Upload Image", "Camera"),
        horizontal=True,
        label_visibility="collapsed"
    )

    food_image = None
    if input_method == "Camera":
        food_image = st.camera_input("Take a picture")
    else:
        food_image = st.file_uploader("Drop image here", type=["jpg", "jpeg", "png"])

    if food_image:
        st.image(food_image, use_container_width=True, caption="Meal image")
    else:
        st.caption("Upload or capture a meal photo to analyze it.")

    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 AI Suggestion</div>', unsafe_allow_html=True)

    if food_image is None:
        st.info("Upload a meal image to get an AI suggestion, calories, and macros.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        image_bytes = food_image.getvalue()
        current_hash = file_hash(image_bytes)

        if st.session_state.analyzed_hash != current_hash:
            with st.spinner("Analyzing meal..."):
                predicted_food = predict_food(image_bytes, nutriscan_model)
                nutrition = get_gemini_dynamic_nutrition(
                    image_bytes,
                    predicted_food,
                    st.session_state.meal_notes
                )
                st.session_state.nutrition_data = nutrition
                st.session_state.analyzed_hash = current_hash
                st.session_state.analyzed_food_name = nutrition.get("Actual_Food", predicted_food).title()

        data = st.session_state.nutrition_data or fallback_nutrition("Unknown Food", st.session_state.meal_notes)
        food_name = st.session_state.analyzed_food_name or data.get("Actual_Food", "Unknown Food")

        if "Unknown" in food_name:
            st.warning("⚠️ Could not clearly identify food")
        else:
            st.success(f"🍽 {food_name}")

        st.info(data.get("Suggestion", fallback_suggestion(food_name, st.session_state.meal_notes)))
        st.caption(data.get("Analysis_Summary", "AI analysis ready."))

        st.markdown("### Meal adjustment")
        st.session_state.meal_notes = st.text_input(
            "Tell the AI what changed",
            placeholder="e.g. less oil, more protein, smaller portion",
            value=st.session_state.meal_notes
        )

        if st.button("Recalculate with AI", use_container_width=True):
            with st.spinner("Recalculating..."):
                predicted_food = predict_food(image_bytes, nutriscan_model)
                updated = get_gemini_dynamic_nutrition(
                    image_bytes,
                    predicted_food,
                    st.session_state.meal_notes
                )
                st.session_state.nutrition_data = updated
                st.session_state.analyzed_food_name = updated.get("Actual_Food", predicted_food).title()
                st.rerun()

        st.markdown("### 📊 Macros")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calories", f"{data.get('Calories', 0)} kcal")
        m2.metric("Protein", f"{data.get('Protein', 0)} g")
        m3.metric("Carbs", f"{data.get('Carbohydrates', 0)} g")
        m4.metric("Fat", f"{data.get('Fat', 0)} g")

        # =========================================================
        # 🧪 MICRONUTRIENT DISPLAY SECTION
        # Displays micronutrients returned by Gemini / fallback function
        # =========================================================
        st.markdown("### 🧪 Micronutrients")
        u1, u2, u3, u4 = st.columns(4)
        vit_a = data.get("Vitamin_A")
        vit_c = data.get("Vitamin_C")
        iron = data.get("Iron")
        calc = data.get("Calcium")

        u1.metric("Vitamin A", str(vit_a) if vit_a is not None else "N/A")
        u2.metric("Vitamin C", str(vit_c) if vit_c is not None else "N/A")
        u3.metric("Iron", str(iron) if iron is not None else "N/A")
        u4.metric("Calcium", str(calc) if calc is not None else "N/A")

        if st.button("💾 Save Meal", use_container_width=True):
            save_meal(
                st.session_state.user,
                food_name,
                data,
                current_hash,
                notes=st.session_state.meal_notes
            )
            st.toast("Meal saved to history.")
            st.session_state.analyzed_hash = None
            st.session_state.nutrition_data = None
            st.session_state.analyzed_food_name = None
            st.session_state.meal_notes = ""
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# WEEKLY CHART
# =========================================================
st.markdown("")
st.markdown('<div class="glass">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📈 Weekly Calories</div>', unsafe_allow_html=True)

weekly_df = load_weekly_calories(st.session_state.user, days=7)
if weekly_df.empty:
    st.caption("No weekly data yet.")
else:
    st.line_chart(weekly_df.set_index("day")["calories"])

st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# RECENT MEALS
# =========================================================
st.markdown("")
st.markdown('<div class="glass">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🍽 Meal Cards</div>', unsafe_allow_html=True)

history_df = load_history(st.session_state.user, limit=6)

if history_df.empty:
    st.caption("No meals yet. Upload your first meal to start tracking.")
else:
    for _, row in history_df.iterrows():
        st.markdown(f"""
        <div class="meal-card">
            <div class="meal-title">{row['food_name']}</div>
            <div class="meal-sub">{row['date']}</div>
            <div class="pill">🔥 {float(row['calories']):.0f} kcal</div>
            <div class="pill">🥩 {float(row['protein']):.0f} g protein</div>
            <div class="pill">🌾 {float(row['carbs']):.0f} g carbs</div>
            <div class="pill">🥑 {float(row['fat']):.0f} g fat</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)