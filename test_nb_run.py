
# --- CELL 0 ---
# ============================================================
# OPTION A: Mount Google Drive (RECOMMENDED)
# ============================================================
# from google.colab import drive
# drive.mount('/content/drive')
# !cp '/content/drive/MyDrive/NutriScan/nutriscan_model_finetuned.keras' /content/
# !cp -r '/content/drive/MyDrive/NutriScan/Indian Food Images' /content/

# ============================================================
# OPTION B: Direct Upload via Colab Interface
# ============================================================
# from google.colab import files
# uploaded = files.upload()

# --- CELL 1 ---
# ============================================================
# Dataset Setup: Using Local/Uploaded Indian Food Images Folder
# ============================================================
import os

# The user has the images unzipped locally in 'Indian Food Images/Indian Food Images'
# This checks multiple possible paths depending on how it's uploaded to Colab:
possible_paths = [
    '/content/Indian Food Images/Indian Food Images',
    '/content/Indian Food Images',
    '/content/drive/MyDrive/NutriScan/Indian Food Images/Indian Food Images',
    '/content/drive/MyDrive/NutriScan/Indian Food Images'
]

DATASET_ROOT = None
for p in possible_paths:
    if os.path.exists(p) and len([d for d in os.listdir(p) if os.path.isdir(os.path.join(p, d))]) >= 70:
        DATASET_ROOT = p
        break

if DATASET_ROOT and os.path.exists(DATASET_ROOT):
    print(f'✅ Dataset root found: {DATASET_ROOT}')
    class_folders = sorted([d for d in os.listdir(DATASET_ROOT) if os.path.isdir(os.path.join(DATASET_ROOT, d))])
    print(f'   Number of class folders: {len(class_folders)}')
    
    class_counts = {d: len(os.listdir(os.path.join(DATASET_ROOT, d))) for d in class_folders}
    unique_counts = set(class_counts.values())
    print(f'   Images per class: {unique_counts}')
    print(f'   Total dataset images: {sum(class_counts.values())}')
else:
    print('❌ DATASET NOT FOUND!')
    print('   Please upload the "Indian Food Images" folder to Colab or mount Drive.')

# --- CELL 2 ---
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mnv2_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
import shutil
import warnings
warnings.filterwarnings('ignore')

print(f'TensorFlow version: {tf.__version__}')
print(f'GPU available: {tf.config.list_physical_devices("GPU")}')
# --- CELL 3 ---
# ============================================================
# 80 Indian Food Classes (Alphabetically sorted, exact app.py mapping)
# ============================================================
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

NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

if 'DATASET_ROOT' in locals() and DATASET_ROOT:
    folder_names = sorted([d for d in os.listdir(DATASET_ROOT) if os.path.isdir(os.path.join(DATASET_ROOT, d))])
    assert folder_names == CLASS_NAMES, 'Folder names do not match CLASS_NAMES list!'
    print(f'✅ Verified {NUM_CLASSES} classes in exact alphabetical order.')

# --- CELL 4 ---
# ============================================================
# Create Physical Train / Val / Test Split Directories
# ============================================================
SPLIT_DIR = '/content/food_split'
TRAIN_DIR = os.path.join(SPLIT_DIR, 'train')
VAL_DIR = os.path.join(SPLIT_DIR, 'val')
TEST_DIR = os.path.join(SPLIT_DIR, 'test')

if os.path.exists(SPLIT_DIR):
    print('Split directories already exist. Skipping split creation.')
    print(f'  Train: {sum(len(os.listdir(os.path.join(TRAIN_DIR, c))) for c in os.listdir(TRAIN_DIR))} images')
    print(f'  Val:   {sum(len(os.listdir(os.path.join(VAL_DIR, c))) for c in os.listdir(VAL_DIR))} images')
    print(f'  Test:  {sum(len(os.listdir(os.path.join(TEST_DIR, c))) for c in os.listdir(TEST_DIR))} images')
elif 'DATASET_ROOT' in locals() and DATASET_ROOT:
    print('Creating stratified 80/10/10 split with seed=42...')
    np.random.seed(SEED)

    for cls in CLASS_NAMES:
        os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
        os.makedirs(os.path.join(TEST_DIR, cls), exist_ok=True)

        src_dir = os.path.join(DATASET_ROOT, cls)
        images = sorted(os.listdir(src_dir))

        # 80% train, 20% temp (val + test)
        train_imgs, temp_imgs = train_test_split(images, test_size=0.2, random_state=SEED)
        # Split 20% temp into 10% val and 10% test
        val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.5, random_state=SEED)

        for img in train_imgs:
            shutil.copy2(os.path.join(src_dir, img), os.path.join(TRAIN_DIR, cls, img))
        for img in val_imgs:
            shutil.copy2(os.path.join(src_dir, img), os.path.join(VAL_DIR, cls, img))
        for img in test_imgs:
            shutil.copy2(os.path.join(src_dir, img), os.path.join(TEST_DIR, cls, img))

    train_count = sum(len(os.listdir(os.path.join(TRAIN_DIR, c))) for c in os.listdir(TRAIN_DIR))
    val_count = sum(len(os.listdir(os.path.join(VAL_DIR, c))) for c in os.listdir(VAL_DIR))
    test_count = sum(len(os.listdir(os.path.join(TEST_DIR, c))) for c in os.listdir(TEST_DIR))

    print(f'✅ Split creation complete!')
    print(f'   Train: {train_count} images ({train_count/40:.0f} per class)')
    print(f'   Val:   {val_count} images ({val_count/80:.0f} per class)')
    print(f'   Test:  {test_count} images ({test_count/80:.0f} per class)')

# --- CELL 5 ---
# ============================================================
# Load Existing Model (.keras)
# ============================================================
MODEL_PATH = '/content/nutriscan_model_finetuned.keras'
if os.path.exists(MODEL_PATH):
    existing_model = load_model(MODEL_PATH)
    print('=' * 60)
    print('EXISTING MODEL ARCHITECTURE SUMMARY')
    print('=' * 60)
    print(f'Input shape:  {existing_model.input_shape}')
    print(f'Output shape: {existing_model.output_shape}')
    print(f'Output units: {existing_model.output_shape[-1]}')
    existing_model.summary()
else:
    print('⚠️ nutriscan_model_finetuned.keras not found in /content/')
    existing_model = None

# --- CELL 6 ---
# ============================================================
# Preprocessing Auto-Detection for Existing Model
# ============================================================
if existing_model is not None and 'DATASET_ROOT' in locals() and DATASET_ROOT:
    print('Testing 3 preprocessing modes on sample images...')
    sample_paths, sample_labels = [], []
    for cls_idx in range(10):
        cls = CLASS_NAMES[cls_idx]
        cls_dir = os.path.join(DATASET_ROOT, cls)
        img_name = sorted(os.listdir(cls_dir))[0]
        sample_paths.append(os.path.join(cls_dir, img_name))
        sample_labels.append(cls_idx)

    correct_raw, correct_scaled, correct_mnv2 = 0, 0, 0
    for path, true_label in zip(sample_paths, sample_labels):
        img = load_img(path, target_size=IMG_SIZE)
        arr = img_to_array(img)
        batch = np.expand_dims(arr, axis=0)

        if np.argmax(existing_model.predict(batch, verbose=0)) == true_label:
            correct_raw += 1
        if np.argmax(existing_model.predict(batch / 255.0, verbose=0)) == true_label:
            correct_scaled += 1
        if np.argmax(existing_model.predict(mnv2_preprocess(batch.copy()), verbose=0)) == true_label:
            correct_mnv2 += 1

    print(f'Sample test accuracy per mode:')
    print(f'  Raw (0-255): {correct_raw}/10')
    print(f'  Scaled (0-1): {correct_scaled}/10')
    print(f'  MobileNetV2 preprocess (-1 to 1): {correct_mnv2}/10')
    EXISTING_RESCALE = None if correct_raw >= correct_scaled else 1.0/255.0
    EXISTING_PREPROCESS = None
else:
    EXISTING_RESCALE = None
    EXISTING_PREPROCESS = None

# --- CELL 7 ---
# ============================================================
# Experiment A: Predictions & Evaluation Metrics
# ============================================================
if existing_model is not None and os.path.exists(TEST_DIR):
    expA_datagen = ImageDataGenerator(rescale=EXISTING_RESCALE, preprocessing_function=EXISTING_PREPROCESS)
    expA_test_gen = expA_datagen.flow_from_directory(TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='sparse', shuffle=False)
    expA_test_gen.reset()
    expA_predictions = existing_model.predict(expA_test_gen, verbose=1)
    expA_y_pred = np.argmax(expA_predictions, axis=1)
    expA_y_true = expA_test_gen.classes

    expA_accuracy = accuracy_score(expA_y_true, expA_y_pred)
    expA_precision = precision_score(expA_y_true, expA_y_pred, average='macro', zero_division=0)
    expA_recall = recall_score(expA_y_true, expA_y_pred, average='macro', zero_division=0)
    expA_f1 = f1_score(expA_y_true, expA_y_pred, average='macro', zero_division=0)

    print('=' * 65)
    print('  EXPERIMENT A: EXISTING MODEL (EXPLORATORY)')
    print('=' * 65)
    print(f'  Test Accuracy:     {expA_accuracy*100:.2f}%')
    print(f'  Precision (macro): {expA_precision*100:.2f}%')
    print(f'  Recall (macro):    {expA_recall*100:.2f}%')
    print(f'  F1-Score (macro):  {expA_f1*100:.2f}%')
    print('=' * 65)

    expA_cm = confusion_matrix(expA_y_true, expA_y_pred, labels=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(26, 22))
    sns.heatmap(expA_cm, annot=False, cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, linewidths=0.3, linecolor='lightgray')
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    ax.set_title(f'Experiment A: Existing Model — Confusion Matrix (Exploratory)\nAccuracy: {expA_accuracy*100:.2f}%', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    plt.savefig('/content/expA_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
else:
    expA_accuracy, expA_precision, expA_recall, expA_f1 = 0, 0, 0, 0
    print('Skipping Experiment A (model file or test dir not present).')

# --- CELL 8 ---
# ============================================================
# Data Generators for Experiment B
# ============================================================
if os.path.exists(TRAIN_DIR):
    train_datagen = ImageDataGenerator(
        preprocessing_function=mnv2_preprocess,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    eval_datagen = ImageDataGenerator(preprocessing_function=mnv2_preprocess)

    train_gen = train_datagen.flow_from_directory(TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True, seed=SEED)
    val_gen = eval_datagen.flow_from_directory(VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False)
    test_gen = eval_datagen.flow_from_directory(TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False)

    print(f'Train: {train_gen.samples} | Val: {val_gen.samples} | Test: {test_gen.samples}')
else:
    print('⚠️ Train directory not found. Please create the split first in Step 3.')

# --- CELL 9 ---
# ============================================================
# Build MobileNetV2 Architecture
# ============================================================
tf.random.set_seed(SEED)

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.2)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

retrain_model = Model(inputs=base_model.input, outputs=output)
retrain_model.compile(optimizer=Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

print(f'Total params: {retrain_model.count_params():,}')

# --- CELL 10 ---
# ============================================================
# Phase 1: Train Classification Head (Frozen Base)
# ============================================================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)
]

if 'train_gen' in locals():
    print('Starting Phase 1 Training (Feature Extraction)...')
    history_phase1 = retrain_model.fit(train_gen, epochs=20, validation_data=val_gen, callbacks=callbacks, verbose=1)
else:
    print('Skipping training (train_gen not defined).')

# --- CELL 11 ---
# ============================================================
# Phase 2: Fine-Tuning (Unfreeze Top 30 Layers)
# ============================================================
if 'train_gen' in locals():
    print('Starting Phase 2 Fine-Tuning...')
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    retrain_model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    history_phase2 = retrain_model.fit(train_gen, epochs=15, validation_data=val_gen, callbacks=callbacks, verbose=1)
else:
    print('Skipping fine-tuning.')

# --- CELL 12 ---
# ============================================================
# Experiment B: Evaluate on Held-Out Test Set
# ============================================================
if 'test_gen' in locals():
    test_gen.reset()
    expB_predictions = retrain_model.predict(test_gen, verbose=1)
    expB_y_pred = np.argmax(expB_predictions, axis=1)
    expB_y_true = test_gen.classes

    expB_accuracy = accuracy_score(expB_y_true, expB_y_pred)
    expB_precision = precision_score(expB_y_true, expB_y_pred, average='macro', zero_division=0)
    expB_recall = recall_score(expB_y_true, expB_y_pred, average='macro', zero_division=0)
    expB_f1 = f1_score(expB_y_true, expB_y_pred, average='macro', zero_division=0)

    print('=' * 65)
    print('  EXPERIMENT B: RETRAINED MODEL (UNBIASED TEST EVALUATION)')
    print('=' * 65)
    print(f'  Test Accuracy:     {expB_accuracy*100:.2f}%')
    print(f'  Precision (macro): {expB_precision*100:.2f}%')
    print(f'  Recall (macro):    {expB_recall*100:.2f}%')
    print(f'  F1-Score (macro):  {expB_f1*100:.2f}%')
    print('=' * 65)
else:
    expB_accuracy, expB_precision, expB_recall, expB_f1 = 0, 0, 0, 0

# --- CELL 13 ---
# ============================================================
# Training History Curves (Accuracy & Loss)
# ============================================================
if 'history_phase1' in locals() and 'history_phase2' in locals():
    combined_acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy']
    combined_val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
    combined_loss = history_phase1.history['loss'] + history_phase2.history['loss']
    combined_val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss']
    total_epochs = len(combined_acc)
    phase1_epochs = len(history_phase1.history['accuracy'])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].plot(range(1, total_epochs+1), [a*100 for a in combined_acc], 'b-o', label='Training Acc')
    axes[0].plot(range(1, total_epochs+1), [a*100 for a in combined_val_acc], 'r-s', label='Val Acc')
    axes[0].axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--', label='Fine-tuning')
    axes[0].set_title('Training & Validation Accuracy')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy (%)'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, total_epochs+1), combined_loss, 'b-o', label='Training Loss')
    axes[1].plot(range(1, total_epochs+1), combined_val_loss, 'r-s', label='Val Loss')
    axes[1].axvline(x=phase1_epochs + 0.5, color='gray', linestyle='--', label='Fine-tuning')
    axes[1].set_title('Training & Validation Loss')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.savefig('/content/expB_training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
else:
    print('Skipping training curves (training not run yet).')

# --- CELL 14 ---
# ============================================================
# Experiment B: Confusion Matrix
# ============================================================
if 'expB_y_pred' in locals():
    expB_cm = confusion_matrix(expB_y_true, expB_y_pred, labels=range(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(26, 22))
    sns.heatmap(expB_cm, annot=False, cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, linewidths=0.3, linecolor='lightgray')
    ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
    ax.set_title(f'Experiment B: Retrained MobileNetV2 — Confusion Matrix\nAccuracy: {expB_accuracy*100:.2f}% (80/10/10 split)', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=90, fontsize=6); plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    plt.savefig('/content/expB_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

# --- CELL 15 ---
# ============================================================
# Experiment B: Sample Predictions Grid
# ============================================================
if 'expB_y_pred' in locals() and 'test_gen' in locals():
    test_gen.reset()
    filenames = test_gen.filenames
    correct_indices = np.where(expB_y_pred == expB_y_true)[0]
    incorrect_indices = np.where(expB_y_pred != expB_y_true)[0]

    np.random.seed(SEED)
    n_samples = min(5, len(correct_indices))
    n_incorrect = min(n_samples, len(incorrect_indices))
    sample_correct = np.random.choice(correct_indices, n_samples, replace=False) if n_samples > 0 else []
    sample_incorrect = np.random.choice(incorrect_indices, n_incorrect, replace=False) if n_incorrect > 0 else []

    if n_samples > 0:
        fig, axes = plt.subplots(2, n_samples, figsize=(4*n_samples, 9), squeeze=False)
        fig.suptitle('Experiment B: Sample Predictions (Retrained MobileNetV2)', fontsize=16, fontweight='bold', y=1.02)

        for col, idx in enumerate(sample_correct):
            img = plt.imread(os.path.join(TEST_DIR, filenames[idx]))
            axes[0, col].imshow(img)
            axes[0, col].set_title(f'Correct: {CLASS_NAMES[expB_y_true[idx]]}', fontsize=9, color='green', fontweight='bold')
            axes[0, col].set_xlabel(f'Pred: {CLASS_NAMES[expB_y_pred[idx]]}\nConf: {expB_predictions[idx][expB_y_pred[idx]]*100:.1f}%', fontsize=8)
            axes[0, col].set_xticks([]); axes[0, col].set_yticks([])

        for col, idx in enumerate(sample_incorrect):
            img = plt.imread(os.path.join(TEST_DIR, filenames[idx]))
            axes[1, col].imshow(img)
            axes[1, col].set_title(f'Wrong — True: {CLASS_NAMES[expB_y_true[idx]]}', fontsize=9, color='red', fontweight='bold')
            axes[1, col].set_xlabel(f'Pred: {CLASS_NAMES[expB_y_pred[idx]]}\nConf: {expB_predictions[idx][expB_y_pred[idx]]*100:.1f}%', fontsize=8)
            axes[1, col].set_xticks([]); axes[1, col].set_yticks([])

        for col in range(len(sample_incorrect), n_samples):
            axes[1, col].axis('off')

        axes[0, 0].set_ylabel('CORRECT', fontsize=12, fontweight='bold', color='green')
        axes[1, 0].set_ylabel('INCORRECT', fontsize=12, fontweight='bold', color='red')
        plt.tight_layout()
        plt.savefig('/content/expB_sample_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()

# --- CELL 16 ---
# ============================================================
# Side-by-Side Comparison Table
# ============================================================
print('=' * 75)
print('  EXPERIMENT COMPARISON SUMMARY')
print('=' * 75)
print(f'{"Metric":<25s} {"Exp A (Exploratory)":>20s} {"Exp B (Unbiased)":>20s}')
print('-' * 75)
print(f'{"Test Accuracy":<25s} {expA_accuracy*100:>19.2f}% {expB_accuracy*100:>19.2f}%')
print(f'{"Precision (macro)":<25s} {expA_precision*100:>19.2f}% {expB_precision*100:>19.2f}%')
print(f'{"Recall (macro)":<25s} {expA_recall*100:>19.2f}% {expB_recall*100:>19.2f}%')
print(f'{"F1-Score (macro)":<25s} {expA_f1*100:>19.2f}% {expB_f1*100:>19.2f}%')
print('=' * 75)

# --- CELL 17 ---
# ============================================================
# Export All Figures & Metric Artifacts
# ============================================================
results_dir = '/content/nutriscan_results'
os.makedirs(results_dir, exist_ok=True)

all_files = [
    'expA_confusion_matrix.png',
    'expB_training_curves.png',
    'expB_confusion_matrix.png',
    'expB_sample_predictions.png'
]

copied = 0
for f in all_files:
    src = f'/content/{f}'
    if os.path.exists(src):
        shutil.copy(src, os.path.join(results_dir, f))
        copied += 1

zip_out = '/content/nutriscan_results.zip'
if os.path.exists(zip_out):
    os.remove(zip_out)
shutil.make_archive('/content/nutriscan_results', 'zip', results_dir)
print(f'✅ Successfully packed {copied} artifact figures into {zip_out}')
