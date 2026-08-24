import os
import json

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

possible_paths = [
    '/content/Indian Food Images',
    '/content/drive/MyDrive/NutriScan/Indian Food Images/Indian Food Images',
    './Indian Food Images/Indian Food Images',
    './Indian Food Images'
]

DATASET_ROOT = None
for p in possible_paths:
    if os.path.exists(p):
        DATASET_ROOT = p
        break

if DATASET_ROOT is None:
    print("Error: DATASET_ROOT not found")
    exit(1)

print(f"Using dataset root: {DATASET_ROOT}")

folder_names = sorted(os.listdir(DATASET_ROOT))
folder_names = [f for f in folder_names if os.path.isdir(os.path.join(DATASET_ROOT, f))]

print(f"Number of folders: {len(folder_names)}")
print(f"Number of CLASS_NAMES: {len(CLASS_NAMES)}")

missing_in_folders = set(CLASS_NAMES) - set(folder_names)
extra_in_folders = set(folder_names) - set(CLASS_NAMES)

print("\nClasses in CLASS_NAMES but MISSING in folders:")
print(sorted(list(missing_in_folders)))

print("\nFolders found but NOT in CLASS_NAMES:")
print(sorted(list(extra_in_folders)))
