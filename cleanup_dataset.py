import os
import shutil
import random

# Nos 15 meilleures classes
TOP15 = [15, 35, 24, 16, 28, 30, 25, 32, 33, 3, 37, 4, 19, 34, 12]
TOP15_STR = [str(x) for x in TOP15]

# Dossiers sources
TRAIN_LBL_DIR = 'Data_yolov8/labels/train'
TRAIN_IMG_DIR = 'Data_yolov8/images/train'

# Nouveaux dossiers de test
TEST_IMG_DIR = 'Data_yolov8/images/test'
TEST_LBL_DIR = 'Data_yolov8/labels/test'

os.makedirs(TEST_IMG_DIR, exist_ok=True)
os.makedirs(TEST_LBL_DIR, exist_ok=True)

print("Starting dataset cleanup and splitting...")

valid_pairs = []

# Lister les labels train
for f in os.listdir(TRAIN_LBL_DIR):
    if not f.endswith('.txt'):
        continue
        
    lbl_path = os.path.join(TRAIN_LBL_DIR, f)
    
    # Filtrer les lignes pour ne garder que le TOP 15
    with open(lbl_path, 'r') as file:
        lines = [l for l in file.readlines() if l.strip() and l.split()[0] in TOP15_STR]
        
    if lines:
        # On réécrit le fichier avec seulement les bonnes classes
        with open(lbl_path, 'w') as file:
            file.writelines(lines)
            
        # Trouver l'image correspondante
        base_name = os.path.splitext(f)[0]
        found_img = False
        for ext in ['.jpg', '.jpeg', '.png']:
            img_path = os.path.join(TRAIN_IMG_DIR, base_name + ext)
            if os.path.exists(img_path):
                valid_pairs.append((img_path, lbl_path))
                found_img = True
                break
        
        # Si pas d'image trouvée pour ce label, on supprime le label
        if not found_img:
            os.remove(lbl_path)
    else:
        # Si aucune classe du TOP15 n'est présente, on supprime le label
        # (L'image restera dans train mais ne sera pas utilisée par le dataset car sans label)
        os.remove(lbl_path)

print(f"Total valid images with top 15 classes: {len(valid_pairs)}")

# Mélanger et splitter 20% pour le test
random.shuffle(valid_pairs)
num_test = int(len(valid_pairs) * 0.2)
test_pairs = valid_pairs[:num_test]

for img, lbl in test_pairs:
    shutil.move(img, os.path.join(TEST_IMG_DIR, os.path.basename(img)))
    shutil.move(lbl, os.path.join(TEST_LBL_DIR, os.path.basename(lbl)))

print(f"Moved {num_test} images/labels to test folder.")
print(f"Dataset cleanup and split complete.")
