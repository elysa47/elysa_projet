import os
import glob

def rename_split(split):
    img_dir = f"data/{split}/images"
    lbl_dir = f"data/{split}/labels"
    
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.*")))
    print(f"Renaming {len(imgs)} images in {split}...")
    
    for i, img_path in enumerate(imgs):
        ext = os.path.splitext(img_path)[1]
        new_name = f"{split}_{i:05d}"
        
        new_img_path = os.path.join(img_dir, new_name + ext)
        
        # Correspondance label
        old_lbl_path = img_path.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
        new_lbl_path = os.path.join(lbl_dir, new_name + ".txt")
        
        try:
            if os.path.exists(old_lbl_path):
                os.rename(old_lbl_path, new_lbl_path)
            os.rename(img_path, new_img_path)
        except Exception as e:
            print(f"Error renaming {img_path}: {e}")

if __name__ == "__main__":
    for s in ["train", "valid", "test"]:
        if os.path.exists(f"data/{s}"):
            rename_split(s)
    print("Done!")
