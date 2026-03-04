from ultralytics.data.split_dota import split_trainval
from pathlib import Path
import time

data_root  = r"c:\Users\sanjay\matr\dota_train\dataset_raw"
save_dir   = r"c:\Users\sanjay\matr\dota_train\dataset_split"

print("Starting DOTA tiling — this may take 10-30 minutes...")
print(f"  data_root : {data_root}")
print(f"  save_dir  : {save_dir}")
print(f"  rates     : [0.5, 1.0, 1.5]  (multiscale)")
print(f"  gap       : 500 px (~50% overlap)\n")

t0 = time.time()

split_trainval(
    data_root=data_root,
    save_dir=save_dir,
    rates=[0.5, 1.0, 1.5],
    gap=500
)

elapsed = time.time() - t0
print(f"\nTiling completed in {elapsed/60:.1f} minutes")

train_imgs = list(Path(save_dir, "images", "train").glob("*.png"))
val_imgs   = list(Path(save_dir, "images", "val").glob("*.png"))
train_lbls = list(Path(save_dir, "labels", "train").glob("*.txt"))
val_lbls   = list(Path(save_dir, "labels", "val").glob("*.txt"))

print(f"Train patches : {len(train_imgs)} images | {len(train_lbls)} labels")
print(f"Val patches   : {len(val_imgs)} images | {len(val_lbls)} labels")
print("\n=== dataset_split is ready for training ===")
