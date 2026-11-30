import os
import kagglehub

print("Dataset Is Dowlaoding... ⏳")
path = kagglehub.dataset_download("nischaydnk/isic-2020-jpg-224x224-resized")
print("Dataset save here:", path)

# Path ko save kar lete hain taake baqi files use kar sakein
os.makedirs("data", exist_ok=True)
with open("data/dataset_path.txt", "w") as f:
    f.write(path)


print("\nDataset structure:")
for root, dirs, files in os.walk(path):
    level = root.replace(path, "").count(os.sep)
    if level > 2:
        continue
    print("  " * level + os.path.basename(root) + "/", f"({len(files)} files)")
    for f in files[:3]:
        print("  " * (level + 1) + f)