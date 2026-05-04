import urllib.request
import os

# This downloads the YOLOv8 AI model for drone detection
# Run this file only ONCE - after that the model is saved

os.makedirs('models', exist_ok=True)

print("Downloading YOLOv8s model...")
print("File size: about 22 MB")
print("This may take 5-10 minutes on slow internet.")
print("Do NOT close VS Code while downloading.")

url = 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt'
save_path = 'models/yolov8s.pt'

def progress(count, block_size, total_size):
    done = count * block_size
    if total_size > 0:
        pct = min(100, done * 100 // total_size)
        mb = done / 1024 / 1024
        tot = total_size / 1024 / 1024
        print(f"  {pct}%  ({mb:.1f} MB of {tot:.1f} MB)", end='\r')

urllib.request.urlretrieve(url, save_path, progress)

print("")
print("Download complete!")
print(f"Model saved to: {save_path}")
print("Move to the next step - create detector.py")

if os.path.getsize(save_path) < 1000000:
    print("WARNING: File seems too small - download may have failed")
    print("Run this file again.")
else:
    print("File size check: OK")