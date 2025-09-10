import os
import subprocess

# === CONFIGURATION ===
openface_dir = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFace_2.2.0_win_x64"
feature_exe = os.path.join(openface_dir, "FeatureExtraction.exe")
video_folder = r"C:\Users\91707\Desktop\Deepfake ML project\Celeb-DF-v2\Celeb-synthesis"     # Folder with your videos
output_folder = r"C:\Users\91707\Desktop\Deepfake ML project\OpenFaceOutput_synthesis"                     # Where outputs should go

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Process all .mp4 files
for filename in os.listdir(video_folder):
    if filename.lower().endswith(".mp4"):
        input_path = os.path.join(video_folder, filename)
        print(f"Processing: {filename}")

        # Run FeatureExtraction.exe command
        command = [
            feature_exe,
            "-f", input_path,
            "-aus",
            "-out_dir", output_folder
        ]

        subprocess.run(command, shell=True)

print(" All videos processed.")
