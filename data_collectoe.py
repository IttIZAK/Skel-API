import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import glob
from pathlib import Path
import pandas as pd
import sys

# ฟังก์ชันช่วยพิมพ์ข้อความที่รองรับ Unicode ใน Windows console
def safe_print(text):
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode('utf-8', errors='replace').decode(sys.stdout.encoding, errors='replace'))

class ImagePoseDataCollector:
    def __init__(self, data_folder=r"C:\Project\Model-Skeletion-Dectection\Model\data"):
        self.data_folder = data_folder
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.data = []
        
        # Support multiple image file types
        self.image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.webp']
        
    def calculate_angle(self, a, b, c):
        """Calculate angle between 3 points"""
        a, b, c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        return 360 - angle if angle > 180 else angle
    
    def extract_features(self, landmarks):
        """Extract features from pose landmarks"""
        lm = landmarks.landmark
        
        def get_coords(idx):
            return [lm[idx].x, lm[idx].y]
        
        try:
            features = [
                # Right leg angle (knee)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_HIP.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_KNEE.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_ANKLE.value)
                ),
                # Torso-right leg angle (hip)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_HIP.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_KNEE.value)
                ),
                # Right arm angle (elbow)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value)
                ),
                # Left leg angle (knee)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_HIP.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_KNEE.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value)
                ),
                # Torso-left leg angle (hip)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_HIP.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_KNEE.value)
                ),
                # Left arm angle (elbow)
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_WRIST.value)
                ),
                # Right shoulder angle
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value)
                ),
                # Left shoulder angle
                self.calculate_angle(
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value),
                    get_coords(mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value),
                    get_coords(mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value)
                )
            ]
            return features
        except Exception as e:
            safe_print(f"Error extracting features: {e}")
            return None
    
    def get_all_images(self):
        """Find all image files in the folder"""
        all_images = []
        
        for ext in self.image_extensions:
            pattern = os.path.join(self.data_folder, "**", ext)
            images = glob.glob(pattern, recursive=True)
            all_images.extend(images)
        
        return sorted(all_images)
    
    def organize_by_pose(self):
        """Group images by folder name or filename"""
        pose_groups = {}
        all_images = self.get_all_images()
        
        for img_path in all_images:
            path_obj = Path(img_path)
            
            # Try using parent folder name as pose name
            pose_name = path_obj.parent.name.lower()
            
            # If no subfolder, try from filename
            if pose_name == 'data' or pose_name == os.path.basename(self.data_folder):
                filename = path_obj.stem.lower()
                for pose in ['squat', 'pushup', 'situp', 'plank', 'standing', 'walking', 'lunges']:
                    if pose in filename:
                        pose_name = pose
                        break
                else:
                    pose_name = 'unknown'
            
            if pose_name not in pose_groups:
                pose_groups[pose_name] = []
            pose_groups[pose_name].append(img_path)
        
        return pose_groups
    
    def collect_from_images(self, save_processed=False):
        """Collect data from all image files"""
        if not os.path.exists(self.data_folder):
            safe_print(f"Data folder not found: {self.data_folder}")
            return
        
        safe_print(f"Searching images in folder: {self.data_folder}")
        
        pose_groups = self.organize_by_pose()
        
        if not pose_groups:
            safe_print("No image files found")
            return
        
        safe_print(f"Found poses:")
        for pose, images in pose_groups.items():
            safe_print(f"   - {pose}: {len(images)} images")
        
        # Create folder to save processed images if requested
        if save_processed:
            processed_folder = os.path.join(os.path.dirname(self.data_folder), "processed")
            os.makedirs(processed_folder, exist_ok=True)
        
        total_processed = 0
        successful_extractions = 0
        
        with mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5
        ) as pose:
            
            for pose_name, image_paths in pose_groups.items():
                safe_print(f"\nProcessing pose: {pose_name}")
                pose_success = 0
                
                for img_path in image_paths:
                    try:
                        # Read image
                        image = cv2.imread(img_path)
                        if image is None:
                            safe_print(f"Cannot read file: {img_path}")
                            continue
                        
                        # Convert to RGB
                        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        
                        # Process with MediaPipe
                        results = pose.process(rgb_image)
                        
                        if results.pose_landmarks:
                            # Extract features
                            features = self.extract_features(results.pose_landmarks)
                            
                            if features is not None:
                                self.data.append(features + [pose_name])
                                pose_success += 1
                                successful_extractions += 1
                                
                                # Save images with landmarks (if requested)
                                if save_processed:
                                    annotated_image = image.copy()
                                    self.mp_drawing.draw_landmarks(
                                        annotated_image, 
                                        results.pose_landmarks, 
                                        mp.solutions.pose.POSE_CONNECTIONS
                                    )
                                    
                                    output_path = os.path.join(
                                        processed_folder, 
                                        f"{pose_name}_{os.path.basename(img_path)}"
                                    )
                                    cv2.imwrite(output_path, annotated_image)
                        else:
                            safe_print(f"Pose landmarks not found: {os.path.basename(img_path)}")
                        
                        total_processed += 1
                        
                        # Show progress every 50 images
                        if total_processed % 50 == 0:
                            safe_print(f"   Processed: {total_processed} images")
                            
                    except Exception as e:
                        safe_print(f"Error processing {img_path}: {e}")
                
                safe_print(f"   Success: {pose_success}/{len(image_paths)} images")
        
        safe_print(f"\nSummary of data collection:")
        safe_print(f"   Total images processed: {total_processed}")
        safe_print(f"   Successful feature extractions: {successful_extractions}")
        safe_print(f"   Total data rows collected: {len(self.data)}")
        
        return len(self.data) > 0
    
    def preview_data(self, num_samples=5):
        """Preview collected data"""
        if not self.data:
            safe_print("No data available. Please call collect_from_images() first")
            return
        
        safe_print(f"\nSample data ({num_samples} rows):")
        headers = ['right_knee', 'right_hip', 'right_elbow', 'left_knee', 
                  'left_hip', 'left_elbow', 'right_shoulder', 'left_shoulder', 'pose']
        
        safe_print(f"{'Index':<6} {' | '.join([h[:12] for h in headers])}")
        safe_print("-" * 120)
        
        for i, row in enumerate(self.data[:num_samples]):
            values = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
            formatted_values = [v[:12].ljust(12) for v in values]
            safe_print(f"{i+1:<6} {' | '.join(formatted_values)}")
        
        # Show count by pose
        poses = [row[-1] for row in self.data]
        pose_counts = {}
        for pose in poses:
            pose_counts[pose] = pose_counts.get(pose, 0) + 1
        
        safe_print(f"\nData count by pose:")
        for pose, count in sorted(pose_counts.items()):
            safe_print(f"   {pose}: {count} samples")
    
    def save_data(self, filename='pose_data_from_images.csv'):
        """Save collected data to CSV"""
        if not self.data:
            safe_print("No data to save")
            return False
        
        headers = ['right_knee', 'right_hip', 'right_elbow', 'left_knee', 
                  'left_hip', 'left_elbow', 'right_shoulder', 'left_shoulder', 'pose']
        
        # Create output folder if not exist
        output_dir = os.path.join(os.path.dirname(self.data_folder), 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(self.data)
        
        safe_print(f"Saved {len(self.data)} rows to file: {output_path}")
        return True
    
    def create_balanced_dataset(self, min_samples_per_pose=50):
        """Create balanced dataset with minimum samples per pose"""
        if not self.data:
            safe_print("No data available")
            return
        
        # Group data by pose
        pose_data = {}
        for row in self.data:
            pose = row[-1]
            if pose not in pose_data:
                pose_data[pose] = []
            pose_data[pose].append(row)
        
        # Create balanced dataset
        balanced_data = []
        
        safe_print(f"\nCreating balanced dataset (minimum {min_samples_per_pose} samples per pose):")
        
        import random
        
        for pose, data_list in pose_data.items():
            available = len(data_list)
            
            if available < min_samples_per_pose:
                safe_print(f"   {pose}: only {available} samples (less than minimum)")
                # Use all available
                balanced_data.extend(data_list)
            else:
                # Random select
                selected = random.sample(data_list, min_samples_per_pose)
                balanced_data.extend(selected)
                safe_print(f"   {pose}: selected {min_samples_per_pose} from {available} samples")
        
        # Shuffle dataset
        random.shuffle(balanced_data)
        
        self.balanced_data = balanced_data
        safe_print(f"\nBalanced dataset size: {len(balanced_data)} samples")
        
        return balanced_data
    
    def save_balanced_data(self, filename='balanced_pose_data.csv'):
        """Save balanced dataset to CSV"""
        if not hasattr(self, 'balanced_data') or not self.balanced_data:
            safe_print("No balanced dataset available. Please call create_balanced_dataset() first")
            return False
        
        headers = ['right_knee', 'right_hip', 'right_elbow', 'left_knee', 
                  'left_hip', 'left_elbow', 'right_shoulder', 'left_shoulder', 'pose']
        
        output_dir = os.path.join(os.path.dirname(self.data_folder), 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, filename)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(headers)
            writer.writerows(self.balanced_data)
        
        safe_print(f"Saved balanced dataset to file: {output_path}")
        return True


# Usage example
if __name__ == "__main__":
    # Change path to your dataset folder
    data_folder = r"C:\Project\Model-Skeletion-Dectection\Model\data"
    
    collector = ImagePoseDataCollector(data_folder)
    
    safe_print("Start collecting data from image files...")
    
    # Collect data from images
    if collector.collect_from_images(save_processed=False):  # Set True to save images with landmarks
        
        # Preview collected data
        collector.preview_data()
        
        # Save full dataset
        collector.save_data('pose_data_from_images.csv')
        
        # Create balanced dataset
        collector.create_balanced_dataset(min_samples_per_pose=30)
        collector.save_balanced_data('balanced_pose_data.csv')
        
        safe_print("\nData collection complete!")
        safe_print("Generated files:")
        safe_print("   - pose_data_from_images.csv (full dataset)")
        safe_print("   - balanced_pose_data.csv (balanced dataset)")
        
    else:
        safe_print("Data collection failed.")
