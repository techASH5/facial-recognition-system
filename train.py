import cv2
import face_recognition
import pickle
import os
from tqdm import tqdm

DATA_FILE = "face_data.pkl"
KNOWN_FACES_DIR = "known_faces"

def train():
    known_encodings = []
    known_names = []

    print(f"🚀 Training started. Scanning {KNOWN_FACES_DIR} folder...")

    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"❌ Error: {KNOWN_FACES_DIR} directory not found.")
        return

    # Iterate through each person in known_faces
    for name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        
        if not os.path.isdir(person_dir):
            continue

        print(f"👤 Processing: {name}")
        
        for filename in tqdm(os.listdir(person_dir)):
            filepath = os.path.join(person_dir, filename)
            
            try:
                # Load image
                image = face_recognition.load_image_file(filepath)
                
                # Get encodings
                encodings = face_recognition.face_encodings(image)
                
                if len(encodings) > 0:
                    known_encodings.append(encodings[0])
                    known_names.append(name)
                else:
                    print(f"⚠️ Warning: No face found in {filename}. Skipping.")
                    
            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

    # Save to pickle file
    print(f"💾 Saving {len(known_encodings)} encodings to {DATA_FILE}...")
    with open(DATA_FILE, "wb") as f:
        pickle.dump((known_encodings, known_names), f)
        
    print("✅ Training complete!")

if __name__ == "__main__":
    train()
