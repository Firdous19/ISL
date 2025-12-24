import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

DATA_DIR = '../dataset'
OUTPUT_FILE = '../data/keypoints.csv'

# Initialize MediaPipe to detect up to 2 hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

data = []
labels = []

print("Extracting Single & Double Hand Landmarks...")

if not os.path.exists('../data'):
    os.makedirs('../data')

classes = os.listdir(DATA_DIR)

def get_normalized_landmarks(landmarks):
    wrist = landmarks.landmark[0]
    temp_lm_list = []
    x_values = []
    y_values = []
    
    for lm in landmarks.landmark:
        x = lm.x - wrist.x
        y = lm.y - wrist.y
        temp_lm_list.append([x, y])
        x_values.append(x)
        y_values.append(y)
    
    # Scale Normalization
    max_val = max(
        max(abs(x) for x in x_values), 
        max(abs(y) for y in y_values)
    )
    if max_val == 0: max_val = 1
        
    final_list = []
    for coords in temp_lm_list:
        final_list.append(coords[0] / max_val)
        final_list.append(coords[1] / max_val)
        
    return final_list

def flip_hands(lh_data, rh_data):
    """
    Creates a mirrored version of the hands.
    - Single Hand: Flips x coords and moves to other slot.
    - Double Hand: Flips x coords of both and SWAPS slots (Left becomes Right).
    """
    # Helper to flip X coordinates
    def flip_x(lm_list):
        if not lm_list or lm_list == [0.0]*42: return [0.0]*42
        flipped = []
        for i in range(0, len(lm_list), 2):
            flipped.append(lm_list[i] * -1) # Flip X
            flipped.append(lm_list[i+1])    # Keep Y
        return flipped

    aug_lh = flip_x(rh_data) # The Right hand becomes the Left hand (mirrored)
    aug_rh = flip_x(lh_data) # The Left hand becomes the Right hand (mirrored)
    return aug_lh, aug_rh


for category in classes:
    path = os.path.join(DATA_DIR, category)
    if not os.path.isdir(path): continue
    
    print(f"Processing {category}...")
    for img_name in os.listdir(path):
        img_path = os.path.join(path, img_name)
        try:
            image = cv2.imread(img_path)
            if image is None: continue
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            results = hands.process(rgb_image)
            
            # Prepare empty slots for this ONE image
            lh_data = [0.0] * 42
            rh_data = [0.0] * 42
            hand_present = False
            
            if results.multi_hand_landmarks and results.multi_handedness:
                hand_present = True
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Check Label
                    hand_label = results.multi_handedness[idx].classification[0].label
                    normalized_lm = get_normalized_landmarks(hand_landmarks)
                    
                    if hand_label == 'Left':
                        lh_data = normalized_lm
                    else:
                        rh_data = normalized_lm
            
            if hand_present:
                # 1. SAVE ORIGINAL (Combined)
                data.append(lh_data + rh_data)
                labels.append(category)
                
                # 2. SAVE AUGMENTED (Mirrored)
                # This handles both single and double hands correctly
                aug_lh, aug_rh = flip_hands(lh_data, rh_data)
                data.append(aug_lh + aug_rh)
                labels.append(category)

        except Exception as e:
            pass

print("Shuffling and Saving...")
df = pd.DataFrame(data)
df['label'] = labels
df = df.sample(frac=1).reset_index(drop=True)
df.to_csv(OUTPUT_FILE, index=False)
print(f"Done! Saved {len(df)} samples (Original + Augmented) to {OUTPUT_FILE}")