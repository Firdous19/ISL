# import tensorflow as tf
# import pickle
# import numpy as np
# import mediapipe as mp
# import cv2
# import sys
# import os

# # Import architecture
# try:
#     from model_arch import create_model
# except ImportError:
#     sys.path.append(os.path.dirname(__file__))
#     from model_arch import create_model

# class ISLPredictor:
#     def __init__(self, model_path, label_path):
#         # Load Labels
#         with open(label_path, 'rb') as f:
#             self.le = pickle.load(f)
        
#         num_classes = len(self.le.classes_)
        
#         # Build Model (Input 84)
#         self.model = create_model((84,), num_classes)
#         try:
#             self.model.load_weights(model_path)
#         except Exception as e:
#             print(f"Error loading weights: {e}")
            
#         # MediaPipe Setup (Max 2 Hands)
#         self.mp_hands = mp.solutions.hands
#         self.hands = self.mp_hands.Hands(
#             static_image_mode=False, 
#             max_num_hands=2, 
#             min_detection_confidence=0.5
#         )
#         self.mp_draw = mp.solutions.drawing_utils

#     def get_normalized_landmarks(self, landmarks):
#         """Same logic as prepare_data.py"""
#         wrist = landmarks.landmark[0]
#         temp_lm_list = []
#         x_values = []
#         y_values = []
        
#         for lm in landmarks.landmark:
#             x = lm.x - wrist.x
#             y = lm.y - wrist.y
#             temp_lm_list.append([x, y])
#             x_values.append(x)
#             y_values.append(y)
        
#         max_val = max(
#             max(abs(x) for x in x_values), 
#             max(abs(y) for y in y_values)
#         )
#         if max_val == 0: max_val = 1
            
#         final_list = []
#         for coords in temp_lm_list:
#             final_list.append(coords[0] / max_val)
#             final_list.append(coords[1] / max_val)
            
#         return final_list

#     def predict(self, frame):
#         img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = self.hands.process(img_rgb)
        
#         prediction = "..."
#         confidence = 0.0
        
#         # 1. Default to Zeros [0.0] * 84
#         lh_data = [0.0] * 42
#         rh_data = [0.0] * 42
        
#         hand_detected = False

#         if results.multi_hand_landmarks and results.multi_handedness:
#             hand_detected = True
#             for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
#                 # Draw Visuals
#                 self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
#                 # Get Label (Left/Right)
#                 hand_label = results.multi_handedness[idx].classification[0].label
#                 normalized_lm = self.get_normalized_landmarks(hand_landmarks)
                
#                 if hand_label == 'Left':
#                     lh_data = normalized_lm
#                 else:
#                     rh_data = normalized_lm

#         if hand_detected:
#             # 2. Combine into (1, 84) shape
#             input_data = np.array(lh_data + rh_data).reshape(1, 84)
            
#             # 3. Predict
#             probs = self.model.predict(input_data, verbose=0)
#             idx = np.argmax(probs)
#             prediction = self.le.inverse_transform([idx])[0]
#             confidence = np.max(probs)
                
#         return frame, prediction, confidence
import tensorflow as tf
import pickle
import numpy as np
import mediapipe as mp
import cv2
import sys
import os

try:
    from model_arch import create_model
except ImportError:
    sys.path.append(os.path.dirname(__file__))
    from model_arch import create_model

class ISLPredictor:
    def __init__(self, model_path, label_path):
        with open(label_path, 'rb') as f:
            self.le = pickle.load(f)
        
        num_classes = len(self.le.classes_)
        
        self.model = create_model((84,), num_classes)
        try:
            self.model.load_weights(model_path)
        except Exception as e:
            print(f"Error loading weights: {e}")
            
        self.mp_hands = mp.solutions.hands
        
        # --- TUNED SETTINGS FOR DUAL HANDS ---
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, 
            max_num_hands=2,               # Ensure this is 2
            min_detection_confidence=0.3,  # LOWERED: Picks up hands easier
            min_tracking_confidence=0.3    # LOWERED: Keeps tracking even if hands cross
        )
        self.mp_draw = mp.solutions.drawing_utils

    # ... (Keep the get_normalized_landmarks and predict functions exactly the same) ...
    def get_normalized_landmarks(self, landmarks):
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

    def predict(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        prediction = "..."
        confidence = 0.0
        
        lh_data = [0.0] * 42
        rh_data = [0.0] * 42
        
        hand_detected = False

        if results.multi_hand_landmarks and results.multi_handedness:
            hand_detected = True
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                
                # Check Classification
                # MediaPipe can sometimes confuse Left/Right when hands cross.
                # We trust the label it gives.
                hand_label = results.multi_handedness[idx].classification[0].label
                normalized_lm = self.get_normalized_landmarks(hand_landmarks)
                
                if hand_label == 'Left':
                    lh_data = normalized_lm
                else:
                    rh_data = normalized_lm

        if hand_detected:
            input_data = np.array(lh_data + rh_data).reshape(1, 84)
            probs = self.model.predict(input_data, verbose=0)
            idx = np.argmax(probs)
            prediction = self.le.inverse_transform([idx])[0]
            confidence = np.max(probs)
                
        return frame, prediction, confidence