import cv2
import numpy as np
import os
import mediapipe as mp
import tensorflow as tf
import pyttsx3
import threading

# 1. LOCAL AUDIO SETUP (No API)
engine = pyttsx3.init()
is_speaking = False

def speak_text(text):
    global is_speaking
    if not is_speaking:
        is_speaking = True
        print(f"🔊 System Speaking: {text}")
        engine.say(text)
        engine.runAndWait()
        is_speaking = False

# 2. SMART EXTRACTION FUNCTION
def extract_smart_landmarks(results):
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            base_x = hand_landmarks.landmark[0].x
            base_y = hand_landmarks.landmark[0].y
            base_z = hand_landmarks.landmark[0].z
            
            temp_list = []
            for lm in hand_landmarks.landmark:
                temp_list.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
            
            max_val = max(list(map(abs, temp_list)))
            if max_val == 0: max_val = 1
            return np.array([n / max_val for n in temp_list])
    return np.zeros(63)

# 3. MAIN SYSTEM
def main():
    ACTIONS = np.array(['hello', 'thanks', 'help'])
    model = tf.keras.models.load_model('models/lstm_model.h5')
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils

    # Sequence variables (30 frames ka buffer)
    sequence = []
    sentence = []
    threshold = 0.85 # LSTM thoda confident hona chahiye

    cap = cv2.VideoCapture(0)
    print("🚀 OFFLINE LSTM SYSTEM STARTED!")

    while cap.isOpened():
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

        # 1. Feature Extraction
        keypoints = extract_smart_landmarks(results)
        sequence.append(keypoints)
        sequence = sequence[-30:] # Sirf aakhiri 30 frames (1 second) rakho

        # 2. Prediction (Jab 30 frames pure ho jayein)
        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            
            # Agar model bohot sure hai
            if res[np.argmax(res)] > threshold: 
                current_action = ACTIONS[np.argmax(res)]
                
                # Agar naya word hai, toh add karo aur bolo
                if len(sentence) > 0: 
                    if current_action != sentence[-1]:
                        sentence.append(current_action)
                        threading.Thread(target=speak_text, args=(current_action,), daemon=True).start()
                else:
                    sentence.append(current_action)
                    threading.Thread(target=speak_text, args=(current_action,), daemon=True).start()

            # Screen par text dikhane ke liye aakhiri 5 words rakhein
            if len(sentence) > 5: 
                sentence = sentence[-5:]

        # UI Print karna
        cv2.rectangle(frame, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(frame, ' '.join(sentence), (3,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Offline LSTM Gesture System', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()