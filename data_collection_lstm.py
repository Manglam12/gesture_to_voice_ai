import cv2
import mediapipe as mp
import numpy as np
import os

# 1. SETTINGS FOR LSTM DATA
ACTIONS = ['hello', 'thanks', 'help'] # Aapke motion wale ishaare
NO_SEQUENCES = 30                     # Har ishare ke 30 video banayenge
SEQUENCE_LENGTH = 30                  # Har video mein 30 frame (1 second) honge
DATA_PATH = os.path.join('lstm_dataset')

# Folders banayein
for action in ACTIONS:
    for sequence in range(NO_SEQUENCES):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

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
    return np.zeros(63) # Agar haath nahi dikha toh 63 zeros bhej do

def collect_data():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5)
    mp_draw = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0)

    print("\n🎥 LSTM MOTION DATA COLLECTION STARTED")
    
    for action in ACTIONS:
        print(f"\n👉 DHYAAN DEIN: Ab '{action}' ke liye motion record hoga.")
        cv2.waitKey(3000) # 3 second ka break tayari ke liye
        
        for sequence in range(NO_SEQUENCES):
            for frame_num in range(SEQUENCE_LENGTH):
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                if results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

                # Screen instructions
                if frame_num == 0:
                    cv2.putText(frame, 'STARTING COLLECTION...', (120,200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4)
                    cv2.putText(frame, f'Collecting video {sequence} for {action}', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    cv2.imshow('LSTM Data Collection', frame)
                    cv2.waitKey(1000) # Har naye video se pehle 1 second rukein
                else:
                    cv2.putText(frame, f'Collecting video {sequence} for {action}', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    cv2.imshow('LSTM Data Collection', frame)

                # Data extract aur save karna (.npy format mein)
                keypoints = extract_smart_landmarks(results)
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ LSTM Data Collection Complete!")

if __name__ == "__main__":
    collect_data()