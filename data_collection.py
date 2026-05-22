import cv2
import mediapipe as mp
import csv
import os

def collect_data():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    mp_draw = mp.solutions.drawing_utils

    os.makedirs('dataset', exist_ok=True)
    csv_file = 'dataset/gesture_data.csv'

    # Agar pehle se koi purani/kharab file hai, toh usko hata dein
    if os.path.exists(csv_file):
        os.remove(csv_file)

    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        header = []
        for i in range(21):
            header.extend([f'x{i}', f'y{i}', f'z{i}'])
        header.append('label')
        writer.writerow(header)

    cap = cv2.VideoCapture(0)

    print("\n--- BASIC NEEDS (Zarooratein) ---")
    print("Press '0' -> Hello (Wave hand)")
    print("Press '1' -> Water (Drinking motion)")
    print("Press '2' -> Help (Joined hands)")
    print("Press '3' -> Food/Eat (Fingers to mouth)")
    print("Press '4' -> Bathroom (Shaking thumb/T-sign)")
    print("Press '5' -> Sleep (Hands together side of head)")
    print("Press '6' -> Medicine (Grinding motion in palm)")
    print("Press '7' -> Pain/Hurt (Pointing to head/stomach)")
    
    print("\n--- EMOTIONS & RESPONSES (Jawaab) ---")
    print("Press '8' -> Yes (Thumbs up / Nodding hand)")
    print("Press '9' -> No (Shaking index finger)")
    print("Press 'a' -> Thank You (Hand from chin to forward)")
    print("Press 'b' -> Sorry (Rubbing chest with fist)")
    print("Press 'c' -> Please (Flat hand on chest)")
    print("Press 'd' -> Good (Thumbs up with both hands)")
    print("Press 'e' -> Bad (Thumbs down)")
    print("Press 'f' -> Happy (Smiling motion / Hands waving up)")
    print("Press 'g' -> Sad (Fingers sliding down face)")
    print("Press 'h' -> Angry (Clawed hands near face)")
    
    print("\n--- PEOPLE & EMERGENCY (Log aur Aapatkaal) ---")
    print("Press 'i' -> I / Me (Pointing to self)")
    print("Press 'j' -> You (Pointing forward)")
    print("Press 'k' -> Mother (Thumb on chin)")
    print("Press 'l' -> Father (Thumb on forehead)")
    print("Press 'm' -> Doctor (Fingers on wrist pulse)")
    print("Press 'n' -> Police (C-shape hand over heart/badge)")
    print("Press 'o' -> Emergency (Shaking both hands frantically)")
    
    print("\n--- ACTIONS & QUESTIONS (Kaam aur Sawaal) ---")
    print("Press 'p' -> Stop (Flat palm forward)")
    print("Press 'r' -> Go / Leave (Flicking hand forward) ") # 'q' is skipped for Quit
    print("Press 's' -> Come here (Hand waving inwards)")
    print("Press 't' -> Wait (Palm facing down, pushing gently)")
    print("Press 'u' -> What? (Palms up, shaking slightly)")
    print("Press 'v' -> Where? (Index finger up, shaking side to side)")
    print("Press 'w' -> Why? (Hand pulling away from forehead)")
    print("Press 'x' -> Time (Tapping wrist/watch)")
    print("Press 'y' -> Money (Rubbing thumb and fingers)")
    print("Press 'z' -> Love (Crossed arms over chest)")
    
    print("\nPress 'q' -> Quit / Exit Application")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        normalized_landmarks = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # --- SMART NORMALIZATION LOGIC START ---
                # 1. Kalai (Wrist - Landmark 0) ki position nikalein
                base_x = hand_landmarks.landmark[0].x
                base_y = hand_landmarks.landmark[0].y
                base_z = hand_landmarks.landmark[0].z
                
                temp_list = []
                # 2. Saari ungliyon ki doori Kalai (Wrist) ke hisaab se nikalein
                for lm in hand_landmarks.landmark:
                    temp_list.extend([lm.x - base_x, lm.y - base_y, lm.z - base_z])
                
                # 3. Haath chahe paas ho ya door, size same karne ke liye divide karein
                max_val = max(list(map(abs, temp_list)))
                if max_val == 0: max_val = 1
                
                normalized_landmarks = [n / max_val for n in temp_list]
                # --- SMART NORMALIZATION LOGIC END ---

        cv2.putText(frame, "Press 0, 1, or 2 to save. 'q' to exit.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Smart Data Collection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        
        if key in [ord('0'), ord('1'), ord('2')] and normalized_landmarks:
            label = int(chr(key))
            with open(csv_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(normalized_landmarks + [label])
            print(f"Smart Data saved for: {label} (Try moving your hand to different sides!)")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_data()