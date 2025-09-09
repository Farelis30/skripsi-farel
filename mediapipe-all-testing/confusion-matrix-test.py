import cv2
import mediapipe as mp
import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ===============================
# Setup MediaPipe Hands
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ===============================
# Fungsi deteksi status jari
# ===============================
def get_finger_states(landmarks):
    thumb_tip_x = landmarks[4].x
    thumb_ip_x = landmarks[3].x
    index_mcp_x = landmarks[5].x
    tip_dist = abs(thumb_tip_x - index_mcp_x)
    ip_dist = abs(thumb_ip_x - index_mcp_x)
    thumb_open = tip_dist > ip_dist + 0.02
    
    finger_tips = [8, 12, 16, 20]
    finger_mcp = [5, 9, 13, 17]
    fingers_open = []

    for i in range(4):
        fingers_open.append(
            landmarks[finger_tips[i]].y < landmarks[finger_mcp[i]].y - 0.02
        )
        
    return [thumb_open] + fingers_open

# ===============================
# Fungsi klasifikasi gesture
# ===============================
def classify_gesture(finger_states, landmarks):
    all_open = all(finger_states)
    
    if all_open:
        return 'maju'
    
    if landmarks[8].y > landmarks[0].y + 0.02:
        return 'mundur'
    
    if finger_states[0] and not any(finger_states[1:]):
        point4_x = landmarks[4].x
        point17_x = landmarks[17].x
        return 'kanan' if point4_x > point17_x else 'kiri'
    
    return 'stop'

# ===============================
# Inisialisasi Video Capture
# ===============================
cap = cv2.VideoCapture(0)

# ===============================
# Daftar gesture yang diuji
# ===============================
gestures_to_test = ['maju', 'mundur', 'kiri', 'kanan', 'stop']
trials_per_gesture = 30
delay_between_trials = 1.5  # detik

# ===============================
# Data log untuk evaluasi
# ===============================
y_true = []
y_pred = []

print("=== Mulai pengujian gesture ===")
for gesture in gestures_to_test:
    input(f"Siapkan pose '{gesture.upper()}' dan tekan ENTER untuk mulai {trials_per_gesture} trial...")
    print(f"Mulai {trials_per_gesture} trial untuk gesture '{gesture}'")
    
    trial_count = 0
    while trial_count < trials_per_gesture:
        # Countdown sebelum ambil frame
        for t in range(int(delay_between_trials), 0, -1):
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.putText(frame, f'Pose: {gesture}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
            cv2.putText(frame, f'Mulai dalam: {t}', (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)
            cv2.imshow('Gesture Testing', frame)
            cv2.waitKey(1000)  # delay 1 detik

        # Ambil frame
        ret, frame = cap.read()
        if not ret:
            continue

        frame_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        detected_gesture = 'tidak terdeteksi'
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = hand_landmarks.landmark
                finger_states = get_finger_states(landmarks)
                detected_gesture = classify_gesture(finger_states, landmarks)

        # Simpan data
        y_true.append(gesture)
        y_pred.append(detected_gesture)
        trial_count += 1
        
        # Tampilkan feedback realtime
        cv2.putText(frame, f'True: {gesture}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f'Detected: {detected_gesture}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f'Trial: {trial_count}/{trials_per_gesture}', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow('Gesture Testing', frame)
        cv2.waitKey(500)  # kecil, untuk render frame

cap.release()
cv2.destroyAllWindows()

# ===============================
# Analisis Confusion Matrix
# ===============================
df_results = pd.DataFrame({'True': y_true, 'Predicted': y_pred})
cm = confusion_matrix(y_true, y_pred, labels=gestures_to_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=gestures_to_test)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix Gesture Detection')
plt.show()

# ===============================
# Statistik akurasi
# ===============================
accuracy = (df_results['True'] == df_results['Predicted']).mean()
print(f"\nAkurasi keseluruhan: {accuracy*100:.2f}%")
