import cv2
import mediapipe as mp
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
# Variabel untuk pengujian
# ===============================
data_log = []
prev_time = 0
duration = 30  # detik
start_time = time.time()

print("=== Mulai pengujian FPS & Latency selama 30 detik ===")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame_start = time.time()  # untuk latency

    frame_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    gesture_detected = 'tidak terdeteksi'
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = hand_landmarks.landmark
            finger_states = get_finger_states(landmarks)
            gesture_detected = classify_gesture(finger_states, landmarks)
    
    # Hitung latency dan FPS
    latency = (time.time() - frame_start) * 1000  # ms
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Simpan data
    data_log.append({
        'time_sec': curr_time - start_time,
        'fps': fps,
        'latency_ms': latency,
        'gesture': gesture_detected
    })

    # Tampilkan feedback
    cv2.putText(frame, f'FPS: {fps:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f'Latency: {latency:.1f}ms', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow('FPS & Latency Testing', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if curr_time - start_time >= duration:
        break

cap.release()
cv2.destroyAllWindows()

# ===============================
# Analisis Data
# ===============================
df = pd.DataFrame(data_log)

print("\n--- Statistik Pengujian ---")
print(df[['fps','latency_ms']].describe())

# ===============================
# Plot FPS & Latency
# ===============================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.lineplot(data=df, x='time_sec', y='fps')
plt.title('FPS selama 30 detik')
plt.xlabel('Waktu (detik)')
plt.ylabel('FPS')

plt.subplot(1,2,2)
sns.lineplot(data=df, x='time_sec', y='latency_ms')
plt.title('Latency per Frame (ms)')
plt.xlabel('Waktu (detik)')
plt.ylabel('Latency (ms)')

plt.tight_layout()
plt.show()
