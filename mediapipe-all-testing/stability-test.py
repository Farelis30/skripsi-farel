import cv2
import mediapipe as mp
import time
import requests
import pandas as pd
import matplotlib.pyplot as plt
import os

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
duration = 30  # durasi uji komunikasi dalam detik
start_time = time.time()

ESP_IP = "192.168.4.1"
BASE_URL = f"http://{ESP_IP}/car"

# Buat folder result jika belum ada
os.makedirs("result", exist_ok=True)

print(f"=== Mulai uji komunikasi ke ESP8266 selama {duration} detik ===")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame_rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    gesture_detected = 'stop'  # default
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = hand_landmarks.landmark
            finger_states = get_finger_states(landmarks)
            gesture_detected = classify_gesture(finger_states, landmarks)

    # ===============================
    # Kirim perintah ke ESP8266 sesuai gesture
    # ===============================
    url_to_send = f"{BASE_URL}/{gesture_detected}"
    try:
        resp = requests.get(url_to_send, timeout=0.5)
        success = resp.status_code == 200
    except requests.RequestException:
        success = False

    data_log.append({
        'time_sec': time.time() - start_time,
        'gesture': gesture_detected,
        'url_sent': url_to_send,
        'success': success
    })

    # Tampilkan feedback
    status_text = f"{gesture_detected.upper()} - {'OK' if success else 'FAIL'}"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0) if success else (0,0,255), 2)
    cv2.imshow('ESP8266 Communication Test', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if time.time() - start_time >= duration:
        break

cap.release()
cv2.destroyAllWindows()

# ===============================
# Simpan data ke CSV
# ===============================
df = pd.DataFrame(data_log)
df.to_csv("result/esp_comm_log.csv", index=False)
print("Data log disimpan ke result/esp_comm_log.csv")

# ===============================
# Analisis sukses komunikasi
# ===============================
success_count = df['success'].sum()
fail_count = len(df) - success_count

plt.figure(figsize=(6,6))
plt.pie(
    [success_count, fail_count],
    labels=['Sukses', 'Gagal'],
    autopct='%1.1f%%',
    colors=['#4CAF50', '#F44336']
)
plt.title('Persentase Komunikasi ke ESP8266')
plt.savefig("stability-result/esp_comm_piechart.png")
plt.show()

print(f"Persentase sukses: {success_count/len(df)*100:.2f}%")
