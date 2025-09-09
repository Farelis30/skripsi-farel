import cv2
import mediapipe as mp
import numpy as np
import time
import requests
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque, Counter
import threading
import queue
import warnings
warnings.filterwarnings('ignore')

class HandGestureTestingSystem:
    def __init__(self, esp_ip="192.168.4.1", test_duration=60):
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # ESP8266 configuration
        self.esp_ip = esp_ip
        self.base_url = f"http://{esp_ip}/car/"
        
        # Test parameters
        self.test_duration = test_duration
        self.fps_queue = deque(maxlen=30)
        self.gesture_history = deque(maxlen=100)
        self.communication_queue = queue.Queue()
        
        # Data collection
        self.test_data = {
            'timestamps': [],
            'gestures': [],
            'latency_detection': [],
            'latency_communication': [],
            'fps': [],
            'accuracy_scores': [],
            'handedness': [],
            'communication_success': [],
            'response_times': []
        }
        
        # Gesture mapping
        self.gesture_names = {
            'maju': 'Forward',
            'mundur': 'Backward', 
            'kiri': 'Left',
            'kanan': 'Right',
            'stop': 'Stop'
        }
        
        # Communication thread
        self.communication_thread = None
        self.running = False
        
    def get_finger_states(self, landmarks):
        """Deteksi status jari berdasarkan landmarks"""
        # Jempol: bandingkan jarak thumb_tip ke index_mcp vs thumb_ip ke index_mcp
        thumb_tip_x = landmarks[4].x
        thumb_ip_x = landmarks[3].x
        index_mcp_x = landmarks[5].x
        tip_dist = abs(thumb_tip_x - index_mcp_x)
        ip_dist = abs(thumb_ip_x - index_mcp_x)
        thumb_open = tip_dist > ip_dist + 0.02
        
        # Empat jari lain: tip.y lebih kecil dari mcp.y → jari membuka
        finger_tips = [8, 12, 16, 20]
        finger_mcp = [5, 9, 13, 17]
        fingers_open = []
        
        for i in range(4):
            fingers_open.append(
                landmarks[finger_tips[i]].y < landmarks[finger_mcp[i]].y - 0.02
            )
            
        return [thumb_open] + fingers_open
    
    def classify_gesture(self, finger_states, landmarks):
        """Klasifikasi gesture berdasarkan status jari"""
        all_open = all(finger_states)
        
        if all_open:
            return 'maju'
        
        # Mundur check
        if landmarks[8].y > landmarks[0].y + 0.02:
            return 'mundur'
            
        # Kiri/kanan check  
        if finger_states[0] and not any(finger_states[1:]):
            point4_x = landmarks[4].x
            point17_x = landmarks[17].x
            return 'kiri' if point4_x > point17_x else 'kanan'
            
        return 'stop'
    
    def send_command(self, command):
        """Mengirim perintah ke ESP8266 dan mengukur response time"""
        start_time = time.time()
        try:
            response = requests.get(self.base_url + command, timeout=2)
            end_time = time.time()
            response_time = (end_time - start_time) * 1000  # ms
            success = response.status_code == 200
            return success, response_time
        except Exception as e:
            end_time = time.time()
            response_time = (end_time - start_time) * 1000
            print(f"Communication error: {e}")
            return False, response_time
    
    def communication_worker(self):
        """Worker thread untuk menangani komunikasi ESP8266"""
        while self.running:
            try:
                command = self.communication_queue.get(timeout=0.1)
                success, response_time = self.send_command(command)
                
                # Record communication data
                self.test_data['communication_success'].append(success)
                self.test_data['response_times'].append(response_time)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Communication worker error: {e}")
    
    def calculate_fps(self, current_time):
        """Menghitung FPS"""
        self.fps_queue.append(current_time)
        if len(self.fps_queue) >= 2:
            time_diff = self.fps_queue[-1] - self.fps_queue[0]
            if time_diff > 0:
                fps = (len(self.fps_queue) - 1) / time_diff
                return fps
        return 0
    
    def run_test_scenario(self, scenario_name="Default Test"):
        """Menjalankan skenario pengujian"""
        print(f"\n=== MEMULAI {scenario_name.upper()} ===")
        print(f"Durasi pengujian: {self.test_duration} detik")
        print("Tekan 'q' untuk menghentikan pengujian\n")
        
        # Inisialisasi kamera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Tidak dapat membuka kamera")
            return
            
        # Start communication thread
        self.running = True
        self.communication_thread = threading.Thread(target=self.communication_worker)
        self.communication_thread.daemon = True
        self.communication_thread.start()
        
        start_test_time = time.time()
        last_gesture = "stop"
        gesture_counter = Counter()
        
        try:
            while True:
                current_time = time.time()
                
                # Check test duration
                if current_time - start_test_time >= self.test_duration:
                    print("\nPengujian selesai (waktu habis)")
                    break
                
                ret, frame = cap.read()
                if not ret:
                    continue
                
                # Flip frame horizontal
                frame = cv2.flip(frame, 1)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # MediaPipe detection
                detection_start = time.time()
                results = self.hands.process(frame_rgb)
                detection_end = time.time()
                detection_latency = (detection_end - detection_start) * 1000  # ms
                
                # Calculate FPS
                fps = self.calculate_fps(current_time)
                
                gesture = "Tidak ada tangan"
                accuracy_score = 0.0
                handedness = "-"
                
                if results.multi_hand_landmarks and results.multi_handedness:
                    for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                        # Draw landmarks
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                        )
                        
                        # Get handedness and accuracy
                        handedness = hand_handedness.classification[0].label
                        accuracy_score = hand_handedness.classification[0].score
                        
                        # Gesture classification
                        landmarks = hand_landmarks.landmark
                        finger_states = self.get_finger_states(landmarks)
                        gesture_code = self.classify_gesture(finger_states, landmarks)
                        gesture = self.gesture_names.get(gesture_code, "Tidak dikenal")
                        
                        # Send command if gesture changed
                        if gesture_code != last_gesture:
                            self.communication_queue.put(gesture_code)
                            last_gesture = gesture_code
                            
                        gesture_counter[gesture] += 1
                        
                        # Record data
                        self.test_data['timestamps'].append(current_time - start_test_time)
                        self.test_data['gestures'].append(gesture)
                        self.test_data['latency_detection'].append(detection_latency)
                        self.test_data['fps'].append(fps)
                        self.test_data['accuracy_scores'].append(accuracy_score)
                        self.test_data['handedness'].append(handedness)
                
                # Display information
                cv2.putText(frame, f"Gesture: {gesture}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, f"Latency: {detection_latency:.1f}ms", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(frame, f"Hand: {handedness}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, f"Accuracy: {accuracy_score:.2f}", (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Test progress
                progress = (current_time - start_test_time) / self.test_duration * 100
                cv2.putText(frame, f"Progress: {progress:.1f}%", (400, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                cv2.imshow('Hand Gesture Testing', frame)
                
                # Exit condition
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nPengujian dihentikan oleh user")
                    break
                    
        except KeyboardInterrupt:
            print("\nPengujian dihentikan")
        finally:
            self.running = False
            cap.release()
            cv2.destroyAllWindows()
            
            if self.communication_thread:
                self.communication_thread.join(timeout=2)
                
        print(f"\nGesture terdeteksi: {dict(gesture_counter)}")
        return self.test_data
    
    def analyze_results(self):
        """Analisis hasil pengujian dan pembuatan laporan"""
        if not self.test_data['timestamps']:
            print("Tidak ada data untuk dianalisis")
            return
            
        # Create DataFrame
        df_main = pd.DataFrame({
            'timestamp': self.test_data['timestamps'],
            'gesture': self.test_data['gestures'],
            'detection_latency': self.test_data['latency_detection'],
            'fps': self.test_data['fps'],
            'accuracy_score': self.test_data['accuracy_scores'],
            'handedness': self.test_data['handedness']
        })
        
        df_comm = pd.DataFrame({
            'communication_success': self.test_data['communication_success'],
            'response_time': self.test_data['response_times']
        })
        
        # Analysis
        print("\n" + "="*60)
        print("HASIL ANALISIS PENGUJIAN SISTEM")
        print("="*60)
        
        # 1. FPS Analysis
        print(f"\n1. ANALISIS FPS:")
        print(f"   - FPS rata-rata: {df_main['fps'].mean():.2f}")
        print(f"   - FPS minimum: {df_main['fps'].min():.2f}")
        print(f"   - FPS maksimum: {df_main['fps'].max():.2f}")
        print(f"   - Standar deviasi: {df_main['fps'].std():.2f}")
        
        # 2. Latency Analysis
        print(f"\n2. ANALISIS LATENCY DETEKSI:")
        print(f"   - Latency rata-rata: {df_main['detection_latency'].mean():.2f} ms")
        print(f"   - Latency minimum: {df_main['detection_latency'].min():.2f} ms")
        print(f"   - Latency maksimum: {df_main['detection_latency'].max():.2f} ms")
        print(f"   - Standar deviasi: {df_main['detection_latency'].std():.2f} ms")
        
        # 3. Accuracy Analysis
        print(f"\n3. ANALISIS AKURASI:")
        print(f"   - Akurasi rata-rata: {df_main['accuracy_score'].mean():.3f}")
        print(f"   - Akurasi minimum: {df_main['accuracy_score'].min():.3f}")
        print(f"   - Akurasi maksimum: {df_main['accuracy_score'].max():.3f}")
        
        # 4. Communication Analysis
        if df_comm.shape[0] > 0:
            success_rate = df_comm['communication_success'].mean() * 100
            print(f"\n4. ANALISIS KOMUNIKASI:")
            print(f"   - Tingkat keberhasilan: {success_rate:.1f}%")
            print(f"   - Response time rata-rata: {df_comm['response_time'].mean():.2f} ms")
            print(f"   - Response time minimum: {df_comm['response_time'].min():.2f} ms")
            print(f"   - Response time maksimum: {df_comm['response_time'].max():.2f} ms")
        
        # 5. Gesture Distribution
        print(f"\n5. DISTRIBUSI GESTURE:")
        gesture_counts = df_main['gesture'].value_counts()
        for gesture, count in gesture_counts.items():
            percentage = (count / len(df_main)) * 100
            print(f"   - {gesture}: {count} ({percentage:.1f}%)")
        
        # Create visualizations
        self.create_visualizations(df_main, df_comm)
        
        # Save results to CSV
        df_main.to_csv('test_results_main.csv', index=False)
        df_comm.to_csv('test_results_communication.csv', index=False)
        print(f"\nData disimpan ke: test_results_main.csv dan test_results_communication.csv")
        
        return df_main, df_comm
    
    def create_visualizations(self, df_main, df_comm):
        """Membuat visualisasi hasil pengujian"""
        plt.style.use('default')
        fig = plt.figure(figsize=(16, 12))
        
        # 1. FPS over time
        plt.subplot(2, 3, 1)
        plt.plot(df_main['timestamp'], df_main['fps'], 'b-', alpha=0.7)
        plt.axhline(y=df_main['fps'].mean(), color='r', linestyle='--', 
                   label=f'Rata-rata: {df_main["fps"].mean():.1f}')
        plt.title('FPS Over Time')
        plt.xlabel('Time (seconds)')
        plt.ylabel('FPS')
        plt.legend()
        plt.grid(True)
        
        # 2. Detection latency over time
        plt.subplot(2, 3, 2)
        plt.plot(df_main['timestamp'], df_main['detection_latency'], 'g-', alpha=0.7)
        plt.axhline(y=df_main['detection_latency'].mean(), color='r', linestyle='--',
                   label=f'Rata-rata: {df_main["detection_latency"].mean():.1f}ms')
        plt.title('Detection Latency Over Time')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Latency (ms)')
        plt.legend()
        plt.grid(True)
        
        # 3. Accuracy distribution
        plt.subplot(2, 3, 3)
        plt.hist(df_main['accuracy_score'], bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.axvline(x=df_main['accuracy_score'].mean(), color='r', linestyle='--',
                   label=f'Rata-rata: {df_main["accuracy_score"].mean():.3f}')
        plt.title('Accuracy Score Distribution')
        plt.xlabel('Accuracy Score')
        plt.ylabel('Frequency')
        plt.legend()
        plt.grid(True)
        
        # 4. Gesture distribution
        plt.subplot(2, 3, 4)
        gesture_counts = df_main['gesture'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(gesture_counts)))
        wedges, texts, autotexts = plt.pie(gesture_counts.values, labels=gesture_counts.index, 
                                          autopct='%1.1f%%', colors=colors)
        plt.title('Gesture Distribution')
        
        # 5. Communication success rate
        if df_comm.shape[0] > 0:
            plt.subplot(2, 3, 5)
            success_rate = df_comm['communication_success'].mean() * 100
            failure_rate = 100 - success_rate
            plt.pie([success_rate, failure_rate], labels=['Success', 'Failed'], 
                   autopct='%1.1f%%', colors=['green', 'red'])
            plt.title('Communication Success Rate')
            
            # 6. Response time distribution
            plt.subplot(2, 3, 6)
            plt.hist(df_comm['response_time'], bins=20, alpha=0.7, color='orange', edgecolor='black')
            plt.axvline(x=df_comm['response_time'].mean(), color='r', linestyle='--',
                       label=f'Rata-rata: {df_comm["response_time"].mean():.1f}ms')
            plt.title('Response Time Distribution')
            plt.xlabel('Response Time (ms)')
            plt.ylabel('Frequency')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('test_results_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Grafik analisis disimpan sebagai: test_results_analysis.png")

def main():
    # Konfigurasi pengujian
    ESP_IP = "192.168.4.1"  # Ganti dengan IP ESP8266 Anda
    TEST_DURATION = 60  # Durasi pengujian dalam detik
    
    # Inisialisasi sistem pengujian
    test_system = HandGestureTestingSystem(esp_ip=ESP_IP, test_duration=TEST_DURATION)
    
    print("SISTEM PENGUJIAN HAND GESTURE RECOGNITION")
    print("=" * 50)
    print(f"IP ESP8266: {ESP_IP}")
    print(f"Durasi pengujian: {TEST_DURATION} detik")
    print("\nPastikan:")
    print("- Kamera terhubung")
    print("- ESP8266 terhubung ke jaringan")
    print("- Pencahayaan cukup")
    
    input("\nTekan Enter untuk memulai pengujian...")
    
    # Skenario 1: Pengujian Normal
    print("\n" + "="*50)
    print("SKENARIO 1: PENGUJIAN KONDISI NORMAL")
    print("="*50)
    test_system.run_test_scenario("Skenario 1: Kondisi Normal")
    
    # Analisis hasil
    df_main, df_comm = test_system.analyze_results()
    
    print("\n" + "="*50)
    print("PENGUJIAN SELESAI")
    print("="*50)
    print("File output:")
    print("- test_results_main.csv")
    print("- test_results_communication.csv") 
    print("- test_results_analysis.png")

if __name__ == "__main__":
    main()