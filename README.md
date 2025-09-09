# Skripsi – Implementasi MediaPipe pada Kontrol Gesture Tangan Robot Mobil RC

Proyek ini merupakan implementasi **MediaPipe** untuk deteksi gesture tangan dalam mengendalikan **robot mobil RC** berbasis **ESP8266** dan **L298N**.  
Sistem mengenali lima gesture utama:
- **Maju**
- **Mundur**
- **Kiri**
- **Kanan**
- **Berhenti**

Gesture yang dikenali dikirim melalui WiFi secara **real-time**, menghasilkan kontrol yang responsif dan intuitif.

---

## Struktur Repository

- **`mediapipe-hands-web/`**  
  Berisi tampilan berbasis web untuk **MediaPipe Hands** dan visualisasi pembacaan gesture.

- **`arduino-code-for-esp-8266/`**  
  Kode untuk **ESP8266** yang menerima perintah gesture via WiFi dan mengontrol motor driver **L298N**.

- **`mediapipe-all-testing/`**  
  Kumpulan script untuk pengujian sistem:  
  - **FPS** (Frame per Second)  
  - **Latency**  
  - **Confusion Matrix** (akurasi deteksi gesture)  
  - **Stabilitas koneksi WiFi**

---

## Cara Kerja Singkat

1. **Deteksi Gesture**  
   MediaPipe Hands digunakan di sisi web untuk mengenali pose tangan pengguna.  

2. **Pengiriman Perintah**  
   Gesture yang dikenali dipetakan ke perintah (maju, mundur, kiri, kanan, berhenti) dan dikirim ke ESP8266 melalui WiFi.  

3. **Kontrol Robot**  
   ESP8266 menerjemahkan perintah ke motor driver L298N sehingga robot mobil RC bergerak sesuai gesture.  

---

## Lisensi
Proyek ini dibuat untuk keperluan akademik (skripsi). Silakan gunakan sebagai referensi.

---
