import React, { useEffect, useRef, useState, useCallback } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { Circle, Hand, PlayCircle, Bug } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";

export default function MediapipeController() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const handLandmarkerRef = useRef(null);
  const requestAnimationRef = useRef(null);

  const [webcamRunning, setWebcamRunning] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [lastDirection, setLastDirection] = useState("stop");
  const [fingerStates, setFingerStates] = useState([
    false,
    false,
    false,
    false,
    false,
  ]);
  const [currentGesture, setCurrentGesture] = useState("Tidak ada tangan");

  // Kamera
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState("");

  // === DEBUG STATES ===
  const [debugMode, setDebugMode] = useState(true);
  const [lastLandmarks, setLastLandmarks] = useState(null);
  const [handedness, setHandedness] = useState("-");
  const [fps, setFps] = useState(0);
  const [accuracy, setAccuracy] = useState(0);
  const [latency, setLatency] = useState(0);

  const ipESP8266 = "192.168.4.1";

  // FPS calculation refs
  const fpsCountRef = useRef(0);
  const lastFpsTimeRef = useRef(performance.now());
  const frameCountRef = useRef(0);

  // Throttling refs
  const lastGestureUpdateRef = useRef(0);
  const lastCommandSentRef = useRef(0);
  const GESTURE_UPDATE_INTERVAL = 100; // Update gesture setiap 100ms
  const COMMAND_THROTTLE_INTERVAL = 200; // Kirim command setiap 200ms

  // =========================
  // INIT MEDIAPIPE + CAMERA
  // =========================
  useEffect(() => {
    const initializeModel = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks("mediapipe/wasm");
        handLandmarkerRef.current = await HandLandmarker.createFromOptions(
          vision,
          {
            baseOptions: {
              modelAssetPath: "/src/model/hand_landmarker.task",
              delegate: "CPU",
            },
            numHands: 1,
            runningMode: "VIDEO",
          }
        );
        setModelLoaded(true);
        toast.success("Model berhasil dimuat");
      } catch (error) {
        console.error("Error loading model:", error);
        toast.error("Gagal memuat model");
      }
    };

    const getCameras = async () => {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter((d) => d.kind === "videoinput");
        setCameras(videoDevices);
        if (videoDevices.length > 0)
          setSelectedCamera(videoDevices[0].deviceId);
      } catch (err) {
        console.error("Gagal mengambil daftar kamera:", err);
      }
    };

    initializeModel();
    getCameras();

    return () => {
      if (requestAnimationRef.current)
        cancelAnimationFrame(requestAnimationRef.current);
      if (videoRef.current && videoRef.current.srcObject) {
        const tracks = videoRef.current.srcObject.getTracks();
        tracks.forEach((track) => track.stop());
      }
    };
  }, []);

  // =========================
  // OPTIMIZED FINGER STATE DETECTION
  // =========================
  const getFingerStates = useCallback((landmarks) => {
    // Jempol: bandingkan jarak thumb_tip ke index_mcp vs thumb_ip ke index_mcp
    const thumbTipX = landmarks[4].x;
    const thumbIpX = landmarks[3].x;
    const indexMcpX = landmarks[5].x;
    const tipDist = Math.abs(thumbTipX - indexMcpX);
    const ipDist = Math.abs(thumbIpX - indexMcpX);
    const thumbOpen = tipDist > ipDist + 0.02;

    // Empat jari lain: tip.y lebih kecil dari mcp.y → jari membuka
    const fingerTips = [8, 12, 16, 20];
    const fingerMcp = [5, 9, 13, 17];
    const fingersOpen = [];
    for (let i = 0; i < 4; i++) {
      fingersOpen.push(
        landmarks[fingerTips[i]].y < landmarks[fingerMcp[i]].y - 0.02
      );
    }

    return [thumbOpen, ...fingersOpen];
  }, []);

  // =========================
  // OPTIMIZED GESTURE CLASSIFICATION
  // =========================
  const classifyGesture = useCallback((states, landmarks) => {
    const allOpen = states.every(Boolean);

    if (allOpen) return "maju";

    // Mundur check
    if (landmarks[8].y > landmarks[0].y + 0.02) {
      return "mundur";
    }

    // Kiri/kanan check
    if (states[0] && !states.slice(1).some(Boolean)) {
      const point4X = landmarks[4].x;
      const point17X = landmarks[17].x;
      return point4X > point17X ? "kiri" : "kanan";
    }

    return "stop";
  }, []);

  // =========================
  // THROTTLED COMMAND SENDER
  // =========================
  const sendCommand = useCallback(
    (command) => {
      const now = performance.now();

      // Throttle command sending
      if (now - lastCommandSentRef.current < COMMAND_THROTTLE_INTERVAL) {
        return;
      }

      if (command !== "stop" && command === lastDirection) return;

      const url = `http://${ipESP8266}/car/${command}`;
      setLastDirection(command);
      lastCommandSentRef.current = now;

      // Use fetch without blocking the main thread
      fetch(url).catch((error) => console.error(`Fetch error: ${error}`));
    },
    [lastDirection, ipESP8266]
  );

  // =========================
  // OPTIMIZED DRAWING FUNCTIONS
  // =========================
  const drawConnectors = useCallback((ctx, landmarks, connections) => {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();

    for (const [start, end] of connections) {
      if (landmarks[start] && landmarks[end]) {
        ctx.moveTo(
          landmarks[start].x * ctx.canvas.width,
          landmarks[start].y * ctx.canvas.height
        );
        ctx.lineTo(
          landmarks[end].x * ctx.canvas.width,
          landmarks[end].y * ctx.canvas.height
        );
      }
    }
    ctx.stroke();
  }, []);

  const drawLandmarks = useCallback(
    (ctx, landmarks, showNumbers = false) => {
      ctx.fillStyle = "#FF0000";

      for (let i = 0; i < landmarks.length; i++) {
        const p = landmarks[i];
        const x = p.x * ctx.canvas.width;
        const y = p.y * ctx.canvas.height;

        ctx.beginPath();
        ctx.arc(x, y, 3, 0, 2 * Math.PI);
        ctx.fill();

        if (showNumbers && debugMode) {
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "rgba(0,0,0,0.6)";
          ctx.lineWidth = 2;
          ctx.fillStyle = "#FF0000";
        }
      }
    },
    [debugMode]
  );

  // =========================
  // OPTIMIZED FPS CALCULATION
  // =========================
  const updateFPS = useCallback(() => {
    frameCountRef.current++;
    const now = performance.now();
    const elapsed = now - lastFpsTimeRef.current;

    if (elapsed >= 1000) {
      // Update FPS setiap detik
      const currentFps = Math.round((frameCountRef.current * 1000) / elapsed);
      setFps(currentFps);
      frameCountRef.current = 0;
      lastFpsTimeRef.current = now;
    }
  }, []);

  // =========================
  // START/STOP CAMERA
  // =========================
  const startWebcam = async () => {
    if (!modelLoaded) {
      toast.error("Model belum dimuat");
      return;
    }
    try {
      const constraints = {
        video: {
          deviceId: selectedCamera ? { exact: selectedCamera } : undefined,
          width: 640,
          height: 480,
          frameRate: { ideal: 30, max: 30 }, // Limit framerate
        },
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      videoRef.current.srcObject = stream;
      videoRef.current.addEventListener("loadeddata", predictWebcam);
      setWebcamRunning(true);
    } catch (error) {
      console.error("Error starting webcam:", error);
      toast.error("Gagal memulai webcam");
    }
  };

  const stopWebcam = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    if (requestAnimationRef.current) {
      cancelAnimationFrame(requestAnimationRef.current);
      requestAnimationRef.current = null;
    }
    setWebcamRunning(false);
    setCurrentGesture("Tidak ada tangan");
    setFingerStates([false, false, false, false, false]);
    setLastLandmarks(null);
    setHandedness("-");
    sendCommand("stop");
  };

  // =========================
  // OPTIMIZED PREDICT LOOP
  // =========================
  const predictWebcam = useCallback(async () => {
    if (!handLandmarkerRef.current || !videoRef.current || !canvasRef.current) {
      requestAnimationRef.current = requestAnimationFrame(predictWebcam);
      return;
    }

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    // Update canvas size only if needed
    if (
      canvas.width !== video.videoWidth ||
      canvas.height !== video.videoHeight
    ) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const now = performance.now();

    if (video.videoWidth > 0 && video.videoHeight > 0) {
      const startTimeMs = now;
      const results = handLandmarkerRef.current.detectForVideo(
        video,
        startTimeMs
      );

      // Calculate latency
      const detectionEndTime = performance.now();
      setLatency(detectionEndTime - startTimeMs);

      // Update FPS
      updateFPS();

      // Clear and draw video frame
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      let gestureText = "Tidak ada tangan";
      let states = [false, false, false, false, false];

      if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0];
        const handed = results.handednesses?.[0]?.[0]?.categoryName || "-";
        const currentAccuracy = results.handednesses?.[0]?.[0]?.score || 0;

        // Update accuracy and handedness
        setAccuracy(currentAccuracy);
        setHandedness(handed);

        // Draw hand landmarks
        drawConnectors(ctx, landmarks, HAND_CONNECTIONS);
        drawLandmarks(ctx, landmarks, debugMode);

        // Update gesture only if enough time has passed (throttling)
        if (now - lastGestureUpdateRef.current >= GESTURE_UPDATE_INTERVAL) {
          states = getFingerStates(landmarks);
          setFingerStates(states);
          setLastLandmarks(landmarks);

          const gesture = classifyGesture(states, landmarks);
          const gestureNames = {
            maju: "Maju",
            mundur: "Mundur",
            kiri: "Kiri",
            kanan: "Kanan",
            stop: "Stop",
          };
          gestureText = `Prediksi: ${gestureNames[gesture] || "Tidak dikenal"}`;
          setCurrentGesture(gestureText);

          // Send command (throttled)
          sendCommand(gesture);

          lastGestureUpdateRef.current = now;
        }

        // Draw status overlay (simplified)
        if (debugMode) {
          ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
          ctx.fillRect(10, canvas.height - 60, canvas.width - 20, 50);

          ctx.fillStyle = "#00FF00";
          ctx.font = "14px monospace";
          ctx.fillText(`${gestureText}`, 15, canvas.height - 35);
          ctx.fillText(
            `Hand: ${handed} | FPS: ${fps} | Acc: ${currentAccuracy.toFixed(
              2
            )}`,
            15,
            canvas.height - 15
          );
        }
      }
    }

    requestAnimationRef.current = requestAnimationFrame(predictWebcam);
  }, [
    debugMode,
    fps,
    getFingerStates,
    classifyGesture,
    sendCommand,
    updateFPS,
    drawConnectors,
    drawLandmarks,
  ]);

  // Hand connections constant
  const HAND_CONNECTIONS = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4], // jempol
    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8], // telunjuk
    [0, 9],
    [9, 10],
    [10, 11],
    [11, 12], // tengah
    [0, 13],
    [13, 14],
    [14, 15],
    [15, 16], // manis
    [0, 17],
    [17, 18],
    [18, 19],
    [19, 20], // kelingking
    [5, 9],
    [9, 13],
    [13, 17],
    [0, 5],
    [0, 17],
  ];

  return (
    <div className="flex flex-col items-center space-y-6">
      {/* Kamera selector + Debug toggle */}
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2">
          <label htmlFor="cameraSelect" className="text-sm font-medium">
            Pilih Kamera:
          </label>
          <select
            id="cameraSelect"
            value={selectedCamera}
            onChange={(e) => setSelectedCamera(e.target.value)}
            className="border rounded px-2 py-1 text-sm"
          >
            {cameras.map((cam, idx) => (
              <option key={cam.deviceId} value={cam.deviceId}>
                {cam.label || `Kamera ${idx + 1}`}
              </option>
            ))}
          </select>
        </div>

        <button
          onClick={() => setDebugMode((v) => !v)}
          className={`flex items-center gap-2 px-3 py-1.5 rounded text-sm border ${
            debugMode
              ? "bg-amber-50 border-amber-300"
              : "bg-white border-gray-300"
          }`}
          title="Toggle debug overlay"
        >
          <Bug size={16} /> {debugMode ? "Debug ON" : "Debug OFF"}
        </button>
      </div>

      {/* Video + Canvas */}
      <div className="relative w-full max-w-[640px] aspect-video bg-gray-100 rounded-lg overflow-hidden">
        <video
          ref={videoRef}
          className="absolute w-full h-full object-cover"
          autoPlay
          playsInline
          style={{ display: "none" }}
        />
        <canvas
          ref={canvasRef}
          className="absolute w-full h-full object-cover"
        />

        {!webcamRunning && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-gray-50">
            <Hand size={48} className="text-gray-400 mb-2" />
            <p className="text-gray-500 mb-4">
              {modelLoaded ? "Kamera tidak aktif" : "Memuat model..."}
            </p>
            <Button
              onClick={startWebcam}
              disabled={!modelLoaded}
              className="flex items-center gap-2"
            >
              <PlayCircle size={18} />
              Mulai Kamera
            </Button>
          </div>
        )}
      </div>

      {/* Controls */}
      <div className="flex gap-4">
        <Button
          onClick={startWebcam}
          disabled={webcamRunning || !modelLoaded}
          variant="outline"
          className="flex items-center gap-2"
        >
          <PlayCircle size={18} />
          Mulai
        </Button>
        <Button
          onClick={stopWebcam}
          disabled={!webcamRunning}
          variant="destructive"
          className="flex items-center gap-2"
        >
          <Circle size={18} />
          Berhenti
        </Button>
      </div>

      {/* Current Gesture */}
      {webcamRunning && (
        <div className="bg-blue-50 p-4 rounded-lg border border-blue-200 w-full max-w-[680px]">
          <div className="flex items-center justify-between">
            <div className="text-blue-800 font-semibold">Gesture Saat Ini:</div>
            <div className="text-blue-700 text-sm">
              Hand: {handedness} • FPS: {fps} • Akurasi: {accuracy.toFixed(2)} •
              Latency: {latency.toFixed(1)}ms
            </div>
          </div>
          <div className="text-xl font-bold text-blue-600">
            {currentGesture}
          </div>
        </div>
      )}

      {/* DEBUG PANEL: koordinat (x,y,z) semua landmark */}
      {debugMode && lastLandmarks && (
        <div className="w-full max-w-[680px] border rounded-lg p-3 bg-gray-50">
          <div className="font-semibold mb-2">
            Debug Landmark (index: x, y, z)
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-xs font-mono">
            {lastLandmarks.map((p, i) => (
              <div key={i} className="bg-white border rounded px-2 py-1">
                <span className="font-bold mr-1">#{i}</span>
                x={p.x.toFixed(3)} y={p.y.toFixed(3)} z={(p.z ?? 0).toFixed(3)}
              </div>
            ))}
          </div>
          <div className="mt-3 text-xs font-mono">
            States: [
            {["Jempol", "Telunjuk", "Tengah", "Manis", "Kelingking"].map(
              (n, i) => (
                <span key={i}>
                  {i ? ", " : ""}
                  {n}:{fingerStates[i] ? "Buka" : "Tutup"}
                </span>
              )
            )}
            ]
          </div>
        </div>
      )}
    </div>
  );
}
