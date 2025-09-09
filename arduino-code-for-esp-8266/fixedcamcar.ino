#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>

const char* ssid = "ESP8266-CAR";
const char* password = "12345678";

ESP8266WebServer server(80);

const int pinENA = 16;
const int pinENB = 16;
const int pinIN4 = 5;
const int pinIN3 = 4;
const int pinIN2 = 0;
const int pinIN1 = 2;

void sendCORSHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
}

void setMotorSpeed(int speed) {
  analogWrite(pinENA, speed);
  analogWrite(pinENB, speed);
}

void maju() {
  sendCORSHeaders();
  setMotorSpeed(205);
  digitalWrite(pinIN1, HIGH);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinIN3, HIGH);
  digitalWrite(pinIN4, LOW);
  server.send(200, "text/plain", "Mobil Maju");
}

void mundur() {
  sendCORSHeaders();
  setMotorSpeed(205);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, HIGH);
  digitalWrite(pinIN3, LOW);
  digitalWrite(pinIN4, HIGH);
  server.send(200, "text/plain", "Mobil Maju");
}

void kanan() {
  sendCORSHeaders();
  setMotorSpeed(205);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, HIGH);
  digitalWrite(pinIN3, HIGH);
  digitalWrite(pinIN4, LOW);
  server.send(200, "text/plain", "Mobil Belok Kanan");
}
void kiri() {
  sendCORSHeaders();
  setMotorSpeed(205);
  digitalWrite(pinIN1, HIGH);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinIN3, LOW);
  digitalWrite(pinIN4, HIGH);
  server.send(200, "text/plain", "Mobil Belok Kiri");
}
void berhenti(){
  sendCORSHeaders();
  setMotorSpeed(0);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinIN3, LOW);
  digitalWrite(pinIN4, LOW);
  server.send(200, "text/plain", "Mobil Berhenti");
}

// Halaman utama
void handleRoot() {
  sendCORSHeaders();
  String html = R"rawliteral(
    <!DOCTYPE html>
    <html>
    <head>
      <title>ESP8266 Car Control</title>
    </head>
    <body>
      <h1>ESP8266 Car Control</h1>
    </body>
    </html>
  )rawliteral";
  server.send(200, "text/html", html);
}

void setup() {
  pinMode(pinENA, OUTPUT);
  pinMode(pinENB, OUTPUT);
  pinMode(pinIN1, OUTPUT);
  pinMode(pinIN2, OUTPUT);
  pinMode(pinIN3, OUTPUT);
  pinMode(pinIN4, OUTPUT);

  digitalWrite(pinENA, HIGH);
  digitalWrite(pinENB, HIGH);
  digitalWrite(pinIN1, LOW);
  digitalWrite(pinIN2, LOW);
  digitalWrite(pinIN3, LOW);
  digitalWrite(pinIN4, LOW);

  WiFi.softAP(ssid, password);

  server.on("/", handleRoot);
  server.on("/car/maju", maju);
  server.on("/car/mundur", mundur);
  server.on("/car/kiri", kiri);
  server.on("/car/kanan", kanan);
  server.on("/car/stop", berhenti);

  server.onNotFound([]() {
    sendCORSHeaders();
    server.send(204);
  });

  server.begin();
}

void loop() {
  server.handleClient();
}
