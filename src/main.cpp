#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BMP3XX.h>
#include <math.h>


// Edge Impulse inferencing library
#include <MajorProjectTest_inferencing.h>


// ============================
// Pin Map
// ============================
#define PIN_SDA       33
#define PIN_SCL       32
#define PIN_MPU_INT   34
#define PIN_BUZZER    18
#define PIN_LED       23
#define PIN_BUTTON    15   // INPUT_PULLUP


// ============================
// Environment / Altitude
// ============================
#define SEA_LEVEL_PRESSURE_HPA 1013.25f  // for absolute altitude display only


// ============================
// WiFi / MQTT
// ============================
const char* WIFI_SSID       = "BatPhone";
const char* WIFI_PASSWORD   = "12345678";


const char* MQTT_BROKER     = "broker.hivemq.com";
const int   MQTT_PORT       = 1883;
const char* MQTT_ALERTS     = "fall-detection-monitor/irfan/alerts";     // alerts topic
const char* MQTT_TELEMETRY  = "fall-detection-monitor/irfan/telemetry";  // features/telemetry
const char* MQTT_COMMANDS   = "fall-detection-monitor/irfan/commands";
const char* MQTT_CSV        = "fall-detection-monitor/irfan/csv";
const char* MQTT_CSV_HEADER = "fall-detection-monitor/irfan/csv_header";
const char* DEVICE_CODE     = "FDW001";                                   // must match backend


WiFiClient   espClient;
PubSubClient mqttClient(espClient);


// ============================
// Fall / Alarm behavior
// ============================
const float         ACC_IMPACT_THRESHOLD   = 50.0f;   // kept only as backup value
const unsigned long STARTUP_LED_MS         = 0;       // once connected, no LED indication
const unsigned long WARNING_MS             = 15000;   // 15 second warning before MQTT alert
const unsigned long BLINK_INTERVAL_MS      = 166;     // LED blink speed
const unsigned long IMPACT_COOLDOWN_MS     = 3000;    // prevent instant repeated trigger

// Warning stage buzzer: 3 beeps every 3 seconds
const unsigned long WARNING_BEEP_PERIOD_MS = 3000;
const unsigned long BEEP_ON_MS             = 120;
const unsigned long BEEP_OFF_MS            = 120;
const int           BEEPS_PER_BURST        = 3;

// After website reset: reminder beeps every 3 minutes
const unsigned long REMINDER_PERIOD_MS     = 120000;  // 2 minutes

// ============================
// Edge Impulse / TinyML config
// ============================
// Label index in the EI model that corresponds to "fall" — adjust if your
// model's label order differs (check EI_CLASSIFIER_LABEL_COUNT and the
// classifier output at runtime via Serial).
#define EI_FALL_LABEL_INDEX     1


// Confidence threshold: if the "fall" class scores above this, trigger detection.
// Start at 0.7 and tune after observing real inference output.
const float EI_FALL_THRESHOLD  = 0.70f;
const float BARO_GROUND_CONFIRM_M = -0.35f;  // checks height drop which is at least 35 cm below baseline to confirm fall


// ============================
// Speed -> sudden stop gate
// ============================
// A real fall usually has a fast movement / impact spike followed by a quick still period.
// This gate prevents TinyML/barometer from triggering on normal movement unless this pattern appears.
const float         FAST_DYN_ACCEL_MS2         = 9.0f;    // |aMag - 9.81| must exceed this to mark fast movement
const float         HARD_IMPACT_AMAG_MS2       = 24.0f;   // total accel magnitude backup trigger, about 2.4 g
const float         FAST_AMAG_DELTA_MS2        = 8.0f;    // sample-to-sample accel magnitude jump at 20 Hz
const float         STOP_ACCEL_DEV_MS2         = 1.3f;    // close to gravity means likely stopped/still
const unsigned long SPEED_STOP_WINDOW_MS       = 800;     // stop must happen within this after fast movement
const unsigned long STOP_DWELL_MS              = 250;     // must remain stopped for this long
const unsigned long SPEED_STOP_LATCH_MS        = 1200;    // allow ML/barometer to catch up after the pattern


// EI inference is done on a rolling window; we re-run every N loop ticks
// (each tick is ~20 ms => 50 Hz). EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE / axes
// gives the required number of samples. We collect them in a circular buffer.
#define EI_N_AXES               3   // accX, accY, accZ fed to the model

// Set to 1 because the current output channels are observed swapped.
// This swaps accel <-> gyro in software before aMag, TinyML, CSV, MQTT, and Serial prints.
// Set to 0 again if the raw MPU6050 readings are corrected later.
#define SWAP_ACCEL_GYRO_CHANNELS 1

static float ei_raw_buf[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];  // EI sample buffer
static int   ei_buf_ix  = 0;
static bool  ei_buf_full = false;


// Detection source tracking (for MQTT payload)
static bool  lastDetectionWasML = false;


// Speed-stop detector state
// WAIT_FAST: waiting for fast movement / impact spike
// WAIT_STOP: fast movement seen, now waiting for sudden stop
#define SPEED_STOP_WAIT_FAST 0
#define SPEED_STOP_WAIT_STOP 1
static uint8_t       speedStopState     = SPEED_STOP_WAIT_FAST;
static unsigned long tFastMovementSeen  = 0;
static unsigned long tStopCandidate     = 0;
static unsigned long tLastSpeedStop     = 0;
static float         prevSpeedStopAMag  = NAN;
static float         g_lastDynAccel     = 0.0f;
static float         g_lastAMagDelta    = 0.0f;
static bool          g_speedStopRecent  = false;


// ============================
// BMP388 filtering / baseline
// ============================
const unsigned long BMP_WARMUP_MS          = 30000;  // warm-up before baseline
const int           BASELINE_SAMPLES       = 128;    // filtered samples to average
const int           P_SMA_LEN              = 50;     // pressure moving avg (~1 s at 50 Hz)
const bool          USE_DEADBAND           = true;   // cosmetic display deadband near zero


// Anti-creep (motion-gated auto re-zero)
const float         STILL_ACC_DEV          = 1.0f;   // |accMag - 9.81| < this => still
const unsigned long STILL_DWELL_MS         = 2500;   // dwell before re-zero
const int           REL_VAR_LEN            = 20;     // ~0.4 s variance window
const float         REL_STD_THRESH         = 0.015f; // 1.5 cm std-dev => settled
const float         REZERO_ALPHA           = 0.05f;  // 5% baseline blend when settled
const float         LEAK_ALPHA             = 0.0f;   // 0 disables background leak


// ============================
// Telemetry / TinyML features
// ============================
const unsigned long GRAPH_TELEMETRY_INTERVAL_MS = 3000; // send graph data every 3 seconds
const int A_WIN_LEN                         = 50;    // ~1 s accel-mag stats window at 50 Hz
const int ALT_SEC_BUF                       = 4;     // keep 4 seconds for dAlt1s/dAlt3s
const unsigned long SENSOR_SAMPLE_INTERVAL_MS = 50;   // reads data at 20 Hz/s
const unsigned long CSV_LOG_INTERVAL_MS = 50;         // print CSV 20 times per second


// ============================
// Objects
// ============================
Adafruit_MPU6050 mpu;
Adafruit_BMP3XX  bmp;


// ============================
// State — Alarm/Fall flow
// ============================
enum FallState { NORMAL, WARNING_STAGE, ALARM_SENT, REMINDER_MODE };
FallState fallState = NORMAL;

bool alarmActive     = false;
bool buzzerActive    = false;
bool ledBlinkState   = false;
bool fallMqttSent    = false;

// Buzzer beep pattern variables
bool beepBurstActive = false;
bool beepOn          = false;
int  beepOnCount     = 0;

unsigned long tStartup       = 0;
unsigned long tLastBlink     = 0;
unsigned long tLastImpact    = 0;
unsigned long tLastPrint     = 0;
unsigned long tFallStage     = 0;
unsigned long tLastBeepBurst = 0;
unsigned long tBeepToggle    = 0;

// ============================
// State — Pressure/Baseline
// ============================
unsigned long tBmpInit     = 0;
bool   pBaselineReady      = false;
float  p0                  = NAN;    // baseline pressure (Pa)
float  p0Sum               = 0.0f;
int    p0Count             = 0;

float  pBuf[P_SMA_LEN];
int    pIdx                = 0;
bool   pFilled             = false;
float  pFilt               = NAN;

bool   isStill             = false;
unsigned long tStillSince  = 0;

float  relDispBuf[20];                 // display smoothing buffer
int    rDBIdx              = 0;
bool   rDBFill             = false;

float  relVarBuf[REL_VAR_LEN];         // variance check buffer
int    relVarIdx           = 0;
bool   relVarFilled        = false;

// Keep last alt rel values globally for alert payloads
float g_lastAltRel = NAN, g_lastAltRelSmooth = NAN;


// ============================
// Telemetry buffers/structs
// ============================
struct StatBuf {
  float sum = 0, sum2 = 0, minv = INFINITY, maxv = -INFINITY;
  int   n = 0;
  void reset() { sum = sum2 = 0; minv = INFINITY; maxv = -INFINITY; n = 0; }
  void add(float x) { sum += x; sum2 += x*x; if (x < minv) minv = x; if (x > maxv) maxv = x; n++; }
  float mean() const { return n ? sum / n : NAN; }
  float stddev() const { return (n > 1) ? sqrtf(fmaxf(0.0f, sum2 / n - (sum / n)*(sum / n))) : NAN; }
};


struct FeaturePacket {
  uint32_t ms;
  float ax, ay, az;
  float gx, gy, gz;
  float aMag, gMag, aJerk;
  float aMean, aStd, aMin, aMax;
  float pressureHpa;
  float altRel, altRelSmooth, dAlt1s, dAlt3s;
  uint8_t isStill, fallState, alarm, buzzer;
  // ML inference results (appended to telemetry)
  float  mlFallScore;
  uint8_t mlTriggered;
};

float aMagBuf[A_WIN_LEN]; int aIdx=0; bool aFill=false;
float prevAMag = NAN;

float altSecBuf[ALT_SEC_BUF]; int altSecIdx=0; bool altSecFill=false;

StatBuf aWin;

uint32_t lastFeatureMs = 0;
uint32_t lastCsvMs = 0;

// ============================
// Edge Impulse helpers
// ============================


/**
 * @brief Feed the current accelerometer sample into the EI rolling buffer.
 *        Must be called once per loop iteration (20 Hz) BEFORE runInference().
 */
void ei_push_sample(float ax, float ay, float az) {
  // EI expects [ax0, ay0, az0, ax1, ay1, az1, ...]
  int base = ei_buf_ix * EI_N_AXES;
  ei_raw_buf[base + 0] = ax;
  ei_raw_buf[base + 1] = ay;
  ei_raw_buf[base + 2] = az;
  ei_buf_ix++;
  if (ei_buf_ix >= (int)(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE / EI_N_AXES)) {
    ei_buf_ix  = 0;
    ei_buf_full = true;
  }
}


/**
 * @brief Run the Edge Impulse classifier on the current rolling buffer.
 *        Returns the fall confidence score [0.0–1.0], or -1.0 on error /
 *        if the buffer isn't full yet.
 */
float ei_run_inference() {
  if (!ei_buf_full) return -1.0f;


  signal_t signal;
  int err = numpy::signal_from_buffer(ei_raw_buf, EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, &signal);
  if (err != 0) {
    Serial.print("[EI] signal_from_buffer error: "); Serial.println(err);
    return -1.0f;
  }


  ei_impulse_result_t result = { 0 };
  err = run_classifier(&signal, &result, false);
  if (err != EI_IMPULSE_OK) {
    Serial.print("[EI] run_classifier error: "); Serial.println(err);
    return -1.0f;
  }


  // Log all class scores at 1 Hz (avoids Serial flooding)
  static unsigned long lastEiPrint = 0;
  unsigned long now = millis();
  if (now - lastEiPrint >= 3000) {
    lastEiPrint = now;
    Serial.println("[EI] Inference results:");
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
      Serial.print("  "); Serial.print(result.classification[i].label);
      Serial.print(": "); Serial.println(result.classification[i].value, 4);
    }
#if EI_CLASSIFIER_HAS_ANOMALY == 1
    Serial.print("  anomaly: "); Serial.println(result.anomaly, 4);
#endif
  }


  if (EI_FALL_LABEL_INDEX < (int)EI_CLASSIFIER_LABEL_COUNT) {
    return result.classification[EI_FALL_LABEL_INDEX].value;
  }
  return -1.0f;
}



// ============================
// Helpers — Speed -> sudden stop detector
// ============================
void resetSpeedStopDetector() {
  speedStopState = SPEED_STOP_WAIT_FAST;
  tFastMovementSeen = 0;
  tStopCandidate = 0;
}

bool speedToSuddenStopDetected(unsigned long now, float aMagNow) {
  if (!isfinite(aMagNow)) {
    resetSpeedStopDetector();
    return false;
  }

  // Dynamic acceleration: how far we are from normal gravity at rest.
  const float dynAccel = fabsf(aMagNow - 9.81f);
  const float aMagDelta = isfinite(prevSpeedStopAMag) ? fabsf(aMagNow - prevSpeedStopAMag) : 0.0f;
  prevSpeedStopAMag = aMagNow;

  g_lastDynAccel = dynAccel;
  g_lastAMagDelta = aMagDelta;

  const bool fastMovement =
    (dynAccel  >= FAST_DYN_ACCEL_MS2) ||
    (aMagNow   >= HARD_IMPACT_AMAG_MS2) ||
    (aMagDelta >= FAST_AMAG_DELTA_MS2);

  const bool stopped = (dynAccel <= STOP_ACCEL_DEV_MS2);

  if (speedStopState == SPEED_STOP_WAIT_FAST) {
    if (fastMovement) {
      speedStopState = SPEED_STOP_WAIT_STOP;
      tFastMovementSeen = now;
      tStopCandidate = 0;

      Serial.print("[SPEED_STOP] Fast movement seen. aMag=");
      Serial.print(aMagNow, 2);
      Serial.print(" dyn=");
      Serial.print(dynAccel, 2);
      Serial.print(" delta=");
      Serial.println(aMagDelta, 2);
    }
    return false;
  }

  if (speedStopState == SPEED_STOP_WAIT_STOP) {
    if (now - tFastMovementSeen > SPEED_STOP_WINDOW_MS) {
      resetSpeedStopDetector();
      return false;
    }

    if (stopped) {
      if (tStopCandidate == 0) {
        tStopCandidate = now;
      }

      if (now - tStopCandidate >= STOP_DWELL_MS) {
        tLastSpeedStop = now;
        resetSpeedStopDetector();

        Serial.print("[SPEED_STOP] Sudden stop confirmed. aMag=");
        Serial.print(aMagNow, 2);
        Serial.print(" dyn=");
        Serial.print(dynAccel, 2);
        Serial.print(" latch=");
        Serial.print(SPEED_STOP_LATCH_MS);
        Serial.println("ms");

        return true;
      }
    } else {
      tStopCandidate = 0;

      // Another strong spike during the same event refreshes the window.
      if (fastMovement) {
        tFastMovementSeen = now;
      }
    }
  }

  return false;
}

// ============================
// Helpers — Pressure
// ============================
float smoothPressure(float p) {
  pBuf[pIdx] = p;
  pIdx = (pIdx + 1) % P_SMA_LEN;
  if (pIdx == 0) pFilled = true;
  int n = pFilled ? P_SMA_LEN : pIdx;
  if (n <= 0) return p;
  float s = 0.0f;
  for (int i = 0; i < n; i++) s += pBuf[i];
  return s / (float)n;
}


float pressureToAltitude(float p_pa, float p0_hpa) {
  if (!isfinite(p_pa) || !isfinite(p0_hpa) || p0_hpa <= 0.0f) return NAN;
  float p_hpa = p_pa * 0.01f;
  float ratio = p_hpa / p0_hpa;
  ratio = fminf(fmaxf(ratio, 0.5f), 1.5f);   // guard powf domain
  return 44330.0f * (1.0f - powf(ratio, 0.1903f));
}


// ============================
// Helpers — Alarm/Fall
// ============================
void ledBlinkTick(unsigned long now) {
  if (now - tLastBlink >= BLINK_INTERVAL_MS) {
    tLastBlink = now;
    ledBlinkState = !ledBlinkState;
    digitalWrite(PIN_LED, ledBlinkState ? HIGH : LOW);
  }
}


void resetBeepBurst(unsigned long now, unsigned long periodMs) {
  beepBurstActive = false;
  beepOn = false;
  beepOnCount = 0;
  tBeepToggle = now;
  tLastBeepBurst = now - periodMs;   // start first beep burst immediately
  digitalWrite(PIN_BUZZER, LOW);
}


void tripleBeepTick(unsigned long now, unsigned long periodMs) {
  if (!beepBurstActive && (now - tLastBeepBurst >= periodMs)) {
    beepBurstActive = true;
    beepOn = true;
    beepOnCount = 1;
    tLastBeepBurst = now;
    tBeepToggle = now;
    digitalWrite(PIN_BUZZER, HIGH);
    return;
  }

  if (!beepBurstActive) {
    return;
  }

  if (beepOn && (now - tBeepToggle >= BEEP_ON_MS)) {
    beepOn = false;
    tBeepToggle = now;
    digitalWrite(PIN_BUZZER, LOW);
    return;
  }

  if (!beepOn && (now - tBeepToggle >= BEEP_OFF_MS)) {
    if (beepOnCount >= BEEPS_PER_BURST) {
      beepBurstActive = false;
      digitalWrite(PIN_BUZZER, LOW);
      return;
    }

    beepOn = true;
    beepOnCount++;
    tBeepToggle = now;
    digitalWrite(PIN_BUZZER, HIGH);
  }
}


bool barometerConfirmsFall(bool bmpOk, bool baselineReady,
                           float pressureHpa, float altRelSmooth,
                           float mlScore, float aMagNow, float gMagNow) {
  if (!bmpOk || !isfinite(pressureHpa)) {
    Serial.print("[FALL] IGNORED ml=");
    Serial.print(mlScore, 4);
    Serial.print(" aMag=");
    Serial.print(aMagNow, 2);
    Serial.print(" gMag=");
    Serial.print(gMagNow, 2);
    Serial.println(" reason=barometer_read_invalid");
    return false;
  }

  if (!baselineReady || !isfinite(altRelSmooth)) {
    Serial.print("[FALL] IGNORED ml=");
    Serial.print(mlScore, 4);
    Serial.print(" aMag=");
    Serial.print(aMagNow, 2);
    Serial.print(" gMag=");
    Serial.print(gMagNow, 2);
    Serial.println(" reason=barometer_baseline_not_ready");
    return false;
  }

  bool watchOnGround = (altRelSmooth <= BARO_GROUND_CONFIRM_M);

  Serial.print(watchOnGround ? "[FALL] CONFIRMED " : "[FALL] IGNORED ");
  Serial.print("ml=");
  Serial.print(mlScore, 4);
  Serial.print(" aMag=");
  Serial.print(aMagNow, 2);
  Serial.print(" gMag=");
  Serial.print(gMagNow, 2);
  Serial.print(" pressure=");
  Serial.print(pressureHpa, 2);
  Serial.print("hPa altRelSmooth=");
  Serial.print(altRelSmooth, 3);
  Serial.print("m groundThreshold<=");
  Serial.print(BARO_GROUND_CONFIRM_M, 2);
  Serial.println(watchOnGround ? "m reason=watch_on_ground" : "m reason=watch_not_on_ground");

  return watchOnGround;
}


void startWarningStage() {
  unsigned long now = millis();

  fallState = WARNING_STAGE;
  tFallStage = now;
  tLastBlink = now;
  ledBlinkState = false;

  alarmActive = false;
  buzzerActive = false;
  fallMqttSent = false;

  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);

  resetBeepBurst(now, WARNING_BEEP_PERIOD_MS);

  Serial.println("WARNING STAGE STARTED.");
  Serial.println("15 seconds: LED blinks and buzzer beeps 3 times every 3 seconds.");
  Serial.println("Press watch button now to cancel false alarm.");
}


void cancelFallProcess() {
  fallState = NORMAL;
  alarmActive = false;
  buzzerActive = false;
  fallMqttSent = false;
  ledBlinkState = false;

  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);

  Serial.println("FALL PROCESS CANCELLED BY WATCH BUTTON DURING WARNING STAGE.");
  Serial.println("System returned to NORMAL monitoring.");
}


void alarmStart() {
  unsigned long now = millis();

  alarmActive   = true;
  buzzerActive  = true;
  ledBlinkState = false;
  tLastBlink    = now;

  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);

  resetBeepBurst(now, WARNING_BEEP_PERIOD_MS);

  Serial.print("MQTT ALERT ALARM MODE STARTED at ms = ");
  Serial.println(now);
  Serial.println("LED will keep blinking. Buzzer will beep 3 times every 3 seconds.");
  Serial.println("Watch button is disabled until website reset command.");
  Serial.println("CSV_HEADER,ms,ax,ay,az,gx,gy,gz,aMag,gMag,pressureHpa,altRel,altRelSmooth,mlFallScore");
}


void startReminderMode() {
  unsigned long now = millis();

  fallState = REMINDER_MODE;
  alarmActive = false;
  buzzerActive = true;
  ledBlinkState = false;
  tLastBlink = now;

  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);

  resetBeepBurst(now, REMINDER_PERIOD_MS);

  Serial.println("WEBSITE RESET COMMAND RECEIVED.");
  Serial.println("Continuous alarm stopped. Watch button enabled again.");
  Serial.println("REMINDER MODE: LED keeps blinking and buzzer beeps 3 times every 2 minutes until watch button is pressed.");
}


void finishReminderAndReturnNormal() {
  fallState = NORMAL;
  alarmActive = false;
  buzzerActive = false;
  ledBlinkState = false;
  fallMqttSent = false;

  tLastImpact = millis();

  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);

  Serial.println("MANUAL WATCH BUTTON PRESSED AFTER WEBSITE RESET.");
  Serial.println("System returned to NORMAL. Ready to detect next fall.");
}


void alarmStop() {
  finishReminderAndReturnNormal();
}


// ============================
// WiFi / MQTT
// ============================

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  Serial.print("MQTT COMMAND RECEIVED. Topic: ");
  Serial.println(topic);

  char message[256];

  if (length >= sizeof(message)) {
    Serial.println("MQTT command too long. Ignored.");
    return;
  }

  memcpy(message, payload, length);
  message[length] = '\0';

  Serial.print("MQTT COMMAND PAYLOAD: ");
  Serial.println(message);

  JsonDocument doc;
  DeserializationError error = deserializeJson(doc, message);

  if (error) {
    Serial.println("Invalid command JSON. Ignored.");
    return;
  }

  const char* deviceCode = doc["deviceCode"] | "";
  const char* command = doc["command"] | "";

  if (strcmp(deviceCode, DEVICE_CODE) != 0) {
    Serial.println("Command is for another device. Ignored.");
    return;
  }

  if (strcmp(command, "reset_alarm") == 0 ||
      strcmp(command, "clear_alarm") == 0 ||
      strcmp(command, "alarm_cleared") == 0) {

    Serial.println("RESET COMMAND ACCEPTED FROM WEBSITE.");

    startReminderMode();

    Serial.println("ESP32 continuous alarm stopped. Reminder mode started.");
    return;
  }

  Serial.println("Unknown command. Ignored.");
}

void technicalBlink() {
  digitalWrite(PIN_LED, HIGH);
  delay(120);
  digitalWrite(PIN_LED, LOW);
  delay(880);
}


void connectToWiFi() {
  Serial.print("Connecting to WiFi: "); Serial.println(WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    Serial.println("Connecting to WiFi... LED one blink per second.");
    technicalBlink();
  }
  digitalWrite(PIN_LED, LOW);
  Serial.println("WiFi connected.");
  Serial.print("IP: "); Serial.println(WiFi.localIP());
}


void connectToMQTT() {
  while (!mqttClient.connected()) {
    Serial.print("Connecting to MQTT broker... ");

    String clientId = "ESP32-FallDetector-";
    clientId += DEVICE_CODE;
    clientId += "-";
    clientId += String((uint32_t)esp_random(), HEX);

    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("connected.");

      mqttClient.subscribe(MQTT_COMMANDS);
      Serial.print("Subscribed to command topic: ");
      Serial.println(MQTT_COMMANDS);

      digitalWrite(PIN_LED, LOW);
    } else {
      Serial.print("failed, rc=");
      Serial.print(mqttClient.state());
      Serial.println(" retrying. LED one blink per second.");
      technicalBlink();
    }
  }
}


// ============================
// MQTT Publishing (Alerts)
// ============================
bool publishFallDetected(float pressureHpa, float altitudeM,
                         float ax, float ay, float az,
                         float gx, float gy, float gz,
                         float mlScore) {
  JsonDocument doc;

  doc["deviceCode"] = DEVICE_CODE;
  doc["eventType"] = "fall_detected";
  doc["detectionSource"] = "tinyml_barometer";

  doc["mlFallScore"] = (mlScore >= 0.0f) ? mlScore : 1.0f;

  doc["pressureHpa"] = isfinite(pressureHpa) ? pressureHpa : 0;
  doc["altitudeM"] = isfinite(altitudeM) ? altitudeM : 0;

  doc["accelX"] = ax;
  doc["accelY"] = ay;
  doc["accelZ"] = az;

  doc["gyroX"] = gx;
  doc["gyroY"] = gy;
  doc["gyroZ"] = gz;

  doc["ledActive"] = true;
  doc["buzzerActive"] = true;

  char payload[300];
  size_t len = serializeJson(doc, payload, sizeof(payload));

  if (!mqttClient.connected()) {
    connectToMQTT();
  }

  mqttClient.loop();

  bool sent = false;

  for (int attempt = 1; attempt <= 3; attempt++) {
    bool ok = mqttClient.publish(MQTT_ALERTS, payload, len);

    Serial.print("MQTT FALL ATTEMPT ");
    Serial.print(attempt);
    Serial.println(ok ? " SENT" : " FAILED");

    if (ok) {
      sent = true;
    }

    mqttClient.loop();
    delay(150);
  }

  Serial.print("MQTT FALL PAYLOAD: ");
  Serial.println(payload);

  Serial.print("MQTT FALL PAYLOAD LENGTH: ");
  Serial.println(len);

  Serial.println(sent ? "MQTT FALL SENT TO BROKER" : "MQTT FALL FAILED ALL ATTEMPTS");

  return sent;
}


bool publishAlarmCleared(float pressureHpa, float altitudeM,
                         float ax, float ay, float az,
                         float gx, float gy, float gz) {
  JsonDocument doc;

  doc["deviceCode"] = DEVICE_CODE;
  doc["eventType"] = "alarm_cleared";

  doc["pressureHpa"] = isfinite(pressureHpa) ? pressureHpa : 0;
  doc["altitudeM"] = isfinite(altitudeM) ? altitudeM : 0;

  doc["accelX"] = ax;
  doc["accelY"] = ay;
  doc["accelZ"] = az;

  doc["gyroX"] = gx;
  doc["gyroY"] = gy;
  doc["gyroZ"] = gz;

  doc["ledActive"] = false;
  doc["buzzerActive"] = false;

  char payload[280];
  size_t len = serializeJson(doc, payload, sizeof(payload));

  bool sent = mqttClient.publish(MQTT_ALERTS, payload, len);

  Serial.print("MQTT CLEAR PAYLOAD: ");
  Serial.println(payload);

  Serial.print("MQTT CLEAR PAYLOAD LENGTH: ");
  Serial.println(len);

  Serial.println(sent ? "MQTT CLEAR SENT" : "MQTT CLEAR FAILED");

  return sent;
}


void sendFinalFallAlert(float pressureHpa, float altitudeM,
                        float ax, float ay, float az,
                        float gx, float gy, float gz,
                        float mlScore) {
  if (fallMqttSent) {
    return;
  }

  unsigned long now = millis();

  // Safety guard: fall_detected MQTT must NOT be sent before 15 seconds.
  if (fallState != WARNING_STAGE) {
    Serial.println("MQTT fall alert blocked: not in WARNING_STAGE.");
    return;
  }

  if (now - tFallStage < WARNING_MS) {
    static unsigned long lastBlockedPrint = 0;

    if (now - lastBlockedPrint >= 1000) {
      lastBlockedPrint = now;

      Serial.print("MQTT fall alert blocked. Warning time left: ");
      Serial.print((WARNING_MS - (now - tFallStage)) / 1000);
      Serial.println(" seconds");
    }

    return;
  }

  bool sent = publishFallDetected(
    pressureHpa,
    altitudeM,
    ax,
    ay,
    az,
    gx,
    gy,
    gz,
    mlScore
  );

  fallMqttSent = sent;

  if (sent) {
    fallState = ALARM_SENT;
    alarmStart();

    Serial.println("FINAL FALL ALERT SENT TO WEBSITE.");
    Serial.println("System is now in ALARM_SENT. Watch button disabled.");
  } else {
    Serial.println("FINAL FALL ALERT FAILED. MQTT was not sent.");
  }
}


// ============================
// Telemetry (Features)
// ============================
void featureUpdateWindows(float aMagNow, float altRelSmoothNow) {
  // Accel magnitude rolling window (~1 s @50Hz)
  aWin.add(aMagNow);
  aMagBuf[aIdx] = aMagNow;
  aIdx = (aIdx + 1) % A_WIN_LEN;
  if (aIdx == 0) { aFill = true; aWin.reset(); for (int i=0;i<A_WIN_LEN;i++) aWin.add(aMagBuf[i]); }


  // 1 Hz sampled altRelSmooth for dAlt deltas
  altSecBuf[altSecIdx] = altRelSmoothNow;
  altSecIdx = (altSecIdx + 1) % ALT_SEC_BUF;
  if (altSecIdx == 0) altSecFill = true;
}


FeaturePacket makeFeature(uint32_t ms,
                          float ax, float ay, float az,
                          float gx, float gy, float gz,
                          float aMagNow, float pressureHpa,
                          float altRel, float altRelSmoothNow,
                          bool isStillFlag, FallState st, bool alarmFlag, bool buzzerFlag,
                          float mlFallScore) {
  FeaturePacket f{};
  f.ms = ms;


  f.ax = ax; f.ay = ay; f.az = az;
  f.gx = gx; f.gy = gy; f.gz = gz;


  f.aMag = aMagNow;
  f.gMag = sqrtf(gx*gx + gy*gy + gz*gz);
  f.aJerk = (isfinite(prevAMag) ? fabsf(aMagNow - prevAMag) : 0.0f);
  prevAMag = aMagNow;


  f.aMean = aWin.mean();
  f.aStd  = aWin.stddev();
  f.aMin  = aWin.minv;
  f.aMax  = aWin.maxv;
  f.pressureHpa = pressureHpa;


  f.altRel       = altRel;
  f.altRelSmooth = altRelSmoothNow;


  float nowV = altRelSmoothNow;
  float d1 = NAN, d3 = NAN;
  if (altSecFill) {
    int idx1 = (altSecIdx - 1 + ALT_SEC_BUF) % ALT_SEC_BUF;
    int idx3 = (altSecIdx - 3 + ALT_SEC_BUF) % ALT_SEC_BUF;
    d1 = nowV - altSecBuf[idx1];
    d3 = nowV - altSecBuf[idx3];
  }
  f.dAlt1s = d1;
  f.dAlt3s = d3;


  f.isStill   = isStillFlag ? 1 : 0;
  f.fallState = (uint8_t)st;
  f.alarm     = alarmFlag ? 1 : 0;
  f.buzzer    = buzzerFlag ? 1 : 0;


  f.mlFallScore  = mlFallScore;
  f.mlTriggered  = (mlFallScore >= EI_FALL_THRESHOLD) ? 1 : 0;


  return f;
}


void publishFeaturesMQTT(const FeaturePacket& f) {
  StaticJsonDocument<512> doc;

  doc["deviceCode"] = DEVICE_CODE;
  doc["eventType"]  = "telemetry";

  doc["pressureHpa"] = isfinite(f.pressureHpa) ? f.pressureHpa : 0;
  doc["altitudeM"]   = isfinite(f.altRelSmooth) ? f.altRelSmooth : 0;

  doc["accelX"] = f.ax;
  doc["accelY"] = f.ay;
  doc["accelZ"] = f.az;

  doc["gyroX"] = f.gx;
  doc["gyroY"] = f.gy;
  doc["gyroZ"] = f.gz;

  doc["ledActive"] = false;
  doc["buzzerActive"] = (f.buzzer == 1);

  doc["mlFallScore"] = f.mlFallScore;

  char payload[512];
  size_t len = serializeJson(doc, payload, sizeof(payload));

  mqttClient.publish(MQTT_TELEMETRY, payload, len);
}


void printFeaturesCSV(const FeaturePacket& f) {
  Serial.print("CSV,");
  Serial.print(f.ms); Serial.print(',');
  Serial.print(f.ax); Serial.print(',');
  Serial.print(f.ay); Serial.print(',');
  Serial.print(f.az); Serial.print(',');
  Serial.print(f.gx); Serial.print(',');
  Serial.print(f.gy); Serial.print(',');
  Serial.print(f.gz); Serial.print(',');
  Serial.print(f.aMag); Serial.print(',');
  Serial.print(f.gMag); Serial.print(',');
  Serial.print(f.pressureHpa); Serial.print(',');
  Serial.print(f.altRel); Serial.print(',');
  Serial.print(f.altRelSmooth); Serial.print(',');
  Serial.print(f.mlFallScore, 4);
  Serial.println();
}


// ============================
// Setup
// ============================
void setup() {
  Serial.begin(115200);
  delay(300);


  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_MPU_INT, INPUT);


  digitalWrite(PIN_LED, LOW);
  digitalWrite(PIN_BUZZER, LOW);


  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);


  if (!mpu.begin()) {
    Serial.println("ERROR: MPU6050 not found.");
    while (true) { digitalWrite(PIN_LED, HIGH); delay(150); digitalWrite(PIN_LED, LOW); delay(150); }
  }
  if (!bmp.begin_I2C()) {
    Serial.println("ERROR: BMP388 not found.");
    while (true) { digitalWrite(PIN_LED, HIGH); delay(400); digitalWrite(PIN_LED, LOW); delay(400); }
  }


  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);


  bmp.setTemperatureOversampling(BMP3_OVERSAMPLING_8X);
  bmp.setPressureOversampling(BMP3_OVERSAMPLING_16X);
  bmp.setIIRFilterCoeff(BMP3_IIR_FILTER_COEFF_63);
  bmp.setOutputDataRate(BMP3_ODR_50_HZ);


  connectToWiFi();
  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setBufferSize(1536);  // default is 256, may need more for complex payloads
  mqttClient.setCallback(onMqttMessage);
  connectToMQTT();
  Serial.println("MQTT ready.");


  // Print EI model info
  Serial.println("[EI] Model info:");
  Serial.print("  DSP input frame size: "); Serial.println(EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE);
  Serial.print("  Raw samples per frame: "); Serial.println(EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME);
  Serial.print("  Interval ms: "); Serial.println(EI_CLASSIFIER_INTERVAL_MS);
  Serial.print("  Label count: "); Serial.println(EI_CLASSIFIER_LABEL_COUNT);
  Serial.print("  Fall label index: "); Serial.println(EI_FALL_LABEL_INDEX);
  Serial.print("  Fall confidence threshold: "); Serial.println(EI_FALL_THRESHOLD);


  // CSV header for telemetry (Grafana/Telegraf friendly)
  Serial.println("CSV_HEADER,ms,ax,ay,az,gx,gy,gz,aMag,gMag,pressureHpa,altRel,altRelSmooth,mlFallScore");


    // Once Wi-Fi and MQTT are connected, LED should be OFF during normal monitoring
  tStartup = millis();
  digitalWrite(PIN_LED, LOW);


  // Baro warm-up start
  tBmpInit = millis();


  Serial.println("System ready. Detection: speed-stop gate + TinyML + barometer confirmation.");
  Serial.println("Flow: speed-stop -> TinyML -> barometer -> 15s warning -> MQTT fall_detected -> website reset -> reminder mode -> manual acknowledgement.");
  Serial.println("Pins: SDA=33, SCL=32, INT=34, Buzzer=18, LED=23, Button=15");
}


// ============================
// Main Loop
// ============================
void loop() {
  unsigned long now = millis();


  // Maintain connectivity
  if (WiFi.status() != WL_CONNECTED) connectToWiFi();
  if (!mqttClient.connected()) connectToMQTT();
  mqttClient.loop();


  // Startup LED window
  if (now - tStartup < STARTUP_LED_MS) {
    digitalWrite(PIN_LED, HIGH);
    digitalWrite(PIN_BUZZER, LOW);
    delay(10);
    return;
  }


  const bool buttonPressed = (digitalRead(PIN_BUTTON) == LOW);


  // Read IMU
  sensors_event_t rawAccel, rawGyro, temp;
  mpu.getEvent(&rawAccel, &rawGyro, &temp);

  // Corrected IMU channels used everywhere below.
  // With SWAP_ACCEL_GYRO_CHANNELS = 1:
  //   accelX/Y/Z uses raw gyro channel
  //   gyroX/Y/Z uses raw accel channel
#if SWAP_ACCEL_GYRO_CHANNELS
  const float ax = rawGyro.gyro.x;
  const float ay = rawGyro.gyro.y;
  const float az = rawGyro.gyro.z;

  const float gx = rawAccel.acceleration.x;
  const float gy = rawAccel.acceleration.y;
  const float gz = rawAccel.acceleration.z;
#else
  const float ax = rawAccel.acceleration.x;
  const float ay = rawAccel.acceleration.y;
  const float az = rawAccel.acceleration.z;

  const float gx = rawGyro.gyro.x;
  const float gy = rawGyro.gyro.y;
  const float gz = rawGyro.gyro.z;
#endif

  const float aMag = sqrtf(ax*ax + ay*ay + az*az);
  const float gMag = sqrtf(gx*gx + gy*gy + gz*gz);

  const float gDev = fabsf(aMag - 9.81f);
  isStill = (gDev < STILL_ACC_DEV);


  // ---- Edge Impulse: push sample & run inference ----
  ei_push_sample(ax, ay, az);
  float mlFallScore = ei_run_inference();   // -1 if buffer not full yet
  bool  mlFallNow   = (mlFallScore >= EI_FALL_THRESHOLD);

  // ---- Speed -> sudden stop gate ----
  const bool speedStopNow = speedToSuddenStopDetected(now, aMag);
  g_speedStopRecent = speedStopNow || (tLastSpeedStop != 0 && (now - tLastSpeedStop <= SPEED_STOP_LATCH_MS));


  // Read BMP
  const bool bmpOk = bmp.performReading();
  float p_pa = NAN, pressureHpa = NAN, altitudeAbsM = NAN;
  if (bmpOk) {
    p_pa = bmp.pressure;
    pressureHpa = p_pa * 0.01f;
    pFilt = smoothPressure(p_pa);


    if (!pBaselineReady) {
      if (now - tBmpInit >= BMP_WARMUP_MS) {
        p0Sum += pFilt;
        p0Count++;
        if (p0Count >= BASELINE_SAMPLES) {
          p0 = p0Sum / (float)p0Count;
          pBaselineReady = true;
          Serial.print("Baseline (p0): "); Serial.print(p0 * 0.01f, 2); Serial.println(" hPa");
        }
      }
    } else {
      if (LEAK_ALPHA > 0.0f && isStill) {
        p0 = (1.0f - LEAK_ALPHA) * p0 + LEAK_ALPHA * pFilt;
      }
    }


    altitudeAbsM = pressureToAltitude(p_pa, SEA_LEVEL_PRESSURE_HPA);
  }

  // Relative altitude with anti-creep
  float altRel = NAN, altRelSmooth = NAN;
  if (bmpOk && pBaselineReady && isfinite(p0) && p0 > 0.0f) {
    const float p_hpa  = p_pa * 0.01f;
    const float p0_hpa = p0  * 0.01f;
    float ratio = p_hpa / p0_hpa;
    ratio = fminf(fmaxf(ratio, 0.5f), 1.5f);
    altRel = 44330.0f * (1.0f - powf(ratio, 0.1903f));

    relDispBuf[rDBIdx] = altRel;
    rDBIdx = (rDBIdx + 1) % (int)(sizeof(relDispBuf)/sizeof(relDispBuf[0]));
    if (rDBIdx == 0) rDBFill = true;
    int rn = rDBFill ? (int)(sizeof(relDispBuf)/sizeof(relDispBuf[0])) : rDBIdx;
    float rs = 0.0f; for (int i = 0; i < rn; i++) rs += relDispBuf[i];
    altRelSmooth = (rn > 0) ? (rs / (float)rn) : altRel;

    if (isStill) { if (tStillSince == 0) tStillSince = now; }
    else         { tStillSince = 0; }

    relVarBuf[relVarIdx] = altRel;
    relVarIdx = (relVarIdx + 1) % REL_VAR_LEN;
    if (relVarIdx == 0) relVarFilled = true;

    if (relVarFilled && tStillSince && (now - tStillSince) >= STILL_DWELL_MS) {
      int n = REL_VAR_LEN;
      float mean = 0.0f; for (int i = 0; i < n; i++) mean += relVarBuf[i]; mean /= (float)n;
      float var  = 0.0f; for (int i = 0; i < n; i++) { float d = relVarBuf[i] - mean; var += d * d; }
      float stdv = sqrtf(var / (float)n);

      if (stdv <= REL_STD_THRESH && isfinite(pFilt)) {
        p0 = (1.0f - REZERO_ALPHA) * p0 + REZERO_ALPHA * pFilt;
        tStillSince = now;
      }
    }
  }


   // Button handling:
  // WARNING_STAGE: button cancels false alarm before MQTT alert is sent.
  // ALARM_SENT: button is disabled and ignored.
  // REMINDER_MODE: button confirms user acknowledgement and returns to normal.
  if (fallState == WARNING_STAGE && buttonPressed) {
    cancelFallProcess();
    delay(250);
    return;
  }

  if (fallState == ALARM_SENT && buttonPressed) {
    Serial.println("Watch button pressed during ALARM_SENT, but it is disabled until website reset command.");
    delay(250);
  }

  if (fallState == REMINDER_MODE && buttonPressed) {
    finishReminderAndReturnNormal();
    delay(250);
    return;
  }

// ---- Fall Detection: speed -> sudden stop, then TinyML, then barometer ----
// Trigger only when the accelerometer first sees fast movement/impact and then confirms a sudden stop.
// This makes normal shakes, arm swings, and quick non-fall movements much less likely to trigger.
if (fallState == NORMAL && (now - tLastImpact > IMPACT_COOLDOWN_MS)) {

  if (g_speedStopRecent && mlFallNow) {
    lastDetectionWasML = true;

    if (barometerConfirmsFall(bmpOk, pBaselineReady, pressureHpa, altRelSmooth,
                              mlFallScore, aMag, gMag)) {
      tLastImpact = now;
      tLastSpeedStop = 0;  // consume the latch so it cannot retrigger immediately
      startWarningStage();
    } else {
      tLastImpact = now;
      tLastSpeedStop = 0;  // consume failed candidate too
    }
  }
}


// Stage handling
if (fallState == WARNING_STAGE) {
  ledBlinkTick(now);
  tripleBeepTick(now, WARNING_BEEP_PERIOD_MS);

  if (now - tFallStage >= WARNING_MS) {
    if (bmpOk) {
      sendFinalFallAlert(pressureHpa, altitudeAbsM,
                         ax, ay, az,
                         gx, gy, gz,
                         mlFallScore);
    } else {
      sendFinalFallAlert(NAN, NAN,
                         ax, ay, az,
                         gx, gy, gz,
                         mlFallScore);
    }
  }
} else if (fallState == ALARM_SENT && alarmActive) {
  ledBlinkTick(now);
  tripleBeepTick(now, WARNING_BEEP_PERIOD_MS);
} else if (fallState == REMINDER_MODE) {
  ledBlinkTick(now);
  tripleBeepTick(now, REMINDER_PERIOD_MS);
}


if (fallState == NORMAL && !alarmActive) {
  digitalWrite(PIN_BUZZER, LOW);
  digitalWrite(PIN_LED, LOW);
}


  // Store for alerts
  g_lastAltRel = altRel;
  g_lastAltRelSmooth = altRelSmooth;


  // Telemetry feature windows (continuous)
  featureUpdateWindows(aMag, isfinite(altRelSmooth) ? altRelSmooth : 0.0f);

FeaturePacket f = makeFeature(now,
                              ax, ay, az,
                              gx, gy, gz,
                              aMag, pressureHpa,
                              isfinite(altRel) ? altRel : NAN,
                              isfinite(altRelSmooth) ? altRelSmooth : NAN,
                              isStill, fallState, alarmActive, buzzerActive,
                              mlFallScore);

if (lastCsvMs == 0 || now - lastCsvMs >= CSV_LOG_INTERVAL_MS) {
  lastCsvMs = now;
  printFeaturesCSV(f);
}


  // Emit graph telemetry only after a real fall_detected MQTT alert has been sent.
  // No telemetry is sent during NORMAL or WARNING_STAGE.
  bool shouldSendGraphTelemetry =
    fallMqttSent &&
    (fallState == ALARM_SENT || fallState == REMINDER_MODE);

  if (shouldSendGraphTelemetry &&
      (lastFeatureMs == 0 || now - lastFeatureMs >= GRAPH_TELEMETRY_INTERVAL_MS)) {
    lastFeatureMs = now;

    if (mqttClient.connected()) {
      publishFeaturesMQTT(f);
    }
  }


  // Status prints (1 Hz)
  if (tLastPrint == 0 || now - tLastPrint >= 3000) {
    tLastPrint = now;


    Serial.println("========== SENSOR READINGS ==========");
    Serial.println("[MPU6050]");
    Serial.print("Acc X: "); Serial.println(ax);
    Serial.print("Acc Y: "); Serial.println(ay);
    Serial.print("Acc Z: "); Serial.println(az);
    Serial.print("Gyro X: "); Serial.println(gx);
    Serial.print("Gyro Y: "); Serial.println(gy);
    Serial.print("Gyro Z: "); Serial.println(gz);
    Serial.print("Temp: ");  Serial.print(temp.temperature); Serial.println(" C");
    Serial.print("AccMag: "); Serial.println(aMag);
    Serial.print("DynAccel |aMag-9.81|: "); Serial.println(g_lastDynAccel);
    Serial.print("aMag sample delta: "); Serial.println(g_lastAMagDelta);
    Serial.print("Speed-stop gate: "); Serial.println(g_speedStopRecent ? "RECENT" : "not recent");
    Serial.print("INT Pin: "); Serial.println(digitalRead(PIN_MPU_INT));


    Serial.println("[BMP388]");
    if (bmpOk) {
      Serial.print("BMP Temp: "); Serial.print(bmp.temperature); Serial.println(" C");
      Serial.print("Pressure: "); Serial.print(pressureHpa, 2); Serial.println(" hPa");
      Serial.print("Alt_abs: ");
      if (!isfinite(altitudeAbsM)) Serial.println("N/A"); else { Serial.print(altitudeAbsM, 2); Serial.println(" m"); }


      if (!pBaselineReady) {
        if (now - tBmpInit < BMP_WARMUP_MS) {
          unsigned long remain = (BMP_WARMUP_MS - (now - tBmpInit)) / 1000;
          Serial.print("Baseline: warming... ~"); Serial.print(remain); Serial.println(" s");
        } else {
          Serial.print("Baseline: collecting "); Serial.print(p0Count);
          Serial.print("/"); Serial.print(BASELINE_SAMPLES); Serial.println(" samples...");
        }
      } else {
        float disp = altRelSmooth;
        if (USE_DEADBAND && isfinite(disp) && fabsf(disp) < 0.05f) disp = 0.0f;
        Serial.print("Alt_rel: ");
        if (!isfinite(altRel)) Serial.println("N/A"); else { Serial.print(altRel, 3); Serial.println(" m"); }
        Serial.print("Alt_rel_smooth: ");
        if (!isfinite(altRelSmooth)) Serial.println("N/A"); else { Serial.print(disp, 3); Serial.println(" m"); }
      }
    } else {
      Serial.println("BMP read failed");
    }


    Serial.println("[ML INFERENCE]");
    Serial.print("Fall score: ");
    if (mlFallScore < 0) Serial.println("(warming up)");
    else { Serial.println(mlFallScore, 4); }
    Serial.print("Threshold: "); Serial.println(EI_FALL_THRESHOLD);
    Serial.print("Last detection source: "); Serial.println(lastDetectionWasML ? "ML" : "threshold");


    Serial.println("[NETWORK]");
    Serial.print("WiFi: "); Serial.println(WiFi.status() == WL_CONNECTED ? "OK" : "DISCONNECTED");
    Serial.print("MQTT: "); Serial.println(mqttClient.connected() ? "OK" : "DISCONNECTED");


    Serial.println("[SYSTEM]");
    Serial.print("State: ");
    switch (fallState) {
      case NORMAL: Serial.println("NORMAL"); break;
      case WARNING_STAGE: Serial.println("WARNING_STAGE"); break;
      case ALARM_SENT: Serial.println("ALARM_SENT"); break;
      case REMINDER_MODE: Serial.println("REMINDER_MODE"); break;
    }
    Serial.print("Alarm: ");  Serial.println(alarmActive ? "ON" : "OFF");
    Serial.print("Buzzer: "); Serial.println(buzzerActive ? "ON" : "OFF");
    Serial.print("Button: "); Serial.println(buttonPressed ? "PRESSED" : "NOT PRESSED");
    Serial.println("====================================\n");
  }


  // Cooperative scheduling
  yield();
  delay(SENSOR_SAMPLE_INTERVAL_MS);
}