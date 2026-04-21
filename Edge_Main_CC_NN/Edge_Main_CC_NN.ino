/*
 * ============================================================================
 * Activity Context Monitor — COEN 4790 IoT & TinyML
 * ============================================================================
 * Authors : Giancarlo Passanante, Peter Giannetos, Danny Ruffolo
 * Board   : Arduino Nano 33 BLE
 * Sensors : LSM9DS1 (onboard IMU), MAX30102 (PPG heart-rate)
 * Display : 0.91" SSD1306 OLED (128x32, I2C)
 *
 * Modes (set via #define below):
 *   DATA_COLLECTION  – streams labeled feature vectors over Serial as CSV
 *   INFERENCE         – runs the TFLite model and displays results on OLED
 *
 * Required Arduino Libraries (install via Library Manager):
 *   - Arduino_LSM9DS1
 *   - SparkFun MAX3010x Pulse and Proximity Sensor Library
 *   - Adafruit SSD1306
 *   - Adafruit GFX Library
 *   - Arduino_TensorFlowLite  (inference mode only)
 * ============================================================================
 */

// ========================== MODE SELECT ======================================
// Uncomment ONE of the following lines:
#define MODE_DATA_COLLECTION
// #define MODE_INFERENCE
// =============================================================================

#include <Wire.h>
#include <Arduino_LSM9DS1.h>
#include "MAX30105.h"
#include "heartRate.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#ifdef MODE_INFERENCE
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"   // TFLite model exported as C header
#endif

// ========================== OLED CONFIG ======================================
#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT  32
#define OLED_RESET     -1
#define OLED_ADDR      0x3C
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// ========================== MAX30102 CONFIG ===================================
MAX30105 ppgSensor;

// ========================== CONSTANTS ========================================
#define NUM_CLASSES         3
#define FEATURE_DIM         8     // number of features per inference window
#define ACCEL_WINDOW_SIZE  50     // ~0.5s at 100 Hz
#define HR_BUFFER_SIZE      4     // rolling BPM average
#define SAMPLE_INTERVAL_MS 10     // 100 Hz target for accel sampling
#define INFERENCE_PERIOD_MS 2000  // classify every 2 seconds

// Class labels
const char* CLASS_LABELS[NUM_CLASSES] = {"REST", "WALK", "EXERCISE"};

// ========================== DATA-COLLECTION LABEL ============================
#ifdef MODE_DATA_COLLECTION
// Change this label each time you record a new activity class.
// 0 = REST, 1 = WALK, 2 = EXERCISE
const int CURRENT_LABEL = 0;
#endif

// ========================== GLOBAL STATE =====================================
// Acceleration ring buffer
float accelMagBuf[ACCEL_WINDOW_SIZE];
int   accelIdx = 0;
bool  accelBufFull = false;

// Heart-rate
float beatsPerMinute = 0.0;
int   beatAvg        = 0;
float bpmHistory[HR_BUFFER_SIZE];
int   bpmIdx = 0;
bool  bpmBufFull = false;
long  lastBeat = 0;

// Timing
unsigned long lastSampleTime    = 0;
unsigned long lastInferenceTime = 0;

// ========================== TFLITE GLOBALS (inference only) ===================
#ifdef MODE_INFERENCE
constexpr int kTensorArenaSize = 4 * 1024;
alignas(16) uint8_t tensorArena[kTensorArenaSize];

tflite::AllOpsResolver resolver;
const tflite::Model*   model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor  = nullptr;
TfLiteTensor* outputTensor = nullptr;

// Majority-vote buffer (last N predictions)
#define VOTE_WINDOW 5
int voteBuffer[VOTE_WINDOW];
int voteIdx = 0;
bool voteFull = false;

// Confidence threshold — reject low-confidence predictions
#define CONFIDENCE_THRESHOLD 0.55f
#endif

// =============================================================================
//  SETUP
// =============================================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  // ---- OLED ----
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    Serial.println(F("ERROR: SSD1306 OLED not found"));
  }
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.println(F("Initializing..."));
  display.display();

  // ---- IMU ----
  if (!IMU.begin()) {
    Serial.println(F("ERROR: LSM9DS1 IMU init failed"));
    while (1);
  }
  Serial.print(F("Accel sample rate = "));
  Serial.print(IMU.accelerationSampleRate());
  Serial.println(F(" Hz"));

  // ---- MAX30102 ----
  if (!ppgSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println(F("ERROR: MAX30102 not found — check wiring"));
    while (1);
  }
  ppgSensor.setup();                        // default settings
  ppgSensor.setPulseAmplitudeRed(0x0A);     // low power for presence
  ppgSensor.setPulseAmplitudeGreen(0);      // unused LED off

  // ---- TFLite model (inference mode) ----
#ifdef MODE_INFERENCE
  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println(F("ERROR: TFLite model schema mismatch"));
    while (1);
  }
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensorArena, kTensorArenaSize);
  interpreter = &static_interpreter;
  interpreter->AllocateTensors();
  inputTensor  = interpreter->input(0);
  outputTensor = interpreter->output(0);

  memset(voteBuffer, 0, sizeof(voteBuffer));
  Serial.println(F("TFLite model loaded — inference ready"));
#endif

#ifdef MODE_DATA_COLLECTION
  // CSV header
  Serial.println(F("accel_mean,accel_std,accel_max,accel_min,jerk_mean,bpm,bpm_delta,signal_quality,label"));
#endif

  // Init buffers
  memset(accelMagBuf, 0, sizeof(accelMagBuf));
  memset(bpmHistory,  0, sizeof(bpmHistory));

  display.clearDisplay();
  display.setCursor(0, 0);
  display.println(F("Ready"));
  display.display();
}

// =============================================================================
//  SENSOR HELPERS
// =============================================================================

/* Compute acceleration magnitude from 3-axis reading (in g). */
float accelMagnitude(float ax, float ay, float az) {
  return sqrt(ax * ax + ay * ay + az * az);
}

/* Update heart-rate estimate using SparkFun checkForBeat(). */
void updateHeartRate() {
  long irValue = ppgSensor.getIR();

  if (checkForBeat(irValue)) {
    long delta = millis() - lastBeat;
    lastBeat = millis();
    beatsPerMinute = 60.0 / (delta / 1000.0);

    if (beatsPerMinute > 20 && beatsPerMinute < 255) {
      bpmHistory[bpmIdx] = beatsPerMinute;
      bpmIdx = (bpmIdx + 1) % HR_BUFFER_SIZE;
      if (bpmIdx == 0) bpmBufFull = true;
    }
  }

  // Compute rolling average BPM
  int count = bpmBufFull ? HR_BUFFER_SIZE : bpmIdx;
  if (count > 0) {
    float sum = 0;
    for (int i = 0; i < count; i++) sum += bpmHistory[i];
    beatAvg = (int)(sum / count);
  }
}

/* Return a simple signal-quality proxy (0.0–1.0) based on IR amplitude. */
float signalQuality() {
  long ir = ppgSensor.getIR();
  // If IR > 50000, finger is likely on sensor → good quality
  if (ir > 100000) return 1.0;
  if (ir > 50000)  return 0.7;
  if (ir > 10000)  return 0.3;
  return 0.0;
}

// =============================================================================
//  FEATURE EXTRACTION
// =============================================================================

/*
 * Extracts an 8-element feature vector from the current sensor window:
 *   [0] accel_mean      – mean acceleration magnitude (g)
 *   [1] accel_std       – standard deviation of accel magnitude
 *   [2] accel_max       – max accel magnitude in window
 *   [3] accel_min       – min accel magnitude in window
 *   [4] jerk_mean       – mean |Δaccel| between consecutive samples
 *   [5] bpm             – estimated heart rate (BPM)
 *   [6] bpm_delta       – change in BPM over the last two windows
 *   [7] signal_quality  – PPG signal quality proxy (0–1)
 */
void extractFeatures(float* features) {
  int n = accelBufFull ? ACCEL_WINDOW_SIZE : accelIdx;
  if (n < 2) {
    memset(features, 0, sizeof(float) * FEATURE_DIM);
    return;
  }

  // Mean
  float sum = 0;
  for (int i = 0; i < n; i++) sum += accelMagBuf[i];
  float mean = sum / n;
  features[0] = mean;

  // Std dev, min, max
  float sqSum = 0;
  float minVal = accelMagBuf[0], maxVal = accelMagBuf[0];
  for (int i = 0; i < n; i++) {
    float diff = accelMagBuf[i] - mean;
    sqSum += diff * diff;
    if (accelMagBuf[i] < minVal) minVal = accelMagBuf[i];
    if (accelMagBuf[i] > maxVal) maxVal = accelMagBuf[i];
  }
  features[1] = sqrt(sqSum / n);
  features[2] = maxVal;
  features[3] = minVal;

  // Mean jerk
  float jerkSum = 0;
  for (int i = 1; i < n; i++) {
    jerkSum += fabs(accelMagBuf[i] - accelMagBuf[i - 1]);
  }
  features[4] = jerkSum / (n - 1);

  // Heart rate features
  static float prevBPM = 0;
  features[5] = (float)beatAvg;
  features[6] = (float)beatAvg - prevBPM;
  prevBPM = (float)beatAvg;

  features[7] = signalQuality();
}

// =============================================================================
//  INFERENCE HELPERS
// =============================================================================

#ifdef MODE_INFERENCE
int majorityVote() {
  int counts[NUM_CLASSES] = {0};
  int total = voteFull ? VOTE_WINDOW : voteIdx;
  for (int i = 0; i < total; i++) {
    counts[voteBuffer[i]]++;
  }
  int best = 0;
  for (int c = 1; c < NUM_CLASSES; c++) {
    if (counts[c] > counts[best]) best = c;
  }
  return best;
}
#endif

// =============================================================================
//  OLED DISPLAY
// =============================================================================

void updateDisplay(const char* state, int bpm) {
  display.clearDisplay();
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.print(F("State: "));
  display.println(state);

  display.setCursor(0, 12);
  display.print(F("HR: "));
  display.print(bpm);
  display.println(F(" BPM"));

  // Orientation from accel (tilt indicator)
  float ax, ay, az;
  if (IMU.accelerationAvailable()) {
    IMU.readAcceleration(ax, ay, az);
  }
  display.setCursor(0, 24);
  if (fabs(az) > 0.8) display.println(F("Flat"));
  else if (ay > 0.5)  display.println(F("Tilt L"));
  else if (ay < -0.5) display.println(F("Tilt R"));
  else                 display.println(F("Angled"));

  display.display();
}

// =============================================================================
//  MAIN LOOP
// =============================================================================

void loop() {
  unsigned long now = millis();

  // ---- Continuous HR sampling (call as fast as possible) ----
  updateHeartRate();

  // ---- Accelerometer sampling at ~100 Hz ----
  if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
    lastSampleTime = now;
    float ax, ay, az;
    if (IMU.accelerationAvailable()) {
      IMU.readAcceleration(ax, ay, az);
      accelMagBuf[accelIdx] = accelMagnitude(ax, ay, az);
      accelIdx = (accelIdx + 1) % ACCEL_WINDOW_SIZE;
      if (accelIdx == 0) accelBufFull = true;
    }
  }

  // ---- Inference / data logging every INFERENCE_PERIOD_MS ----
  if (now - lastInferenceTime >= INFERENCE_PERIOD_MS) {
    lastInferenceTime = now;

    float features[FEATURE_DIM];
    extractFeatures(features);

    // ---------- DATA COLLECTION MODE ----------
#ifdef MODE_DATA_COLLECTION
    // Print CSV row: features + label
    for (int i = 0; i < FEATURE_DIM; i++) {
      Serial.print(features[i], 4);
      Serial.print(",");
    }
    Serial.println(CURRENT_LABEL);

    // Show on OLED
    const char* labelStr = (CURRENT_LABEL < NUM_CLASSES)
                            ? CLASS_LABELS[CURRENT_LABEL] : "???";
    updateDisplay(labelStr, beatAvg);
#endif

    // ---------- INFERENCE MODE ----------
#ifdef MODE_INFERENCE
    // Load features into input tensor
    for (int i = 0; i < FEATURE_DIM; i++) {
      inputTensor->data.f[i] = features[i];
    }

    // Run inference
    TfLiteStatus invokeStatus = interpreter->Invoke();
    if (invokeStatus != kTfLiteOk) {
      Serial.println(F("ERROR: TFLite invoke failed"));
      return;
    }

    // Read output probabilities
    float maxProb = 0;
    int   predicted = 0;
    for (int c = 0; c < NUM_CLASSES; c++) {
      float p = outputTensor->data.f[c];
      Serial.print(CLASS_LABELS[c]);
      Serial.print(": ");
      Serial.print(p, 3);
      Serial.print("  ");
      if (p > maxProb) {
        maxProb = p;
        predicted = c;
      }
    }
    Serial.println();

    // Confidence thresholding
    if (maxProb < CONFIDENCE_THRESHOLD) {
      Serial.println(F("Low confidence — holding previous state"));
    } else {
      // Push to vote buffer
      voteBuffer[voteIdx] = predicted;
      voteIdx = (voteIdx + 1) % VOTE_WINDOW;
      if (voteIdx == 0) voteFull = true;
    }

    // Majority vote for stable output
    int stableClass = majorityVote();
    Serial.print(F("Stable class: "));
    Serial.println(CLASS_LABELS[stableClass]);

    updateDisplay(CLASS_LABELS[stableClass], beatAvg);
#endif
  }
}
