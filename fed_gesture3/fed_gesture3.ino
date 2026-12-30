/*
  Federated gesture learning on THREE Arduino Nano 33 BLE Sense (Rev1) boards

  Board A (BOARD_ID 0) = COORDINATOR  collects gesture_A, connects to B and C, averages
  Board B (BOARD_ID 1) = participant  collects gesture_B
  Board C (BOARD_ID 2) = participant  collects gesture_C

  Upload the SAME sketch to all three boards; only change BOARD_ID below.
  (NUM_BOARDS can be set to 2, 3 or 4 - it must be the same on every board.)

  WIRING (every board): push button between D2 and GND. Typing "go" does the same.
  SERIAL: 115200 baud, line ending "Newline".

  COMMANDS
    collect        (all) record TRAIN_EXAMPLES + TEST_EXAMPLES of this board's gesture
    fedtrain [N]   (A)   connect to the participants and run N rounds (default DEFAULT_ROUNDS)
    infer          (all) press button + move -> prediction with the shared global model
    stop / cancel / status / help

  ONE ROUND  (A keeps all participants connected for the whole run)
    1. A -> each participant, one by one:  GLOBAL weights (round r-1); each answers EVAL
    2. A -> each participant:              START_ROUND r      (all train in parallel)
    3. A trains on its own data:           sum = n_A * w_A
    4. A asks each participant in turn:    REQ_LOCAL r -> LOCAL weights, sum += n_k * w_k
    5. global_r = sum / (n_A + sum of n_k)
    A participant that fails in a round is skipped for that round (partial participation)
    and is reconnected at the start of the next round.

  RECORDING: after the button press, hold the board still for a moment (~0.2 s), then move.
  That rest period is the baseline that is subtracted (removes how the board is held and the
  sensor's own offsets). Each training recording also gets AUG_COPIES varied copies
  (size, speed, angle, noise) so the model sees more than one person's way of moving.

  PACKET (always 20 bytes)
    [0] type  [1] round  [2..3] seq  [4..19] payload
  BLOB transfer: BEGIN (kind, size, chunks, CRC32, n) -> CHUNKs (16 bytes) -> END.
  Receiver answers ACK, or NACK with a bitmap of missing chunks; only those are resent.
  Weights are sent as 16-bit floats (547 params -> 1094 bytes -> 69 chunks with 3 boards). All boards
  use exactly the same (16-bit rounded) global model.
*/

#include <ArduinoBLE.h>
#include <Arduino_LSM9DS1.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>
#include "drivers/FlashIAP.h"     // internal flash, for storing data and model

// =====================================================================
//              BOARD_ID  (the only line that differs per board)
// =====================================================================
#ifndef BOARD_ID
#define BOARD_ID 0            // 0 = A (coordinator), 1 = B, 2 = C
#endif

const bool    IS_COORD = (BOARD_ID == 0);
const uint8_t MY_LABEL = BOARD_ID;

// =====================================================================
//                               settings
// =====================================================================
const int   BUTTON_PIN       = 2;
const int   NUM_BOARDS       = 3;                          // 2..4, same value on every board
const int   NUM_CLASSES      = NUM_BOARDS;                 // one gesture per board
const int   NUM_PARTICIPANTS = NUM_BOARDS - 1;             // boards B, C
const char* CLASS_NAMES[4]   = {"gesture_A", "gesture_B", "gesture_C", "gesture_D"};
static_assert(NUM_BOARDS >= 2 && NUM_BOARDS <= 4, "NUM_BOARDS must be 2, 3 or 4");
static_assert(BOARD_ID >= 0 && BOARD_ID < NUM_BOARDS, "BOARD_ID must be between 0 and NUM_BOARDS - 1");
const int   TRAIN_EXAMPLES   = 20;
const int   TEST_EXAMPLES    = 20;

const int   NUM_SAMPLES      = 119;
const unsigned long MOTION_TIMEOUT_MS = 3000;
const float ACCEL_TRIGGER_G  = 0.30;
const float GYRO_TRIGGER_DPS = 80.0;

// robustness against different people and boards
const unsigned long SETTLE_MS = 150;    // ignore the shake from pressing the button
const int   PRE_SAMPLES       = 20;     // ~0.17 s of rest before the movement = baseline
const bool  SUBTRACT_BASELINE = true;   // remove grip angle + sensor offsets from recordings
const int   AUG_COPIES        = 4;      // extra varied copies per training recording (0 = off)
const float AUG_SCALE         = 0.20;   // size  x 0.8 .. 1.2
const float AUG_SPEED         = 0.20;   // speed x 0.8 .. 1.2
const float AUG_ROTATE_DEG    = 15.0;   // board held up to 15 degrees differently
const float AUG_NOISE_G       = 0.02;   // extra sensor noise
const float AUG_NOISE_DPS     = 2.0;
const int   MAX_TRAIN         = TRAIN_EXAMPLES * (1 + AUG_COPIES);   // feature rows per board
static_assert(MAX_TRAIN <= 255, "too many training rows for the protocol (uint8 counts)");

const int   HIDDEN           = 16;
const int   DEFAULT_ROUNDS   = 10;
const int   MAX_ROUNDS       = 250;
const int   LOCAL_EPOCHS     = 1;
const float LEARNING_RATE    = 0.05;
// regularization (only during local training; evaluation and inference use the full network)
constexpr float DROPOUT_RATE = 0.3f;     // fraction of hidden neurons switched off per example (0 = off)
constexpr float WEIGHT_DECAY = 0.0f;     // L2 penalty on the weights, e.g. 0.001 (0 = off)
static_assert(DROPOUT_RATE >= 0.0f && DROPOUT_RATE < 1.0f, "DROPOUT_RATE must be in [0, 1)");

const uint8_t PROTOCOL_VERSION = 4;
const unsigned long SCAN_TIMEOUT_MS      = 20000;   // finding all participants at the start
const unsigned long RECONNECT_TIMEOUT_MS = 4000;    // per round, for lost participants
const unsigned long REPLY_TIMEOUT_MS     = 3000;    // max silence while waiting for a board
const int   BLOB_RETRIES     = 5;
const int   REQUEST_RETRIES  = 3;
const int   MAX_RECONNECT_FAILS = 3;                    // then a lost board is dropped

const char* SERVICE_UUID = "6e4a0001-5f2b-4c3e-9d1a-8b7c6d5e4f30";
const char* A_TO_B_UUID  = "6e4a0002-5f2b-4c3e-9d1a-8b7c6d5e4f30";   // write (with response)
const char* B_TO_A_UUID  = "6e4a0003-5f2b-4c3e-9d1a-8b7c6d5e4f30";   // indicate

// =====================================================================
//                         sizes and constants
// =====================================================================
const int NUM_AXES       = 6;
const int FEATS_PER_AXIS = 5;
const int NUM_FEATURES   = NUM_AXES * FEATS_PER_AXIS;                       // 30
const int NUM_PARAMS     = HIDDEN * NUM_FEATURES + HIDDEN + NUM_CLASSES * HIDDEN + NUM_CLASSES;  // 547 with 3 boards

const int PKT_SIZE    = 20;
const int PKT_PAYLOAD = 16;
const int PKT_HDR     = 4;

const uint8_t PKT_HELLO       = 0x01;
const uint8_t PKT_REQ_STATS   = 0x02;
const uint8_t PKT_START_ROUND = 0x03;
const uint8_t PKT_EVAL        = 0x04;
const uint8_t PKT_DONE        = 0x05;
const uint8_t PKT_REQ_LOCAL   = 0x06;
const uint8_t PKT_BLOB_BEGIN  = 0x10;
const uint8_t PKT_BLOB_CHUNK  = 0x11;
const uint8_t PKT_BLOB_END    = 0x12;
const uint8_t PKT_ACK         = 0x20;
const uint8_t PKT_NACK        = 0x21;

const uint8_t BLOB_STATS  = 1;   // participant -> A: count, sum[30], sumSq[30]   (float32)
const uint8_t BLOB_NORM   = 2;   // A -> participant: mean[30], std[30]           (float32)
const uint8_t BLOB_LOCAL  = 3;   // participant -> A: local weights               (float16)
const uint8_t BLOB_GLOBAL = 4;   // A -> participant: averaged weights            (float16)

const int STATS_FLOATS   = 1 + 2 * NUM_FEATURES;
const int NORM_FLOATS    = 2 * NUM_FEATURES;
const int WEIGHT_BYTES   = NUM_PARAMS * 2;                                   // 1094 with 3 boards
const int MAX_BLOB_BYTES = WEIGHT_BYTES > STATS_FLOATS * 4 ? WEIGHT_BYTES : STATS_FLOATS * 4;
const int MAX_CHUNKS     = (MAX_BLOB_BYTES + PKT_PAYLOAD - 1) / PKT_PAYLOAD; // 69 with 3 boards
const int BITMAP_BYTES   = (MAX_CHUNKS + 7) / 8;                             // 9
static_assert(BITMAP_BYTES <= PKT_PAYLOAD - 2, "chunk bitmap must fit in one NACK packet");

// A: one link per participant. Participant: link 0 = the coordinator.
const int MAX_LINKS = NUM_PARTICIPANTS;

struct EvalResult {
  int   trainCorrect, trainN, testCorrect, testN;
  float lossSum;
};

struct BlobRx {                       // receiving side of a blob transfer
  uint8_t  buf[MAX_BLOB_BYTES];
  uint8_t  bitmap[BITMAP_BYTES];
  bool     active;
  uint8_t  kind, round;
  uint16_t len, chunks, n;
  uint32_t crc;
  bool     doneValid;                 // last completed blob (to re-ACK a repeated END)
  uint8_t  doneKind, doneRound;
  uint32_t doneCrc;
};

struct Link {
  // coordinator side
  BLEDevice dev;
  String    addr;
  bool      used;                     // slot belongs to a board (connected or not)
  bool      excluded;                 // wrong sketch / no data: not used in training
  int       boardId;                  // from HELLO (1..NUM_PARTICIPANTS), -1 = unknown
  int       reconnectFails;           // consecutive failed reconnects during training
  bool      helloArrived, statsArrived, evalArrived, localArrived, doneArrived;
  uint8_t   hello[PKT_PAYLOAD];
  float     stats[STATS_FLOATS];
  EvalResult eval;
  int       expectedEvalRound, expectedLocalRound;
  // both sides
  unsigned long lastActivity;
  BlobRx    rx;
};

enum Mode { MODE_IDLE, MODE_INFERENCE };

// =====================================================================
//                                 data
// =====================================================================
float window_[NUM_SAMPLES][NUM_AXES];
float augWin_[NUM_SAMPLES][NUM_AXES];
float trainF[MAX_TRAIN][NUM_FEATURES];        // recordings + augmented copies
float testF[TEST_EXAMPLES][NUM_FEATURES];
float trainX[MAX_TRAIN][NUM_FEATURES];
float testX[TEST_EXAMPLES][NUM_FEATURES];
int   nTrain = 0, nTest = 0;
bool  dataReady = false;

float featMean[NUM_FEATURES], featStd[NUM_FEATURES];
bool  normReady = false;

// model: [W1 (HIDDEN x NUM_FEATURES) | b1 | W2 (NUM_CLASSES x HIDDEN) | b2]
float model[NUM_PARAMS];          // working copy (training / inference)
float global_[NUM_PARAMS];        // last agreed global model (16-bit rounded)
float localModel[NUM_PARAMS];     // participant: result of local training
float fedSum[NUM_PARAMS];         // coordinator: running weighted sum
float fedN = 0;
float* const W1 = model;
float* const b1 = model + HIDDEN * NUM_FEATURES;
float* const W2 = b1 + HIDDEN;
float* const b2 = W2 + NUM_CLASSES * HIDDEN;
uint8_t weightBuf[WEIGHT_BYTES];  // float16 packing buffer
bool  modelReady = false;
int   globalRound = -1;           // participant: round of the adopted global model
int   localRound = -1;            // participant: round localModel was trained for

Mode mode = MODE_IDLE;

// evaluation: confusion matrix of live predictions ("truth a/b/c", then infer)
int confusion[NUM_CLASSES][NUM_CLASSES];   // [true gesture][predicted gesture]
int truthLabel = -1;                       // gesture the person is about to do, -1 = not set

// =====================================================================
//                                  BLE
// =====================================================================
BLEService        fedService(SERVICE_UUID);
BLECharacteristic aToBChar(A_TO_B_UUID, BLEWrite, PKT_SIZE);      // participants
BLECharacteristic bToAChar(B_TO_A_UUID, BLEIndicate, PKT_SIZE);   // participants
Link links[MAX_LINKS];

const int QUEUE_LEN = 32;
uint8_t rxQueue[QUEUE_LEN][PKT_SIZE];
uint8_t rxQueueLink[QUEUE_LEN];
int qHead = 0, qCount = 0;
unsigned long droppedPackets = 0;

// blob sender state
bool     sendingBlob = false, ackArrived = false, ackOk = false, peerInterrupted = false;
bool     nackRestart = false;
uint8_t  nackMissing[BITMAP_BYTES];
int      txLink = 0;
uint8_t  txKind = 0, txRound = 0;
uint32_t txCrc = 0;

// participant: work requested by the coordinator
bool    pendingStats = false, pendingRound = false, pendingReqLocal = false;
uint8_t pendingRoundNum = 0, pendingReqRound = 0, pendingEpochs = 1;
float   pendingLr = 0.05;
bool    pendingSaveModel = false;   // participant: save the model once the coordinator has left

// =====================================================================
//                         small helpers
// =====================================================================
void put16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
uint16_t get16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (v >> (8 * i)) & 0xFF; }
uint32_t get32(const uint8_t* p) { uint32_t v = 0; for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i); return v; }
void putFloat(uint8_t* p, float f) { memcpy(p, &f, 4); }
float getFloat(const uint8_t* p) { float f; memcpy(&f, p, 4); return f; }

uint32_t crc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFF;
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320 & (0 - (crc & 1)));
  }
  return ~crc;
}

// IEEE 754 half precision, round to nearest even
uint16_t floatToHalf(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t  e = (int32_t)((x >> 23) & 0xFF);
  uint32_t mant = x & 0x7FFFFF;
  if (e == 0xFF) return sign | 0x7C00 | (mant ? 0x200 : 0);       // inf / NaN
  int32_t he = e - 127 + 15;
  if (he >= 31) return sign | 0x7C00;                               // too large -> inf
  if (he <= 0) {                                                    // subnormal / zero
    if (he < -10) return sign;
    mant |= 0x800000;
    int shift = 14 - he;
    uint32_t h = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (h & 1))) h++;
    return sign | h;
  }
  uint32_t h = sign | ((uint32_t)he << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFF;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;             // carry into exponent is correct
  return (uint16_t)h;
}

float halfToFloat(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  int32_t  e = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF, x;
  if (e == 0) {
    if (mant == 0) x = sign;
    else {                                                          // subnormal -> normalize
      e = -14;
      while (!(mant & 0x400)) { mant <<= 1; e--; }
      mant &= 0x3FF;
      x = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (e == 31) {
    x = sign | 0x7F800000 | (mant << 13);
  } else {
    x = sign | ((uint32_t)(e - 15 + 127) << 23) | (mant << 13);
  }
  float f; memcpy(&f, &x, 4);
  return f;
}

void packWeights(const float* w, uint8_t* out) {
  for (int i = 0; i < NUM_PARAMS; i++) put16(out + 2 * i, floatToHalf(w[i]));
}
void unpackWeights(const uint8_t* in, float* w) {
  for (int i = 0; i < NUM_PARAMS; i++) w[i] = halfToFloat(get16(in + 2 * i));
}
void roundToHalf(float* w) {
  for (int i = 0; i < NUM_PARAMS; i++) w[i] = halfToFloat(floatToHalf(w[i]));
}

void buildPacket(uint8_t* p, uint8_t type, uint8_t round, uint16_t seq) {
  memset(p, 0, PKT_SIZE);
  p[0] = type; p[1] = round; put16(p + 2, seq);
}

char boardLetter(int id) { return (id >= 0 && id < NUM_CLASSES) ? (char)('A' + id) : '?'; }

// RGB LED is active LOW. Blue = connected, green = model ready.
void setRgb(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

// =====================================================================
//                         transport (BLE)
// =====================================================================
void enqueuePacket(int link, const uint8_t* data, int len) {
  if (data == NULL || len <= 0 || link < 0) return;
  if (qCount >= QUEUE_LEN) { droppedPackets++; return; }
  int idx = (qHead + qCount) % QUEUE_LEN;
  memset(rxQueue[idx], 0, PKT_SIZE);
  memcpy(rxQueue[idx], data, len > PKT_SIZE ? PKT_SIZE : len);
  rxQueueLink[idx] = link;
  qCount++;
}

int linkOfDevice(BLEDevice& device) {
  String a = device.address();
  for (int k = 0; k < MAX_LINKS; k++) if (links[k].used && links[k].addr == a) return k;
  return -1;
}

// called inside BLE.poll(): only queue the packet
void onPeerPacket(BLEDevice device, BLECharacteristic characteristic) {
  int link = IS_COORD ? linkOfDevice(device) : 0;
  enqueuePacket(link, characteristic.value(), characteristic.valueLength());
}

bool linkUp(int k) {
  if (!IS_COORD) return BLE.connected();
  return links[k].used && links[k].dev && links[k].dev.connected();
}

bool sendPacketTo(int k, const uint8_t* p) {
  if (IS_COORD) {
    if (!linkUp(k)) return false;
    BLECharacteristic c = links[k].dev.characteristic(A_TO_B_UUID);
    return c && c.writeValue(p, PKT_SIZE, true) > 0;      // acknowledged write
  }
  if (!BLE.connected() || !bToAChar.subscribed()) return false;
  return bToAChar.writeValue(p, PKT_SIZE) > 0;            // indication (acknowledged)
}

void resetLinkFlags(Link& L) {
  L.helloArrived = L.statsArrived = L.evalArrived = L.localArrived = L.doneArrived = false;
  L.expectedEvalRound = L.expectedLocalRound = -1;
  L.rx.active = false; L.rx.doneValid = false;
  L.lastActivity = millis();
}

// Coordinator: connect to one more participant. Reuses the slot of a board seen before.
// Returns the link index, or -1 if nothing was found within timeoutMs.
int connectOne(unsigned long timeoutMs) {
  BLE.scanForUuid(SERVICE_UUID);
  unsigned long start = millis();
  while (millis() - start < timeoutMs) {
    BLE.poll();
    BLEDevice d = BLE.available();
    if (!d) continue;
    String a = d.address();
    int slot = -1;
    for (int k = 0; k < MAX_LINKS; k++) if (links[k].used && links[k].addr == a) slot = k;
    if (slot >= 0 && (links[slot].excluded || linkUp(slot))) continue;
    if (slot < 0) for (int k = 0; k < MAX_LINKS; k++) if (!links[k].used) { slot = k; break; }
    if (slot < 0) continue;                                // all slots taken
    BLE.stopScan();
    if (d.connect() && d.discoverAttributes()) {
      BLECharacteristic toB = d.characteristic(A_TO_B_UUID);
      BLECharacteristic toA = d.characteristic(B_TO_A_UUID);
      if (toB && toA) {
        toA.setEventHandler(BLEUpdated, onPeerPacket);
        Link& L = links[slot];
        bool wasUsed = L.used;
        L.dev = d; L.addr = a; L.used = true;
        if (!wasUsed) { L.boardId = -1; L.excluded = false; }
        resetLinkFlags(L);
        if (toA.subscribe()) return slot;
        if (!wasUsed) L.used = false;
      }
    }
    d.disconnect();
    BLE.scanForUuid(SERVICE_UUID);
  }
  BLE.stopScan();
  return -1;
}

// =====================================================================
//                          packet handling
// =====================================================================
void sendAck(int k, uint8_t kind, uint8_t round, uint32_t crc) {
  uint8_t p[PKT_SIZE];
  buildPacket(p, PKT_ACK, round, 0);
  p[PKT_HDR] = kind;
  put32(p + PKT_HDR + 1, crc);
  sendPacketTo(k, p);
}

void sendNack(int k, uint8_t kind, uint8_t round, bool restart, const uint8_t* missing) {
  uint8_t p[PKT_SIZE];
  buildPacket(p, PKT_NACK, round, 0);
  p[PKT_HDR] = kind;
  p[PKT_HDR + 1] = restart ? 1 : 0;
  if (missing) memcpy(p + PKT_HDR + 2, missing, BITMAP_BYTES);
  sendPacketTo(k, p);
}

void sendSimple(int k, uint8_t type, uint8_t round) {
  uint8_t p[PKT_SIZE];
  buildPacket(p, type, round, 0);
  sendPacketTo(k, p);
}

void sendHello(int k) {
  uint8_t p[PKT_SIZE];
  buildPacket(p, PKT_HELLO, 0, 0);
  uint8_t* d = p + PKT_HDR;
  d[0] = PROTOCOL_VERSION; d[1] = NUM_FEATURES; d[2] = HIDDEN; d[3] = NUM_CLASSES;
  d[4] = MY_LABEL; d[5] = dataReady ? 1 : 0; d[6] = (uint8_t)nTrain; d[7] = (uint8_t)nTest;
  d[8] = normReady ? 1 : 0;
  sendPacketTo(k, p);
}

void sendEval(uint8_t round, const EvalResult& e) {
  uint8_t p[PKT_SIZE];
  buildPacket(p, PKT_EVAL, round, 0);
  uint8_t* d = p + PKT_HDR;
  d[0] = e.trainCorrect; d[1] = e.trainN; d[2] = e.testCorrect; d[3] = e.testN;
  putFloat(d + 4, e.lossSum);
  sendPacketTo(0, p);
}

int blobExpectedLen(uint8_t kind) {
  if (kind == BLOB_STATS) return STATS_FLOATS * 4;
  if (kind == BLOB_NORM)  return NORM_FLOATS * 4;
  if (kind == BLOB_LOCAL || kind == BLOB_GLOBAL) return WEIGHT_BYTES;
  return -1;
}

void standardizeAll();
EvalResult evaluateGlobal();

void onBlobReceived(int k, uint8_t kind, uint8_t round, uint16_t n) {
  Link& L = links[k];
  if (IS_COORD && kind == BLOB_STATS) {
    memcpy(L.stats, L.rx.buf, sizeof(L.stats));
    L.statsArrived = true;
  } else if (IS_COORD && kind == BLOB_LOCAL) {
    // add to the running weighted sum exactly once per board and round
    if (round == L.expectedLocalRound && !L.localArrived) {
      unpackWeights(L.rx.buf, localModel);
      for (int i = 0; i < NUM_PARAMS; i++) fedSum[i] += n * localModel[i];
      fedN += n;
      L.localArrived = true;
    }
  } else if (!IS_COORD && kind == BLOB_NORM) {
    memcpy(featMean, L.rx.buf, sizeof(featMean));
    memcpy(featStd, L.rx.buf + sizeof(featMean), sizeof(featStd));
    normReady = true;
    standardizeAll();
    Serial.println("Received shared feature normalization.");
  } else if (!IS_COORD && kind == BLOB_GLOBAL) {
    unpackWeights(L.rx.buf, global_);
    globalRound = round;
    localRound = -1;
    EvalResult e = evaluateGlobal();
    sendEval(round, e);
    Serial.print("Round "); Serial.print(round); Serial.print(": adopted global model, local test acc ");
    Serial.print(e.testCorrect); Serial.print("/"); Serial.println(e.testN);
  }
}

void handleBlobPacket(int k, const uint8_t* p) {
  BlobRx& R = links[k].rx;
  uint8_t type = p[0], round = p[1];
  const uint8_t* d = p + PKT_HDR;

  if (type == PKT_BLOB_BEGIN) {
    uint8_t kind = d[0];
    uint16_t len = get16(d + 1), chunks = get16(d + 3), n = get16(d + 9);
    uint32_t crc = get32(d + 5);
    if (R.active && kind == R.kind && round == R.round && len == R.len && crc == R.crc) return;  // keep progress
    R.kind = kind; R.round = round; R.len = len; R.chunks = chunks; R.crc = crc; R.n = n;
    R.active = len <= MAX_BLOB_BYTES && (int)len == blobExpectedLen(kind) &&
               chunks == (len + PKT_PAYLOAD - 1) / PKT_PAYLOAD;
    memset(R.bitmap, 0, sizeof(R.bitmap));
    if (!R.active) sendNack(k, kind, round, true, NULL);
  } else if (type == PKT_BLOB_CHUNK) {
    uint16_t seq = get16(p + 2);
    if (!R.active || round != R.round || seq >= R.chunks) return;
    int off = seq * PKT_PAYLOAD;
    int len = R.len - off < PKT_PAYLOAD ? R.len - off : PKT_PAYLOAD;
    memcpy(R.buf + off, d, len);
    R.bitmap[seq / 8] |= (1 << (seq % 8));
  } else if (type == PKT_BLOB_END) {
    uint8_t kind = d[0];
    uint32_t crc = get32(d + 1);
    if (R.active && kind == R.kind && round == R.round && crc == R.crc) {
      uint8_t missing[BITMAP_BYTES];
      memset(missing, 0, sizeof(missing));
      bool complete = true;
      for (int c = 0; c < R.chunks; c++)
        if (!(R.bitmap[c / 8] & (1 << (c % 8)))) { missing[c / 8] |= (1 << (c % 8)); complete = false; }
      if (!complete) { sendNack(k, kind, round, false, missing); return; }
      R.active = false;
      if (crc32(R.buf, R.len) != R.crc) { sendNack(k, kind, round, true, NULL); return; }
      R.doneValid = true; R.doneKind = kind; R.doneRound = round; R.doneCrc = crc;
      sendAck(k, kind, round, crc);              // ACK first, then process
      onBlobReceived(k, kind, round, R.n);
    } else if (R.doneValid && kind == R.doneKind && round == R.doneRound && crc == R.doneCrc) {
      sendAck(k, kind, round, crc);              // our ACK was lost: confirm again
    } else {
      sendNack(k, kind, round, true, NULL);      // never saw the BEGIN: start over
    }
  }
}

void processPacket(int k, const uint8_t* p) {
  Link& L = links[k];
  uint8_t type = p[0], round = p[1];
  const uint8_t* d = p + PKT_HDR;
  L.lastActivity = millis();

  // participant: a new request from A means A has moved on -> stop a running blob send
  if (!IS_COORD && sendingBlob &&
      (type == PKT_HELLO || type == PKT_REQ_STATS || type == PKT_START_ROUND ||
       type == PKT_REQ_LOCAL || type == PKT_DONE || type == PKT_BLOB_BEGIN)) {
    peerInterrupted = true;
  }

  switch (type) {
    case PKT_HELLO:
      memcpy(L.hello, d, PKT_PAYLOAD);
      L.helloArrived = true;
      if (!IS_COORD) {
        sendHello(0);
        Serial.println("Coordinator connected.");
        if (modelReady) {                         // a new training run starts: old model no longer final
          modelReady = false;
          if (mode == MODE_INFERENCE) { mode = MODE_IDLE; Serial.println("Inference stopped - new training started."); }
        }
      }
      break;
    case PKT_REQ_STATS:
      if (!IS_COORD) pendingStats = true;
      break;
    case PKT_START_ROUND:
      if (!IS_COORD) { pendingRound = true; pendingRoundNum = round; pendingEpochs = d[0]; pendingLr = getFloat(d + 1); }
      break;
    case PKT_REQ_LOCAL:
      if (!IS_COORD) { pendingReqLocal = true; pendingReqRound = round; pendingEpochs = d[0]; pendingLr = getFloat(d + 1); }
      break;
    case PKT_EVAL:
      if (IS_COORD && round == L.expectedEvalRound) {
        L.eval.trainCorrect = d[0]; L.eval.trainN = d[1];
        L.eval.testCorrect = d[2];  L.eval.testN = d[3];
        L.eval.lossSum = getFloat(d + 4);
        L.evalArrived = true;
      }
      break;
    case PKT_DONE:
      if (IS_COORD) { L.doneArrived = true; break; }
      sendPacketTo(0, p);                         // echo = confirmation for A
      if (!modelReady) {
        memcpy(model, global_, sizeof(model));
        modelReady = true;
        Serial.println("Federated training finished. Type 'infer' to test the global model.");
      }
      pendingSaveModel = true;
      break;
    case PKT_BLOB_BEGIN:
    case PKT_BLOB_CHUNK:
    case PKT_BLOB_END:
      handleBlobPacket(k, p);
      break;
    case PKT_ACK:
    case PKT_NACK:
      if (sendingBlob && k == txLink && d[0] == txKind && round == txRound) {
        if (type == PKT_ACK) {
          ackOk = get32(d + 1) == txCrc;
        } else {
          ackOk = false;
          nackRestart = d[1] != 0;
          memcpy(nackMissing, d + 2, BITMAP_BYTES);
        }
        ackArrived = true;
      }
      break;
  }
}

void processPackets() {
  while (qCount > 0) {
    uint8_t p[PKT_SIZE];
    memcpy(p, rxQueue[qHead], PKT_SIZE);
    int k = rxQueueLink[qHead];
    qHead = (qHead + 1) % QUEUE_LEN;
    qCount--;
    processPacket(k, p);
  }
}

// Poll until flag becomes true. Fails if link k drops or stays silent for timeoutMs.
bool waitFor(bool& flag, unsigned long timeoutMs, int k) {
  unsigned long start = millis();
  while (!flag) {
    BLE.poll();
    processPackets();
    if (flag) break;
    if (!linkUp(k)) return false;
    if (!IS_COORD && sendingBlob && peerInterrupted) return false;
    unsigned long last = links[k].lastActivity;
    unsigned long ref = (last - start < 0x80000000UL) ? last : start;   // the later one
    if (millis() - ref > timeoutMs) return false;
  }
  return true;
}

bool sendBlob(int k, uint8_t kind, uint8_t round, const void* data, uint16_t len, uint16_t nSamples) {
  const uint8_t* bytes = (const uint8_t*)data;
  uint16_t chunks = (len + PKT_PAYLOAD - 1) / PKT_PAYLOAD;
  uint32_t crc = crc32(bytes, len);
  uint8_t need[BITMAP_BYTES];
  uint8_t p[PKT_SIZE];
  bool sendBegin = true, ok = false;

  sendingBlob = true;
  txLink = k; txKind = kind; txRound = round; txCrc = crc;
  peerInterrupted = false;

  for (int attempt = 1; attempt <= BLOB_RETRIES; attempt++) {
    if (sendBegin) {
      memset(need, 0, sizeof(need));
      for (int c = 0; c < chunks; c++) need[c / 8] |= (1 << (c % 8));
      buildPacket(p, PKT_BLOB_BEGIN, round, 0);
      p[PKT_HDR] = kind; put16(p + PKT_HDR + 1, len); put16(p + PKT_HDR + 3, chunks);
      put32(p + PKT_HDR + 5, crc); put16(p + PKT_HDR + 9, nSamples);
      sendPacketTo(k, p);
    }
    ackArrived = false; ackOk = false;

    for (uint16_t c = 0; c < chunks && !peerInterrupted; c++) {
      if (!(need[c / 8] & (1 << (c % 8)))) continue;
      buildPacket(p, PKT_BLOB_CHUNK, round, c);
      int off = c * PKT_PAYLOAD;
      memcpy(p + PKT_HDR, bytes + off, len - off < PKT_PAYLOAD ? len - off : PKT_PAYLOAD);
      if (!sendPacketTo(k, p)) break;
      BLE.poll();
      processPackets();
    }
    if (!linkUp(k) || (!IS_COORD && peerInterrupted)) break;

    buildPacket(p, PKT_BLOB_END, round, 0);
    p[PKT_HDR] = kind; put32(p + PKT_HDR + 1, crc);
    sendPacketTo(k, p);

    if (!waitFor(ackArrived, REPLY_TIMEOUT_MS, k)) {
      if (!linkUp(k) || peerInterrupted) break;
      sendBegin = true;
    } else if (ackOk) {
      ok = true;
      break;
    } else if (nackRestart) {
      sendBegin = true;
    } else {
      sendBegin = false;                          // resend only the missing chunks
      memcpy(need, nackMissing, sizeof(need));
    }
  }
  sendingBlob = false;
  return ok;
}

// =====================================================================
//                       serial input / button
// =====================================================================
bool readLine(char* out, size_t outLen) {
  static char buf[32];
  static size_t len = 0;
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (len == 0) continue;
      buf[len] = '\0';
      for (size_t i = 0; i < len; i++) buf[i] = (char)tolower((unsigned char)buf[i]);
      strncpy(out, buf, outLen - 1);
      out[outLen - 1] = '\0';
      len = 0;
      return true;
    }
    if (len < sizeof(buf) - 1) buf[len++] = c;
  }
  return false;
}

bool buttonPressed() {
  static int lastRead = HIGH, stable = HIGH;
  static unsigned long lastChange = 0;
  int r = digitalRead(BUTTON_PIN);
  if (r != lastRead) { lastRead = r; lastChange = millis(); }
  if (millis() - lastChange > 30 && r != stable) {
    stable = r;
    if (stable == LOW) return true;
  }
  return false;
}

bool waitForTrigger() {
  char line[32];
  while (true) {
    BLE.poll();
    processPackets();
    if (buttonPressed()) return true;
    if (readLine(line, sizeof line)) {
      if (strcmp(line, "go") == 0) return true;
      if (strcmp(line, "cancel") == 0 || strcmp(line, "stop") == 0) return false;
      Serial.println("Recording: press the button (or type 'go'), or type 'cancel'.");
    }
  }
}

// =====================================================================
//                       recording + features
// =====================================================================
bool readImu(float* s) {          // s = aX aY aZ (g), gX gY gZ (deg/s)
  if (!(IMU.accelerationAvailable() && IMU.gyroscopeAvailable())) return false;
  IMU.readAcceleration(s[0], s[1], s[2]);
  IMU.readGyroscope(s[3], s[4], s[5]);
  return true;
}

// 1. Waits SETTLE_MS (pressing the button shakes the board), then averages PRE_SAMPLES
//    samples while the board is held still = the rest baseline (gravity in the current grip
//    + the gyroscope's own offset). The baseline is fixed from then on, so even slow
//    movements stand out from it.
// 2. Waits for a movement relative to that baseline, then records NUM_SAMPLES samples.
// 3. Subtracts the baseline, so grip and sensor offsets don't end up in the features.
bool captureGesture() {
  digitalWrite(LED_BUILTIN, HIGH); delay(80); digitalWrite(LED_BUILTIN, LOW);
  Serial.println("  Hold still a moment, then move...");
  float base[NUM_AXES], s[NUM_AXES];
  for (int a = 0; a < NUM_AXES; a++) base[a] = 0;

  unsigned long t0 = millis();
  while (millis() - t0 < SETTLE_MS) { BLE.poll(); readImu(s); }   // discard

  int count = 0;
  unsigned long start = millis();
  while (true) {
    BLE.poll();
    if (millis() - start > MOTION_TIMEOUT_MS) return false;
    if (!readImu(s)) continue;
    if (count < PRE_SAMPLES) {                    // still building the baseline
      for (int a = 0; a < NUM_AXES; a++) base[a] += s[a] / PRE_SAMPLES;
      count++;
      continue;
    }
    float da = 0, dg = 0;
    for (int a = 0; a < 3; a++) { float d = s[a] - base[a]; da += d * d; }
    for (int a = 3; a < 6; a++) { float d = s[a] - base[a]; dg += d * d; }
    if (sqrtf(da) > ACCEL_TRIGGER_G || sqrtf(dg) > GYRO_TRIGGER_DPS) break;
  }
  if (!SUBTRACT_BASELINE) for (int a = 0; a < NUM_AXES; a++) base[a] = 0;

  digitalWrite(LED_BUILTIN, HIGH);
  int n = 0;
  while (true) {                                  // the triggering sample is sample 0
    for (int a = 0; a < NUM_AXES; a++) window_[n][a] = s[a] - base[a];
    if (++n >= NUM_SAMPLES) break;
    while (!readImu(s)) BLE.poll();
  }
  digitalWrite(LED_BUILTIN, LOW);
  return true;
}

// Per axis: mean, standard deviation, min, max, mean absolute change.
// w = NUM_SAMPLES x NUM_AXES values; gyro is divided by 100 to get similar ranges.
void extractFeatures(const float* w, float* out) {
  for (int a = 0; a < NUM_AXES; a++) {
    float scale = (a >= 3) ? 0.01f : 1.0f;
    float sum = 0, sumSq = 0, mn = 1e9f, mx = -1e9f, diff = 0, prev = 0;
    for (int i = 0; i < NUM_SAMPLES; i++) {
      float v = w[i * NUM_AXES + a] * scale;
      sum += v; sumSq += v * v;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      if (i > 0) diff += fabsf(v - prev);
      prev = v;
    }
    float mean = sum / NUM_SAMPLES;
    float var  = sumSq / NUM_SAMPLES - mean * mean;
    float* f = out + a * FEATS_PER_AXIS;
    f[0] = mean;
    f[1] = sqrtf(var > 0 ? var : 0);
    f[2] = mn;
    f[3] = mx;
    f[4] = diff / (NUM_SAMPLES - 1);
  }
}

float randUniform(float limit);

// Makes a slightly different version of a recording, as if someone else had done it:
// bigger/smaller, faster/slower, board held at a slightly different angle, a bit of noise.
void augmentWindow(const float* src, float* dst) {
  float scale = 1.0f + randUniform(AUG_SCALE);
  float speed = 1.0f + randUniform(AUG_SPEED);

  // random rotation (Rodrigues): random axis, angle up to AUG_ROTATE_DEG
  float k[3] = {randUniform(1), randUniform(1), randUniform(1)};
  float kn = sqrtf(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
  if (kn < 1e-3f) { k[0] = 0; k[1] = 0; k[2] = 1; kn = 1; }
  for (int i = 0; i < 3; i++) k[i] /= kn;
  float th = randUniform(AUG_ROTATE_DEG * (float)M_PI / 180.0f), c = cosf(th), sn = sinf(th);
  float R[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) R[i][j] = (i == j ? c : 0) + (1 - c) * k[i] * k[j];
  R[0][1] -= sn * k[2]; R[0][2] += sn * k[1];
  R[1][0] += sn * k[2]; R[1][2] -= sn * k[0];
  R[2][0] -= sn * k[1]; R[2][1] += sn * k[0];

  for (int i = 0; i < NUM_SAMPLES; i++) {
    // time stretch: read the original at position i * speed (linear interpolation)
    float pos = i * speed;
    int i0 = (int)pos;
    float fr = pos - i0;
    if (i0 >= NUM_SAMPLES - 1) { i0 = NUM_SAMPLES - 1; fr = 0; }
    int i1 = i0 < NUM_SAMPLES - 1 ? i0 + 1 : i0;
    float v[NUM_AXES];
    for (int a = 0; a < NUM_AXES; a++)
      v[a] = src[i0 * NUM_AXES + a] * (1 - fr) + src[i1 * NUM_AXES + a] * fr;
    for (int part = 0; part < 2; part++) {        // rotate accel and gyro vectors
      float* p = v + 3 * part;
      float r0 = R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2];
      float r1 = R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2];
      float r2 = R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2];
      p[0] = r0; p[1] = r1; p[2] = r2;
    }
    for (int a = 0; a < 3; a++) dst[i * NUM_AXES + a] = v[a] * scale + randUniform(AUG_NOISE_G);
    for (int a = 3; a < 6; a++) dst[i * NUM_AXES + a] = v[a] * scale * speed + randUniform(AUG_NOISE_DPS);
  }
}

void standardize(const float* in, float* out) {
  for (int j = 0; j < NUM_FEATURES; j++) out[j] = (in[j] - featMean[j]) / featStd[j];
}

void standardizeAll() {
  for (int i = 0; i < nTrain; i++) standardize(trainF[i], trainX[i]);
  for (int i = 0; i < nTest; i++)  standardize(testF[i], testX[i]);
}

// Records `count` gestures. Each recording adds 1 + copies feature rows to dst.
// filled = number of rows written. false = cancelled.
bool recordSet(float* dst, int count, const char* setName, int copies, int& filled) {
  filled = 0;
  int rec = 0;
  while (rec < count) {
    Serial.print("["); Serial.print(CLASS_NAMES[MY_LABEL]); Serial.print(" "); Serial.print(setName);
    Serial.print(" "); Serial.print(rec + 1); Serial.print("/"); Serial.print(count);
    Serial.println("] Press the button, then do the gesture.");
    if (!waitForTrigger()) return false;
    if (!captureGesture()) { Serial.println("  No movement detected - try again."); continue; }
    extractFeatures(&window_[0][0], dst + filled * NUM_FEATURES);
    filled++;
    for (int c = 0; c < copies; c++) {
      augmentWindow(&window_[0][0], &augWin_[0][0]);
      extractFeatures(&augWin_[0][0], dst + filled * NUM_FEATURES);
      filled++;
    }
    rec++;
    Serial.println("  Recorded.");
  }
  return true;
}

// =====================================================================
//              persistent storage in the board's internal flash
// =====================================================================
// The last sectors of the 1 MB flash hold two records, each with a header and a CRC32:
//   DATA  (saved after 'collect' or 'import'): this board's feature rows
//   MODEL (saved after federated training):    shared normalization + global model
// Both are loaded at startup. They survive reset and power-off; uploading a new sketch
// usually erases them, so keep a 'dump' file on the PC and send it back with 'import'.
const uint32_t STORE_SECTOR  = 4096;          // nRF52840 flash sector size
const uint32_t DATA_MAGIC    = 0x46474454;    // "FGDT"
const uint32_t MODEL_MAGIC   = 0x46474D44;    // "FGMD"
const uint16_t STORE_VERSION = 1;

struct DataHeader {                           // 20 bytes
  uint32_t magic;
  uint16_t version;
  uint8_t  boardId, numFeatures;
  uint16_t maxTrain, testExamples;            // array sizes of the sketch that saved it
  uint16_t nTrain, nTest;
  uint32_t crc;                               // over trainF + testF
};
struct ModelHeader {                          // 16 bytes
  uint32_t magic;
  uint16_t version;
  uint8_t  numFeatures, hidden;
  uint16_t numClasses, numParams;
  uint32_t crc;                               // over featMean + featStd + global_
};
static_assert(sizeof(DataHeader) % 4 == 0 && sizeof(ModelHeader) % 4 == 0, "headers must be word-sized");
const uint32_t DATA_BYTES    = sizeof(DataHeader) + sizeof(trainF) + sizeof(testF);
const uint32_t MODEL_BYTES   = sizeof(ModelHeader) + sizeof(featMean) + sizeof(featStd) + sizeof(global_);
const uint32_t DATA_SECTORS  = (DATA_BYTES + STORE_SECTOR - 1) / STORE_SECTOR;
const uint32_t MODEL_SECTORS = (MODEL_BYTES + STORE_SECTOR - 1) / STORE_SECTOR;

mbed::FlashIAP flashIap;
uint32_t storeBase = 0;                       // 0 = storage not available

uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t len) {   // start with 0xFFFFFFFF, end with ~
  for (size_t i = 0; i < len; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320 & (0 - (crc & 1)));
  }
  return crc;
}

bool storageInit() {
  if (flashIap.init() != 0) return false;
  uint32_t end  = flashIap.get_flash_start() + flashIap.get_flash_size();
  uint32_t base = end - (DATA_SECTORS + MODEL_SECTORS) * STORE_SECTOR;
  uint32_t page = flashIap.get_page_size();
  // never touch the program itself, and only work with the sector/page sizes assumed here
  if (base < FLASHIAP_APP_ROM_END_ADDR || flashIap.get_sector_size(base) != STORE_SECTOR ||
      page == 0 || page > 256 || 256 % page != 0) {
    Serial.println("Flash storage not available on this board/sketch.");
    return false;
  }
  storeBase = base;
  return true;
}
uint32_t dataAddr()  { return storeBase; }
uint32_t modelAddr() { return storeBase + DATA_SECTORS * STORE_SECTOR; }

// Writes a byte stream to flash in page-sized pieces (flash is programmed in whole pages).
struct FlashWriter {
  uint32_t addr; uint8_t buf[256]; uint32_t used; bool ok;
  void begin(uint32_t a) { addr = a; used = 0; ok = true; }
  void flushFull() {
    if (ok && flashIap.program(buf, addr, used) != 0) ok = false;
    addr += used; used = 0;
  }
  void write(const void* data, uint32_t len) {
    const uint8_t* p = (const uint8_t*)data;
    while (len--) { buf[used++] = *p++; if (used == sizeof(buf)) flushFull(); }
  }
  void finish() {
    if (!used) return;
    uint32_t page = flashIap.get_page_size();
    while (used % page) buf[used++] = flashIap.get_erase_value();   // pad the last page
    flushFull();
  }
};

bool saveData() {
  if (!storeBase || !dataReady) return false;
  DataHeader h = {DATA_MAGIC, STORE_VERSION, (uint8_t)BOARD_ID, (uint8_t)NUM_FEATURES,
                  (uint16_t)MAX_TRAIN, (uint16_t)TEST_EXAMPLES, (uint16_t)nTrain, (uint16_t)nTest, 0};
  h.crc = ~crc32Update(crc32Update(0xFFFFFFFF, (const uint8_t*)trainF, sizeof(trainF)),
                       (const uint8_t*)testF, sizeof(testF));
  FlashWriter w;
  bool ok = flashIap.erase(dataAddr(), DATA_SECTORS * STORE_SECTOR) == 0;
  w.begin(dataAddr());
  w.write(&h, sizeof(h)); w.write(trainF, sizeof(trainF)); w.write(testF, sizeof(testF));
  w.finish();
  ok = ok && w.ok;
  Serial.println(ok ? "Data saved to flash - it will be loaded automatically after a reset."
                    : "Saving data to flash failed.");
  return ok;
}

bool saveModel() {
  if (!storeBase || !modelReady || !normReady) return false;
  ModelHeader h = {MODEL_MAGIC, STORE_VERSION, (uint8_t)NUM_FEATURES, (uint8_t)HIDDEN,
                   (uint16_t)NUM_CLASSES, (uint16_t)NUM_PARAMS, 0};
  uint32_t c = crc32Update(0xFFFFFFFF, (const uint8_t*)featMean, sizeof(featMean));
  c = crc32Update(c, (const uint8_t*)featStd, sizeof(featStd));
  h.crc = ~crc32Update(c, (const uint8_t*)global_, sizeof(global_));
  FlashWriter w;
  bool ok = flashIap.erase(modelAddr(), MODEL_SECTORS * STORE_SECTOR) == 0;
  w.begin(modelAddr());
  w.write(&h, sizeof(h)); w.write(featMean, sizeof(featMean)); w.write(featStd, sizeof(featStd));
  w.write(global_, sizeof(global_));
  w.finish();
  ok = ok && w.ok;
  Serial.println(ok ? "Trained model saved to flash." : "Saving the model to flash failed.");
  return ok;
}

// quiet = true at startup: say nothing when no record is stored
bool loadData(bool quiet) {
  if (!storeBase) return false;
  DataHeader h;
  flashIap.read(&h, dataAddr(), sizeof(h));
  if (h.magic != DATA_MAGIC) { if (!quiet) Serial.println("No data stored in flash."); return false; }
  if (h.version != STORE_VERSION || h.boardId != BOARD_ID || h.numFeatures != NUM_FEATURES ||
      h.maxTrain != MAX_TRAIN || h.testExamples != TEST_EXAMPLES || h.nTrain > MAX_TRAIN ||
      h.nTest > TEST_EXAMPLES || h.nTrain == 0) {
    Serial.println("Stored data was saved by another BOARD_ID or other settings - ignored. Run 'collect' or 'import'.");
    return false;
  }
  flashIap.read(trainF, dataAddr() + sizeof(h), sizeof(trainF));
  flashIap.read(testF, dataAddr() + sizeof(h) + sizeof(trainF), sizeof(testF));
  uint32_t c = ~crc32Update(crc32Update(0xFFFFFFFF, (const uint8_t*)trainF, sizeof(trainF)),
                            (const uint8_t*)testF, sizeof(testF));
  if (c != h.crc) { Serial.println("Stored data is damaged (CRC mismatch) - ignored."); nTrain = nTest = 0; return false; }
  nTrain = h.nTrain; nTest = h.nTest;
  dataReady = true;
  if (normReady) standardizeAll();
  Serial.print("Loaded from flash: "); Serial.print(nTrain); Serial.print(" training rows, ");
  Serial.print(nTest); Serial.println(" test rows.");
  return true;
}

bool loadModel(bool quiet) {
  if (!storeBase) return false;
  ModelHeader h;
  flashIap.read(&h, modelAddr(), sizeof(h));
  if (h.magic != MODEL_MAGIC) { if (!quiet) Serial.println("No model stored in flash."); return false; }
  if (h.version != STORE_VERSION || h.numFeatures != NUM_FEATURES || h.hidden != HIDDEN ||
      h.numClasses != NUM_CLASSES || h.numParams != NUM_PARAMS) {
    Serial.println("Stored model has a different shape (other settings) - ignored.");
    return false;
  }
  uint32_t a = modelAddr() + sizeof(h);
  flashIap.read(featMean, a, sizeof(featMean)); a += sizeof(featMean);
  flashIap.read(featStd, a, sizeof(featStd));   a += sizeof(featStd);
  flashIap.read(global_, a, sizeof(global_));
  uint32_t c = crc32Update(0xFFFFFFFF, (const uint8_t*)featMean, sizeof(featMean));
  c = crc32Update(c, (const uint8_t*)featStd, sizeof(featStd));
  if (~crc32Update(c, (const uint8_t*)global_, sizeof(global_)) != h.crc) {
    Serial.println("Stored model is damaged (CRC mismatch) - ignored.");
    return false;
  }
  normReady = true;
  memcpy(model, global_, sizeof(model));
  modelReady = true;
  if (dataReady) standardizeAll();
  Serial.println("Loaded the trained model from flash - 'infer' works right away.");
  return true;
}

void forgetStored() {
  if (!storeBase) return;
  bool ok = flashIap.erase(storeBase, (DATA_SECTORS + MODEL_SECTORS) * STORE_SECTOR) == 0;
  Serial.println(ok ? "Stored data and model erased from flash (what is in memory now stays until reset)."
                    : "Erasing flash failed.");
}

const char* storedSummary() {
  if (!storeBase) return "unavailable";
  DataHeader d; ModelHeader m;
  flashIap.read(&d, dataAddr(), sizeof(d));
  flashIap.read(&m, modelAddr(), sizeof(m));
  bool hd = d.magic == DATA_MAGIC, hm = m.magic == MODEL_MAGIC;
  return hd && hm ? "data + model" : hd ? "data" : hm ? "model" : "nothing";
}

// 'import': receive FEAT lines (as printed by 'dump') from the PC, until a line "FEAT_END".
// fed_logger.py does this with ":send <features file>".
void runImport() {
  Serial.println("Import: waiting for FEAT lines, ended by FEAT_END (fed_logger.py: ':send <file>').");
  static char buf[640];
  size_t len = 0;
  int nt = 0, ns = 0, wrongBoard = 0, bad = 0;
  bool finished = false, tooLong = false;
  unsigned long last = millis();
  while (!finished && millis() - last < 15000) {
    BLE.poll();
    while (Serial.available() > 0 && !finished) {
      char c = (char)Serial.read();
      last = millis();
      if (c == '\r') continue;
      if (c != '\n') { if (len < sizeof(buf) - 1) buf[len++] = c; else tooLong = true; continue; }
      buf[len] = '\0'; len = 0;
      if (tooLong) { tooLong = false; bad++; continue; }
      if (strncmp(buf, "FEAT_END", 8) == 0) { finished = true; break; }
      if (strncmp(buf, "FEAT,", 5) != 0) continue;
      char* save = NULL;
      strtok_r(buf, ",", &save);                                   // "FEAT"
      char* board = strtok_r(NULL, ",", &save);
      char* set   = strtok_r(NULL, ",", &save);
      strtok_r(NULL, ",", &save);                                  // label (implied by the board)
      strtok_r(NULL, ",", &save);                                  // augmented flag
      if (!board || !set || strcmp(board, "board") == 0) continue; // header line
      if (toupper((unsigned char)board[0]) != boardLetter(BOARD_ID) || board[1]) { wrongBoard++; continue; }
      bool isTrain = strcmp(set, "train") == 0;
      if (!isTrain && strcmp(set, "test") != 0) { bad++; continue; }
      if ((isTrain && nt >= MAX_TRAIN) || (!isTrain && ns >= TEST_EXAMPLES)) { bad++; continue; }
      float* dst = isTrain ? trainF[nt] : testF[ns];
      int j = 0;
      for (char* t = strtok_r(NULL, ",", &save); t && j < NUM_FEATURES; t = strtok_r(NULL, ",", &save)) dst[j++] = strtof(t, NULL);
      if (j != NUM_FEATURES) { bad++; continue; }
      if (isTrain) nt++; else ns++;
    }
  }
  if (!finished || nt == 0) {
    if (!finished) Serial.println("Import timed out - nothing changed.");
    else if (wrongBoard) {
      Serial.print("Import: the "); Serial.print(wrongBoard); Serial.print(" rows belong to another board, not board ");
      Serial.print(boardLetter(BOARD_ID)); Serial.println(" - nothing changed. Send this board's own features file.");
    } else Serial.println("Import: no training rows found - nothing changed.");
    if (!loadData(true)) { dataReady = false; nTrain = nTest = 0; }  // restore what was there
    return;
  }
  nTrain = nt; nTest = ns;
  dataReady = true; normReady = false; modelReady = false; mode = MODE_IDLE;
  Serial.print("Imported "); Serial.print(nt); Serial.print(" training rows and "); Serial.print(ns);
  Serial.print(" test rows");
  if (wrongBoard) { Serial.print(" (skipped "); Serial.print(wrongBoard); Serial.print(" rows of another board)"); }
  if (bad) { Serial.print(" (skipped "); Serial.print(bad); Serial.print(" unreadable or extra rows)"); }
  Serial.println(".");
  saveData();
}

void runCollect() {
  dataReady = false; normReady = false; modelReady = false; mode = MODE_IDLE;
  Serial.print("=== COLLECT "); Serial.print(CLASS_NAMES[MY_LABEL]);
  Serial.print(": "); Serial.print(TRAIN_EXAMPLES); Serial.print(" training + ");
  Serial.print(TEST_EXAMPLES); Serial.println(" test examples ===");
  if (!recordSet(&trainF[0][0], TRAIN_EXAMPLES, "train", AUG_COPIES, nTrain) ||
      !recordSet(&testF[0][0], TEST_EXAMPLES, "test", 0, nTest)) {      // test: real recordings only
    Serial.println("Collection cancelled.");
    nTrain = nTest = 0;
    return;
  }
  dataReady = true;
  saveData();
  Serial.println(IS_COORD ? "Data ready. When all other boards are also ready, type 'fedtrain'."
                          : "Data ready. Waiting for the coordinator to start federated training.");
}

// =====================================================================
//                            neural network
// =====================================================================
float randUniform(float limit) {
  return ((float)random(0, 20001) / 10000.0f - 1.0f) * limit;
}

void initModel(float* params) {
  float l1 = sqrtf(6.0f / (NUM_FEATURES + HIDDEN));
  float l2 = sqrtf(6.0f / (HIDDEN + NUM_CLASSES));
  float* w1 = params;
  float* bb1 = w1 + HIDDEN * NUM_FEATURES;
  float* w2 = bb1 + HIDDEN;
  float* bb2 = w2 + NUM_CLASSES * HIDDEN;
  for (int i = 0; i < HIDDEN * NUM_FEATURES; i++) w1[i] = randUniform(l1);
  for (int i = 0; i < HIDDEN; i++) bb1[i] = 0;
  for (int i = 0; i < NUM_CLASSES * HIDDEN; i++) w2[i] = randUniform(l2);
  for (int i = 0; i < NUM_CLASSES; i++) bb2[i] = 0;
}

// dropMask = NULL: normal forward pass. Otherwise each hidden output is multiplied by
// dropMask[h] (0 = dropped, 1/(1-p) = kept and rescaled: "inverted dropout").
void forward(const float* x, float* hid, float* prob, const float* dropMask) {
  for (int h = 0; h < HIDDEN; h++) {
    float s = b1[h];
    for (int j = 0; j < NUM_FEATURES; j++) s += W1[h * NUM_FEATURES + j] * x[j];
    hid[h] = s > 0 ? s : 0;
    if (dropMask) hid[h] *= dropMask[h];
  }
  float maxZ = -1e9f;
  for (int c = 0; c < NUM_CLASSES; c++) {
    float s = b2[c];
    for (int h = 0; h < HIDDEN; h++) s += W2[c * HIDDEN + h] * hid[h];
    prob[c] = s;
    if (s > maxZ) maxZ = s;
  }
  float sum = 0;
  for (int c = 0; c < NUM_CLASSES; c++) { prob[c] = expf(prob[c] - maxZ); sum += prob[c]; }
  for (int c = 0; c < NUM_CLASSES; c++) prob[c] /= sum;
}

int argmax(const float* p) {
  int best = 0;
  for (int c = 1; c < NUM_CLASSES; c++) if (p[c] > p[best]) best = c;
  return best;
}

// SGD on this board's own data (label MY_LABEL), starting from `model`.
void localTrain(int epochs, float lr) {
  int order[MAX_TRAIN];
  for (int i = 0; i < nTrain; i++) order[i] = i;
  float hid[HIDDEN], prob[NUM_CLASSES], dz[NUM_CLASSES], dh[HIDDEN], mask[HIDDEN];
  const float keepScale = 1.0f / (1.0f - DROPOUT_RATE);
  const float decay = 1.0f - lr * WEIGHT_DECAY;

  for (int e = 0; e < epochs; e++) {
    for (int i = nTrain - 1; i > 0; i--) {
      int k = random(0, i + 1);
      int t = order[i]; order[i] = order[k]; order[k] = t;
    }
    for (int n = 0; n < nTrain; n++) {
      const float* x = trainX[order[n]];
      // new random dropout mask for every training example
      for (int h = 0; h < HIDDEN; h++)
        mask[h] = (DROPOUT_RATE > 0 && random(0, 10000) < (long)(DROPOUT_RATE * 10000)) ? 0.0f : keepScale;
      forward(x, hid, prob, mask);
      for (int c = 0; c < NUM_CLASSES; c++) dz[c] = prob[c] - (c == MY_LABEL ? 1.0f : 0.0f);
      for (int h = 0; h < HIDDEN; h++) {
        float s = 0;
        for (int c = 0; c < NUM_CLASSES; c++) s += W2[c * HIDDEN + h] * dz[c];
        dh[h] = hid[h] > 0 ? s * mask[h] : 0;       // dropped neurons get no gradient
      }
      if (WEIGHT_DECAY > 0) {                         // shrink weights (not biases) a little
        for (int i = 0; i < HIDDEN * NUM_FEATURES; i++) W1[i] *= decay;
        for (int i = 0; i < NUM_CLASSES * HIDDEN; i++) W2[i] *= decay;
      }
      for (int c = 0; c < NUM_CLASSES; c++) {
        for (int h = 0; h < HIDDEN; h++) W2[c * HIDDEN + h] -= lr * dz[c] * hid[h];
        b2[c] -= lr * dz[c];
      }
      for (int h = 0; h < HIDDEN; h++) {
        if (dh[h] == 0) continue;
        for (int j = 0; j < NUM_FEATURES; j++) W1[h * NUM_FEATURES + j] -= lr * dh[h] * x[j];
        b1[h] -= lr * dh[h];
      }
    }
  }
}

EvalResult evaluateGlobal() {
  memcpy(model, global_, sizeof(model));
  EvalResult r = {0, nTrain, 0, nTest, 0.0f};
  float hid[HIDDEN], prob[NUM_CLASSES];
  for (int i = 0; i < nTrain; i++) {
    forward(trainX[i], hid, prob, NULL);
    r.lossSum += -logf(prob[MY_LABEL] + 1e-7f);
    if (argmax(prob) == MY_LABEL) r.trainCorrect++;
  }
  for (int i = 0; i < nTest; i++) {
    forward(testX[i], hid, prob, NULL);
    if (argmax(prob) == MY_LABEL) r.testCorrect++;
  }
  return r;
}

void computeStats(float* stats) {           // [count, sum[NF], sumSq[NF]]
  stats[0] = nTrain;
  for (int j = 0; j < NUM_FEATURES; j++) {
    float s = 0, sq = 0;
    for (int i = 0; i < nTrain; i++) { s += trainF[i][j]; sq += trainF[i][j] * trainF[i][j]; }
    stats[1 + j] = s;
    stats[1 + NUM_FEATURES + j] = sq;
  }
}

// =====================================================================
//                     coordinator: federated training
// =====================================================================
int lastPrintedRound = -1;
bool training = false;              // fedtrain is running (normalization is final)

bool participantReady(int k) { return links[k].used && !links[k].excluded && links[k].boardId > 0; }

void printEvalRow(int round, const EvalResult& mine) {
  // per board (A, B, ...); boards that did not report this round are left empty
  bool have[NUM_CLASSES];
  for (int b = 0; b < NUM_CLASSES; b++) have[b] = (b == 0);
  EvalResult e[NUM_CLASSES];
  e[0] = mine;
  for (int k = 0; k < MAX_LINKS; k++) {
    Link& L = links[k];
    if (L.evalArrived && L.expectedEvalRound == round && L.boardId > 0 && L.boardId < NUM_CLASSES) {
      have[L.boardId] = true; e[L.boardId] = L.eval;
    }
  }
  int n = 0, trainC = 0, testC = 0, testN = 0, boards = 0;
  float loss = 0;
  for (int b = 0; b < NUM_CLASSES; b++) if (have[b]) {
    n += e[b].trainN; trainC += e[b].trainCorrect; testC += e[b].testCorrect; testN += e[b].testN;
    loss += e[b].lossSum; boards++;
  }
  float trainAcc = n ? (float)trainC / n : 0, testAcc = testN ? (float)testC / testN : 0;
  loss = n ? loss / n : 0;

  Serial.print("Round "); Serial.print(round);
  Serial.print(" | loss "); Serial.print(loss, 3);
  Serial.print(" | train acc "); Serial.print(trainAcc * 100, 1);
  Serial.print("% | test acc "); Serial.print(testAcc * 100, 1); Serial.print("% (");
  for (int b = 0; b < NUM_CLASSES; b++) {
    Serial.print(boardLetter(b)); Serial.print(" ");
    if (have[b] && e[b].testN) { Serial.print(100.0f * e[b].testCorrect / e[b].testN, 0); Serial.print("%"); }
    else Serial.print("-");
    if (b < NUM_CLASSES - 1) Serial.print(", ");
  }
  Serial.print(") | boards "); Serial.println(boards);

  Serial.print("CSV,"); Serial.print(round); Serial.print(",");
  Serial.print(loss, 4); Serial.print(","); Serial.print(trainAcc, 4); Serial.print(",");
  Serial.print(testAcc, 4);
  for (int b = 0; b < NUM_CLASSES; b++) {
    Serial.print(",");
    if (have[b] && e[b].testN) Serial.print((float)e[b].testCorrect / e[b].testN, 4);
  }
  Serial.print(","); Serial.println(boards);
}

// HELLO with one participant; checks version, model shape, board id, data.
bool helloWith(int k) {
  Link& L = links[k];
  for (int attempt = 0; attempt < REQUEST_RETRIES; attempt++) {
    L.helloArrived = false;
    sendHello(k);
    if (waitFor(L.helloArrived, REPLY_TIMEOUT_MS, k)) break;
    if (!linkUp(k)) return false;
  }
  if (!L.helloArrived) return false;
  const uint8_t* h = L.hello;
  int id = h[4];
  if (h[0] != PROTOCOL_VERSION || h[1] != NUM_FEATURES || h[2] != HIDDEN || h[3] != NUM_CLASSES) {
    Serial.print("Board "); Serial.print(boardLetter(id)); Serial.println(" runs a different sketch version - excluded.");
    L.excluded = true; return false;
  }
  if (id < 1 || id >= NUM_CLASSES) {
    Serial.println("A board with BOARD_ID 0 (coordinator) answered as participant - excluded.");
    L.excluded = true; return false;
  }
  for (int j = 0; j < MAX_LINKS; j++) {
    if (j != k && links[j].used && !links[j].excluded && links[j].boardId == id) {
      Serial.print("Two boards use BOARD_ID "); Serial.print(id); Serial.println(" - excluded the second one.");
      L.excluded = true; return false;
    }
  }
  if (!h[5]) {
    Serial.print("Board "); Serial.print(boardLetter(id)); Serial.println(" has no data - run 'collect' there.");
    L.excluded = true; return false;
  }
  L.boardId = id;
  return true;
}

// After a reconnect during training: confirm identity and resend normalization if needed.
bool rejoin(int k) {
  if (!helloWith(k)) return false;
  if (!links[k].hello[8]) {                       // participant lost its normalization (reset?)
    float norm[NORM_FLOATS];
    memcpy(norm, featMean, sizeof(featMean));
    memcpy(norm + NUM_FEATURES, featStd, sizeof(featStd));
    if (!sendBlob(k, BLOB_NORM, 0, norm, sizeof(norm), 0)) return false;
  }
  return true;
}

void reconnectLost() {
  for (int k = 0; k < MAX_LINKS; k++) {
    if (!participantReady(k) || linkUp(k)) continue;
    Serial.print("Board "); Serial.print(boardLetter(links[k].boardId)); Serial.println(" lost - reconnecting...");
    int slot = connectOne(RECONNECT_TIMEOUT_MS);
    if (slot >= 0 && rejoin(slot)) {
      links[slot].reconnectFails = 0;
      Serial.print("Board "); Serial.print(boardLetter(links[slot].boardId)); Serial.println(" is back.");
      continue;
    }
    if (slot >= 0 && linkUp(slot)) links[slot].dev.disconnect();
    if (!linkUp(k) && ++links[k].reconnectFails >= MAX_RECONNECT_FAILS) {
      links[k].excluded = true;
      Serial.print("Board "); Serial.print(boardLetter(links[k].boardId));
      Serial.println(" did not come back - continuing without it.");
    }
  }
}

bool setupTraining() {
  for (int k = 0; k < MAX_LINKS; k++) {
    links[k].used = false; links[k].excluded = false; links[k].boardId = -1; links[k].reconnectFails = 0;
  }

  Serial.print("Scanning for "); Serial.print(NUM_PARTICIPANTS); Serial.println(" participants...");
  unsigned long start = millis();
  int ready = 0;
  while (ready < NUM_PARTICIPANTS && millis() - start < SCAN_TIMEOUT_MS) {
    int slot = connectOne(SCAN_TIMEOUT_MS - (millis() - start));
    if (slot < 0) break;
    if (helloWith(slot)) {
      ready++;
      Serial.print("  Board "); Serial.print(boardLetter(links[slot].boardId)); Serial.println(" connected.");
    } else {
      links[slot].dev.disconnect();
    }
  }
  if (ready == 0) { Serial.println("No participant found."); return false; }
  if (ready < NUM_PARTICIPANTS) {
    Serial.print("Warning: only "); Serial.print(ready); Serial.print(" of "); Serial.print(NUM_PARTICIPANTS);
    Serial.println(" participants found - continuing; missing gestures can't be learned.");
  }

  // shared feature normalization from all boards' statistics
  float sum[STATS_FLOATS];
  computeStats(sum);
  for (int k = 0; k < MAX_LINKS; k++) {
    if (!participantReady(k) || !linkUp(k)) continue;
    Link& L = links[k];
    L.statsArrived = false;
    for (int attempt = 0; attempt < REQUEST_RETRIES && !L.statsArrived; attempt++) {
      sendSimple(k, PKT_REQ_STATS, 0);
      waitFor(L.statsArrived, REPLY_TIMEOUT_MS, k);
    }
    if (!L.statsArrived) { Serial.print("No statistics from board "); Serial.println(boardLetter(L.boardId)); return false; }
    for (int i = 0; i < STATS_FLOATS; i++) sum[i] += L.stats[i];
  }
  float n = sum[0];
  float norm[NORM_FLOATS];
  for (int j = 0; j < NUM_FEATURES; j++) {
    float mean = sum[1 + j] / n;
    float var = sum[1 + NUM_FEATURES + j] / n - mean * mean;
    norm[j] = mean;
    norm[NUM_FEATURES + j] = sqrtf(var > 1e-8f ? var : 1e-8f);
  }
  memcpy(featMean, norm, sizeof(featMean));
  memcpy(featStd, norm + NUM_FEATURES, sizeof(featStd));
  normReady = true;
  standardizeAll();
  for (int k = 0; k < MAX_LINKS; k++) {
    if (!participantReady(k) || !linkUp(k)) continue;
    if (!sendBlob(k, BLOB_NORM, 0, norm, sizeof(norm), 0)) {
      Serial.print("Could not send normalization to board "); Serial.println(boardLetter(links[k].boardId));
      return false;
    }
  }
  return true;
}

// Step 1: send global model `round` to every connected participant, collect their EVAL.
// Returns a bitmask of the links that succeeded.
int shareGlobal(int round, int activeMask) {
  packWeights(global_, weightBuf);
  int ok = 0;
  for (int k = 0; k < MAX_LINKS; k++) {
    if (!(activeMask & (1 << k))) continue;
    Link& L = links[k];
    L.evalArrived = false;
    L.expectedEvalRound = round;
    if (sendBlob(k, BLOB_GLOBAL, round, weightBuf, WEIGHT_BYTES, nTrain) &&
        waitFor(L.evalArrived, REPLY_TIMEOUT_MS, k)) {
      ok |= (1 << k);
    } else {
      Serial.print("  Board "); Serial.print(boardLetter(L.boardId)); Serial.println(" did not get the global model this round.");
    }
  }
  EvalResult mine = evaluateGlobal();
  if (round > lastPrintedRound) { printEvalRow(round, mine); lastPrintedRound = round; }
  return ok;
}

int connectedMask() {
  int m = 0;
  for (int k = 0; k < MAX_LINKS; k++) if (participantReady(k) && linkUp(k)) m |= (1 << k);
  return m;
}

bool userCancelled() {
  char line[32];
  return readLine(line, sizeof line) && strcmp(line, "cancel") == 0;
}

void disconnectAll() {
  for (int k = 0; k < MAX_LINKS; k++) if (linkUp(k)) links[k].dev.disconnect();
}

void runFedTrain(int rounds) {
  if (!IS_COORD) { Serial.println("Only the coordinator (board A) can start fedtrain."); return; }
  if (!dataReady) { Serial.println("No data yet - run 'collect' first."); return; }
  if (rounds < 1) rounds = DEFAULT_ROUNDS;
  if (rounds > MAX_ROUNDS) rounds = MAX_ROUNDS;
  mode = MODE_IDLE;
  modelReady = false;
  lastPrintedRound = -1;

  Serial.print("=== FEDERATED TRAINING: "); Serial.print(rounds); Serial.println(" rounds ===");
  disconnectAll();
  if (!setupTraining()) { disconnectAll(); return; }
  training = true;

  initModel(global_);
  roundToHalf(global_);                 // every board uses exactly the transmitted values
  Serial.print("CSV,round,train_loss,train_acc,test_acc");
  for (int b = 0; b < NUM_CLASSES; b++) { Serial.print(",test_acc_"); Serial.print(boardLetter(b)); }
  Serial.println(",boards");
  unsigned long t0 = millis();

  for (int r = 1; r <= rounds; r++) {
    reconnectLost();
    int active = shareGlobal(r - 1, connectedMask());

    // 2. everyone starts training on the same global model
    uint8_t p[PKT_SIZE];
    buildPacket(p, PKT_START_ROUND, r, 0);
    p[PKT_HDR] = LOCAL_EPOCHS;
    putFloat(p + PKT_HDR + 1, LEARNING_RATE);
    for (int k = 0; k < MAX_LINKS; k++) if (active & (1 << k)) sendPacketTo(k, p);

    // 3. own local training starts the running sum
    memcpy(model, global_, sizeof(model));
    localTrain(LOCAL_EPOCHS, LEARNING_RATE);
    for (int i = 0; i < NUM_PARAMS; i++) fedSum[i] = nTrain * model[i];
    fedN = nTrain;

    // 4. collect local models one by one (added to fedSum when they arrive)
    p[0] = PKT_REQ_LOCAL;
    int used = 1;
    for (int k = 0; k < MAX_LINKS; k++) {
      if (!(active & (1 << k))) continue;
      Link& L = links[k];
      L.localArrived = false;
      L.expectedLocalRound = r;
      for (int attempt = 0; attempt < REQUEST_RETRIES && !L.localArrived && linkUp(k); attempt++) {
        sendPacketTo(k, p);
        waitFor(L.localArrived, REPLY_TIMEOUT_MS, k);
      }
      if (L.localArrived) used++;
      else { Serial.print("  Board "); Serial.print(boardLetter(L.boardId)); Serial.println(" skipped this round."); }
    }

    // 5. new global model
    for (int i = 0; i < NUM_PARAMS; i++) global_[i] = fedSum[i] / fedN;
    roundToHalf(global_);

    if (userCancelled()) { Serial.println("Cancelled."); training = false; disconnectAll(); return; }
  }

  // final model to everyone + final evaluation
  reconnectLost();
  int active = shareGlobal(rounds, connectedMask());
  for (int k = 0; k < MAX_LINKS; k++) {
    if (!(active & (1 << k))) continue;
    links[k].doneArrived = false;
    for (int attempt = 0; attempt < REQUEST_RETRIES && !links[k].doneArrived; attempt++) {
      sendSimple(k, PKT_DONE, rounds);
      waitFor(links[k].doneArrived, REPLY_TIMEOUT_MS, k);
    }
  }
  for (int k = 0; k < MAX_LINKS; k++) {
    if (participantReady(k) && !(active & (1 << k) && links[k].doneArrived)) {
      Serial.print("Warning: board "); Serial.print(boardLetter(links[k].boardId));
      Serial.println(" did not receive the final model.");
    }
  }
  memcpy(model, global_, sizeof(model));
  modelReady = true;
  training = false;
  Serial.print("Federated training finished in "); Serial.print((millis() - t0) / 1000.0f, 1);
  Serial.print(" s. Dropped packets: "); Serial.println((int)droppedPackets);
  Serial.println("Type 'infer' to test the global model.");
  delay(200);
  disconnectAll();
  saveModel();
}

// =====================================================================
//                     participant: requested work
// =====================================================================
void participantWork() {
  if (pendingStats) {
    pendingStats = false;
    float stats[STATS_FLOATS];
    computeStats(stats);
    sendBlob(0, BLOB_STATS, 0, stats, sizeof(stats), nTrain);
  }
  if (pendingRound) {                              // START_ROUND: train right away
    pendingRound = false;
    if (normReady && dataReady && localRound != pendingRoundNum) {
      memcpy(model, global_, sizeof(model));
      localTrain(pendingEpochs, pendingLr);
      memcpy(localModel, model, sizeof(localModel));
      localRound = pendingRoundNum;
    }
  }
  if (pendingReqLocal) {                           // REQ_LOCAL: send (train first if START was lost)
    pendingReqLocal = false;
    if (!normReady || !dataReady) return;
    if (localRound != pendingReqRound) {
      memcpy(model, global_, sizeof(model));
      localTrain(pendingEpochs, pendingLr);
      memcpy(localModel, model, sizeof(localModel));
      localRound = pendingReqRound;
    }
    packWeights(localModel, weightBuf);
    if (sendBlob(0, BLOB_LOCAL, localRound, weightBuf, WEIGHT_BYTES, nTrain)) {
      Serial.print("Round "); Serial.print(localRound); Serial.println(": local weights sent.");
    }
  }
}

// =====================================================================
//                         inference + commands
// =====================================================================
void runInference() {
  if (!captureGesture()) { Serial.println("  No movement detected - press the button and try again."); return; }
  float f[NUM_FEATURES], x[NUM_FEATURES], hid[HIDDEN], prob[NUM_CLASSES];
  extractFeatures(&window_[0][0], f);
  standardize(f, x);
  forward(x, hid, prob, NULL);
  int best = argmax(prob);
  Serial.print("Prediction: "); Serial.print(CLASS_NAMES[best]); Serial.print("   (");
  for (int c = 0; c < NUM_CLASSES; c++) {
    Serial.print(boardLetter(c)); Serial.print(" "); Serial.print(prob[c] * 100.0f, 1); Serial.print("%");
    if (c < NUM_CLASSES - 1) Serial.print(", ");
  }
  Serial.print(")");
  if (truthLabel >= 0) {
    confusion[truthLabel][best]++;
    Serial.print("   true: "); Serial.print(boardLetter(truthLabel));
    Serial.print(best == truthLabel ? "  correct" : "  WRONG");
  }
  Serial.println();
}

// ---------------------------------------------------------------- evaluation helpers
// dump: every feature row this board holds, as CSV lines starting with "FEAT,".
// Raw (not standardized) features; "augmented" = 1 for the generated copies.
void dumpFeatures() {
  if (!dataReady) { Serial.println("No data yet - run 'collect' first."); return; }
  Serial.print("FEAT,board,set,label,augmented");
  for (int j = 0; j < NUM_FEATURES; j++) { Serial.print(",f"); Serial.print(j); }
  Serial.println();
  for (int set = 0; set < 2; set++) {
    int rows = set == 0 ? nTrain : nTest;
    for (int i = 0; i < rows; i++) {
      const float* f = set == 0 ? trainF[i] : testF[i];
      bool aug = set == 0 && (i % (1 + AUG_COPIES)) != 0;    // each recording is followed by its copies
      Serial.print("FEAT,"); Serial.print(boardLetter(BOARD_ID));
      Serial.print(set == 0 ? ",train," : ",test,");
      Serial.print((int)MY_LABEL); Serial.print(aug ? ",1" : ",0");
      for (int j = 0; j < NUM_FEATURES; j++) { Serial.print(","); Serial.print(f[j], 5); }
      Serial.println();
    }
  }
  Serial.print("Dumped "); Serial.print(nTrain); Serial.print(" training rows and ");
  Serial.print(nTest); Serial.println(" test rows.");
}

void printConfusion() {
  int total = 0, correct = 0;
  Serial.println("Confusion matrix (rows = true gesture, columns = predicted):");
  Serial.print("        ");
  for (int p = 0; p < NUM_CLASSES; p++) { Serial.print("  pred "); Serial.print(boardLetter(p)); }
  Serial.println();
  for (int t = 0; t < NUM_CLASSES; t++) {
    Serial.print("true "); Serial.print(boardLetter(t)); Serial.print("  ");
    for (int p = 0; p < NUM_CLASSES; p++) {
      int v = confusion[t][p];
      Serial.print(v < 10 ? "       " : v < 100 ? "      " : "     "); Serial.print(v);
      total += v; if (t == p) correct += v;
    }
    Serial.println();
  }
  Serial.print("Accuracy: "); Serial.print(correct); Serial.print("/"); Serial.print(total);
  if (total) { Serial.print(" = "); Serial.print(100.0f * correct / total, 1); Serial.print("%"); }
  Serial.println();
  // the same matrix as CSV for fed_logger.py
  Serial.print("CONF,true");
  for (int p = 0; p < NUM_CLASSES; p++) { Serial.print(",pred_"); Serial.print(boardLetter(p)); }
  Serial.println();
  for (int t = 0; t < NUM_CLASSES; t++) {
    Serial.print("CONF,"); Serial.print(boardLetter(t));
    for (int p = 0; p < NUM_CLASSES; p++) { Serial.print(","); Serial.print(confusion[t][p]); }
    Serial.println();
  }
}

void printHelp() {
  if (IS_COORD) Serial.println("Commands: collect | fedtrain [rounds] | infer | stop | status | help   ('go' = button)");
  else          Serial.println("Commands: collect | infer | stop | status | help   ('go' = button)");
  Serial.println("Evaluation: dump | truth a/b/c/off | confusion | confusion reset");
  Serial.println("Storage:    save | forget | import   (data is saved automatically after 'collect')");
}

void printStatus() {
  Serial.print("Board "); Serial.print(boardLetter(BOARD_ID));
  Serial.print(IS_COORD ? " (coordinator)" : " (participant)");
  Serial.print(" | gesture: "); Serial.print(CLASS_NAMES[MY_LABEL]);
  Serial.print(" | data: "); Serial.print(nTrain); Serial.print(" train, "); Serial.print(nTest); Serial.print(" test");
  if (IS_COORD) {
    Serial.print(" | connected:");
    int n = 0;
    for (int k = 0; k < MAX_LINKS; k++) if (participantReady(k) && linkUp(k)) { Serial.print(" "); Serial.print(boardLetter(links[k].boardId)); n++; }
    if (!n) Serial.print(" none");
  } else {
    Serial.print(" | link: "); Serial.print(BLE.connected() ? "connected" : "not connected");
  }
  Serial.print(" | model: "); Serial.print(modelReady ? "ready" : "not ready");
  Serial.print(" | last global round: "); Serial.print(IS_COORD ? lastPrintedRound : globalRound);
  Serial.print(" | flash: "); Serial.println(storedSummary());
}

void handleCommand(const char* cmd) {
  if (strcmp(cmd, "collect") == 0) {
    runCollect();
  } else if (strncmp(cmd, "fedtrain", 8) == 0) {
    runFedTrain(atoi(cmd + 8));
  } else if (strcmp(cmd, "infer") == 0) {
    if (!modelReady) { Serial.println("No global model yet - run federated training first."); return; }
    mode = MODE_INFERENCE;
    Serial.println("=== INFERENCE MODE === Press the button, then do a gesture. 'stop' to leave.");
  } else if (strcmp(cmd, "stop") == 0) {
    mode = MODE_IDLE;
    Serial.println("Mode: idle.");
  } else if (strcmp(cmd, "status") == 0) {
    printStatus();
  } else if (strcmp(cmd, "help") == 0) {
    printHelp();
  } else if (strcmp(cmd, "go") == 0) {
    Serial.println("Not in inference mode.");
  } else if (strcmp(cmd, "dump") == 0) {
    dumpFeatures();
  } else if (strcmp(cmd, "save") == 0) {
    if (!dataReady && !modelReady) Serial.println("Nothing to save yet.");
    if (dataReady) saveData();
    if (modelReady) saveModel();
  } else if (strcmp(cmd, "forget") == 0) {
    forgetStored();
  } else if (strcmp(cmd, "import") == 0) {
    runImport();
  } else if (strncmp(cmd, "truth", 5) == 0) {
    char c = cmd[5] == ' ' ? cmd[6] : 0;
    if (strcmp(cmd + 5, " off") == 0) {
      truthLabel = -1;
      Serial.println("True gesture cleared - predictions are no longer counted.");
    } else if (c >= 'a' && c < 'a' + NUM_CLASSES && cmd[7] == 0) {
      truthLabel = c - 'a';
      Serial.print("Next predictions are counted as true gesture "); Serial.print(CLASS_NAMES[truthLabel]);
      Serial.println(". Type 'confusion' to see the matrix.");
    } else {
      Serial.print("Usage: truth a");
      for (int k = 1; k < NUM_CLASSES; k++) { Serial.print("/"); Serial.print((char)('a' + k)); }
      Serial.println(" or truth off");
    }
  } else if (strcmp(cmd, "confusion") == 0) {
    printConfusion();
  } else if (strcmp(cmd, "confusion reset") == 0) {
    memset(confusion, 0, sizeof(confusion));
    Serial.println("Confusion matrix cleared.");
  } else {
    Serial.print("Unknown command: "); Serial.println(cmd);
    printHelp();
  }
}

// =====================================================================
void setup() {
  Serial.begin(115200);
  while (!Serial);      // remove this line when running on battery

  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(LEDR, OUTPUT); pinMode(LEDG, OUTPUT); pinMode(LEDB, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);
  setRgb(false, false, false);

  if (!IMU.begin()) { Serial.println("Failed to initialize IMU!"); while (1); }
  if (!BLE.begin()) { Serial.println("Failed to initialize BLE!"); while (1); }
  randomSeed(analogRead(A0) ^ micros());

  for (int k = 0; k < MAX_LINKS; k++) {
    links[k].used = false; links[k].excluded = false; links[k].boardId = -1; links[k].reconnectFails = 0;
    resetLinkFlags(links[k]);
  }

  if (storageInit()) {
    loadData(true);
    loadModel(true);
  }

  if (!IS_COORD) {
    char name[16] = "FedGesture-?";
    name[11] = boardLetter(BOARD_ID);
    BLE.setLocalName(name);
    BLE.setAdvertisedService(fedService);
    fedService.addCharacteristic(aToBChar);
    fedService.addCharacteristic(bToAChar);
    BLE.addService(fedService);
    aToBChar.setEventHandler(BLEWritten, onPeerPacket);
    BLE.advertise();
  }

  Serial.print("Federated gesture learning ("); Serial.print(NUM_BOARDS); Serial.print(" boards) - board "); Serial.print(boardLetter(BOARD_ID));
  Serial.print(IS_COORD ? " = COORDINATOR, " : " = participant, ");
  Serial.println(CLASS_NAMES[MY_LABEL]);
  printHelp();
}

void loop() {
  static bool wasConnected = false;
  BLE.poll();
  processPackets();

  if (!IS_COORD) {
    bool c = BLE.connected();
    if (wasConnected && !c) Serial.println("Coordinator disconnected.");
    wasConnected = c;
    participantWork();
    if (pendingSaveModel && !c) { pendingSaveModel = false; saveModel(); }   // flash writes pause the CPU briefly
    setRgb(false, modelReady && !c, c);
  } else {
    setRgb(false, modelReady, connectedMask() != 0);
  }

  char line[32];
  bool trigger = buttonPressed();
  if (readLine(line, sizeof line)) {
    if (strcmp(line, "go") == 0 && mode == MODE_INFERENCE) trigger = true;
    else handleCommand(line);
  }
  if (mode == MODE_INFERENCE && trigger) runInference();
}
