# Magic-wand
![](img.png)
# Federated gesture learning on Arduino Nano 33 BLE Sense
 
Three Arduino Nano 33 BLE Sense boards learn to recognise three hand gestures **together**, without sharing their raw sensor data. Each board records only its own gesture, trains a small neural network **on the microcontroller itself**, and exchanges model weights with the other boards over **Bluetooth Low Energy**. After a few rounds of federated averaging, every board can recognise all three gestures.
 
- On-device training: a fully connected network (30 → 16 → 3) with backpropagation written in C++
- Federated averaging (FedAvg) coordinated by one board, with weights sent as 16-bit floats
- A reliable protocol over BLE: checksums, selective resending of missing chunks, reconnects, and rounds that continue when a board drops out
- Robust to different people and boards: rest-baseline subtraction, on-board data augmentation and dropout
- A PC logger that records the per-round evaluation to CSV and plots it
 
```
            ┌─────────────┐
            │   Board A   │  coordinator · BLE central · gesture A · averages
            └──┬───────┬──┘
   global ↓    │       │    ↓ global
   local  ↑    │       │    ↑ local
       ┌───────┴──┐ ┌──┴───────┐
       │ Board B  │ │ Board C  │  participants · BLE peripherals · gesture B / C
       └──────────┘ └──────────┘
```
 
## Repository contents
 
| File | What it is |
|---|---|
| `fed_gesture3/fed_gesture3.ino` | The Arduino sketch. The **same file runs on all three boards**; only `BOARD_ID` differs. |
| `fed_logger.py` | Optional PC tool: a serial terminal for board A that saves the evaluation results to CSV and plots them. |
 
The Arduino IDE requires a sketch to sit in a folder with the same name, so keep `fed_gesture3.ino` inside `fed_gesture3/`.
 
## Hardware
 
- 3 × **Arduino Nano 33 BLE Sense (Rev1)**, with the LSM9DS1 motion sensor
  > The **Rev2** board uses a different motion sensor (BMI270 + BMM150) and the `Arduino_BMI270_BMM150` library. The sketch needs small changes to run on it.
- 3 × push button, each wired between **pin D2 and GND** (no resistor needed; the internal pull-up is used)
- USB cables (or batteries, see [Running without a PC](#running-without-a-pc))
 
Until a button is wired, typing `go` in the Serial Monitor does the same as pressing it.
 
## Setup
 
1. **Arduino IDE** (2.x): install the board package **Arduino Mbed OS Nano Boards** in the Boards Manager.
2. Install two libraries in the Library Manager: **ArduinoBLE** and **Arduino_LSM9DS1**.
3. Open `fed_gesture3/fed_gesture3.ino` and set `BOARD_ID` near the top, then upload. Repeat for each board:
 
   | Board | `BOARD_ID` | Role | Gesture |
   |---|---|---|---|
   | A | `0` | Coordinator (BLE central), does the averaging | gesture_A |
   | B | `1` | Participant (BLE peripheral) | gesture_B |
   | C | `2` | Participant (BLE peripheral) | gesture_C |
 
   ```cpp
   #define BOARD_ID 0            // 0 = A (coordinator), 1 = B, 2 = C
   ```
   Tip: make one copy of the sketch folder per board (for example `fed_gesture3_A/fed_gesture3_A.ino`) so you don't have to edit `BOARD_ID` before every upload. An invalid `BOARD_ID` stops the compile with a clear error.
 
4. Open a **Serial Monitor** for each board at **115200 baud**, line ending **Newline**. One computer can drive all three boards: open one Arduino IDE window per board and pick its port under *Tools → Port*.
 
## Usage
 
### 1. Collect data on every board
Type `collect` on each board. Each board records **10 training + 5 test** examples of its own gesture.
 
For every example:
1. Press the button (or type `go`).
2. **Hold the board still for a moment** (~0.2 s). This rest period is the baseline that gets subtracted.
3. Do the gesture. Recording starts automatically at the first movement and lasts about 1 s; the orange LED is on while it records.
 
### 2. Train together
When all three boards say *"Data ready"*, type on **board A**:
```
fedtrain 30
```
Board A connects to B and C, sets up a shared feature normalization, and runs 30 rounds. B and C follow automatically; no commands are needed there. Board A prints one line per round:
```
Round 12 | loss 0.214 | train acc 96.0% | test acc 93.3% (A 100%, B 80%, C 100%) | boards 3
```
 
### 3. Use the shared model
Type `infer` on any board, press the button and do a gesture:
```
Prediction: gesture_B   (A 2.1%, B 96.4%, C 1.5%)
```
 
### Commands
 
| Command | Board | What it does |
|---|---|---|
| `collect` | all | Record this board's training and test examples |
| `fedtrain [N]` | A | Run N federated rounds (default 30, max 250) |
| `infer` | all | Inference mode: button + gesture → prediction |
| `stop` | all | Leave inference mode |
| `cancel` | all | Abort `collect`, or stop `fedtrain` between rounds |
| `status` | all | Role, data, connections, model state |
| `help` | all | List the commands |
| `go` | all | Same as pressing the button |
 
## Logging results on the PC
 
`fed_logger.py` replaces the Serial Monitor for **board A**. It shows everything the board prints, sends what you type, and saves every evaluation line to a CSV file.
 
```bash
pip install pyserial matplotlib
python fed_logger.py --port COM3            # Windows
python fed_logger.py --port /dev/ttyACM0    # Linux; on macOS /dev/cu.usbmodem…
```
Close board A's Serial Monitor first (only one program can use a port). Type `quit` to exit; the accuracy and loss curves are then saved as a PNG next to the CSV.
 
| Option | Default | Meaning |
|---|---|---|
| `--port` | (required) | Board A's serial port |
| `--baud` | `115200` | Baud rate |
| `--outdir` | `results/` next to the script | Where CSV and PNG files go |
 
CSV columns (one row per round, starting at round 0 = the initial model):
```
round, train_loss, train_acc, test_acc, test_acc_A, test_acc_B, test_acc_C, boards
```
A board that missed a round leaves its column empty; `boards` is how many boards reported that round.
 
## How it works
 
### On one board
1. **Record:** 119 samples × 6 axes (accelerometer + gyroscope, ~119 Hz) ≈ 1 s, minus the rest baseline.
2. **Features:** per axis the mean, standard deviation, min, max and mean absolute change → **30 features**.
3. **Augment:** each training recording gets 4 varied copies (±20 % size and speed, up to 15° rotation, a little noise), giving 50 training rows per board.
4. **Model:** fully connected network, 30 → 16 (ReLU, 30 % dropout while training) → 3 (softmax), **547 parameters**. It's trained with SGD; TensorFlow Lite Micro can only run models, not train them, so the training code is our own.
 
### One federated round
1. **Share:** A sends the global model of round r−1 to each participant; each reports its accuracy (`EVAL`).
2. **Start:** A sends `START_ROUND`; all three boards train one pass on their own data, in parallel.
3. **Collect:** A requests each participant's local model in turn (`REQ_LOCAL`) and adds it to a running weighted sum.
4. **Average:** new global = Σ nₖ·wₖ / Σ nₖ, rounded to 16-bit floats so every board holds identical weights.
 
Because each board sees only one class (an extreme non-IID split), local training is kept short (one pass) and the boards share one feature normalization, computed from each board's count, Σx and Σx², never from raw data.
 
## Communication protocol
 
Every message is one **20-byte packet**, which fits the default BLE packet size. Board A writes to the participants with *write with response*, and the participants answer with *indications*, so Bluetooth itself acknowledges every packet.
 
| Bytes | Field |
|---|---|
| 0 | type |
| 1 | round |
| 2–3 | seq (chunk number) |
| 4–19 | payload (16 bytes) |
 
| Type | Code | Direction | Payload |
|---|---|---|---|
| `HELLO` | 0x01 | both | protocol version, model shape, board ID, data/normalization ready, example counts |
| `REQ_STATS` | 0x02 | A → P | – |
| `START_ROUND` | 0x03 | A → P | local epochs, learning rate |
| `EVAL` | 0x04 | P → A | train/test correct and counts, loss sum |
| `DONE` | 0x05 | both | – (the participant echoes it back) |
| `REQ_LOCAL` | 0x06 | A → P | local epochs, learning rate |
| `BLOB_BEGIN` | 0x10 | both | kind, size, number of chunks, CRC32, sample count |
| `BLOB_CHUNK` | 0x11 | both | 16 bytes of content |
| `BLOB_END` | 0x12 | both | kind, CRC32 |
| `ACK` | 0x20 | both | kind, CRC32 |
| `NACK` | 0x21 | both | kind, restart flag, bitmap of missing chunks |
 
Data larger than 16 bytes is sent as a **blob** (BEGIN → CHUNKs → END): `STATS` (244 B), `NORM` (240 B), and `LOCAL` / `GLOBAL` weights (1,094 B, 69 chunks).
 
```
Setup:    A→P  HELLO              P→A  HELLO
          A→P  REQ_STATS          P→A  STATS blob     A→P  ACK
          A→P  NORM blob          P→A  ACK
Round r:  A→P  GLOBAL blob (r−1)  P→A  ACK, EVAL (r−1)
          A→P  START_ROUND r      (P trains)
          A→P  REQ_LOCAL r        P→A  LOCAL blob (r) A→P  ACK
End:      A→P  GLOBAL blob        P→A  ACK, EVAL
          A→P  DONE               P→A  DONE (echo)
```
 
### Reliability
 
| Failure | Handled by |
|---|---|
| A chunk goes missing | NACK lists the missing chunks; only those are resent |
| Corrupted data | CRC32 over the whole transfer |
| Late packet from an old round | Round number in every packet |
| Connection drops | Reconnect at the next round and resend the last global model |
| A board disappears | The round is averaged without it; dropped after 3 failed reconnects |
| Wrong sketch or `BOARD_ID` | `HELLO` checks protocol version, model shape, ID and data |
 
## Configuration
 
All settings are constants near the top of the sketch. **Every board must use the same values.** `HELLO` rejects boards whose protocol version or model shape differ.
 
| Setting | Default | Meaning |
|---|---|---|
| `NUM_BOARDS` | 3 | Boards and gestures (2–4) |
| `BUTTON_PIN` | 2 | Button pin (avoid D13, which drives the orange LED) |
| `TRAIN_EXAMPLES` / `TEST_EXAMPLES` | 10 / 5 | Recordings per board |
| `HIDDEN` | 16 | Hidden neurons |
| `LEARNING_RATE` / `LOCAL_EPOCHS` | 0.05 / 1 | Local training |
| `DEFAULT_ROUNDS` | 30 | Rounds when `fedtrain` has no number |
| `DROPOUT_RATE` | 0.3 | Hidden-layer dropout during training (0 = off) |
| `WEIGHT_DECAY` | 0.0 | L2 penalty, e.g. 0.001 (0 = off) |
| `SUBTRACT_BASELINE` | true | Remove grip angle and sensor offsets |
| `AUG_COPIES` | 4 | Augmented copies per training recording (0 = off) |
| `ACCEL_TRIGGER_G` / `GYRO_TRIGGER_DPS` | 0.30 / 80 | How much movement starts a recording |
 
## Running without a PC
 
The current version is meant to run with each board connected to a computer. To run on batteries:
- Remove the `while (!Serial);` line in `setup()` on every board, or the boards wait forever for a computer.
- The RGB LED already shows status: blue = connected, green = model ready. The orange LED shows recording.
- Board A needs another way to start `fedtrain`, for example a second button.
 
## Limitations
 
- **Data and model are kept in RAM** and are lost on reset or power-off; the model isn't saved to flash yet.
- **The fault-handling scenarios were tested in simulation** (each board as a separate process over a mock Bluetooth link with injected packet loss, disconnects and a dead board), not on real hardware. Keeping two simultaneous BLE connections on board A is the least-proven part on real boards.
- **Small test set:** with 5 test examples per gesture, one mistake changes that gesture's accuracy by 20 percentage points. Test with gestures from people who didn't record the training data to get an honest number.
- **The model only knows its 3 gestures:** any other movement is classified as one of them.
 
## License
 
## License
This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
 
