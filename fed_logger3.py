"""
Serial terminal + logger for the gesture boards (works for 2-4 boards).

  pip install pyserial matplotlib
  python fed_logger3_v3.py --port /dev/cu.usbmodem101

Everything the board prints is shown here, and what you type is sent to the board
(collect, go, fedtrain 30, infer, dump, confusion, ...), so you don't need the Arduino
Serial Monitor. Close the Arduino Serial Monitor first (only one program can use the port).

Saved automatically in results/ (or --outdir):
  "CSV,"  lines  -> fedtrain_<time>.csv        per-round evaluation (board A, during fedtrain)
  "FEAT," lines  -> features_<board>_<time>.csv  feature rows (any board, after 'dump')
  "CONF," lines  -> confusion_<time>.csv         confusion matrix (any board, after 'confusion')

Use it on board A for training, and on each board once for 'dump' (one port at a time,
or one terminal per board). Type 'quit' to exit; the training curves are then plotted.

Sending data back to a board (e.g. after uploading a new sketch, which erases the flash):
  :send results/features_B_20261228_101500.csv
The board stores the rows in its flash again, so 'collect' isn't needed.
"""
import argparse
import csv
import os
import threading
import time

import serial

# prefix -> (file name start, first header field)
STREAMS = {"CSV": ("fedtrain", "round"), "FEAT": ("features", "board"), "CONF": ("confusion", "true")}


class Stream:
    """One kind of CSV output. A header line starts a new file; the file is opened at the
    first data row so its name can include the board letter (features)."""

    def __init__(self, prefix, outdir):
        self.name, self.header_key = STREAMS[prefix]
        self.outdir = outdir
        self.header = None
        self.file = None
        self.writer = None
        self.rows = []
        self.path = None

    def add(self, fields):
        if fields and fields[0] == self.header_key:        # header -> new table
            self.close()
            self.header = fields
            self.rows = []
            return
        if self.header is None:
            return
        if self.file is None:
            os.makedirs(self.outdir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            board = f"{fields[0]}_" if self.name == "features" else ""
            self.path = os.path.join(self.outdir, f"{self.name}_{board}{stamp}.csv")
            self.file = open(self.path, "w", newline="")
            self.writer = csv.writer(self.file)
            self.writer.writerow(self.header)
            print(f"(saving {self.name} to {self.path})")
        self.writer.writerow(fields)
        self.file.flush()
        self.rows.append(fields)

    def close(self):
        if self.file is not None:
            self.file.close()
        self.file = None


def reader(ser, state):
    while state["running"]:
        try:
            line = ser.readline().decode("utf-8", errors="ignore").rstrip()
        except serial.SerialException:
            print("Serial connection lost.")
            state["running"] = False
            break
        if not line:
            continue
        print(line)
        prefix, _, rest = line.partition(",")
        if prefix in state["streams"] and rest:
            state["streams"][prefix].add(rest.split(","))


def plot(header, rows, path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not rows:
        return

    def col(name):                       # empty field (board missing that round) -> NaN
        i = header.index(name)
        return [float(x[i]) if i < len(x) and x[i] != "" else float("nan") for x in rows]

    r = col("round")
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(r, col("train_acc"), linewidth=2, label="train accuracy (all boards)")
    ax1.plot(r, col("test_acc"), linewidth=2, label="test accuracy (all boards)")
    for name in header:
        if name.startswith("test_acc_"):
            ax1.plot(r, col(name), "--", alpha=0.8, label=f"test acc gesture {name[-1]} (board {name[-1]})")
    ax1.set_xlabel("round"); ax1.set_ylabel("accuracy"); ax1.set_ylim(0, 1.05)
    ax2 = ax1.twinx()
    ax2.plot(r, col("train_loss"), color="gray", alpha=0.5, label="train loss")
    ax2.set_ylabel("loss")
    ax1.legend(loc="center right", fontsize=8); ax1.set_title("Federated training")
    fig.tight_layout()
    png = path.replace(".csv", ".png")
    fig.savefig(png, dpi=120)
    print(f"Plot saved to {png}")
    plt.show()


def send_features(ser, path):
    """Send a features_*.csv file (saved after 'dump') back to the board with its 'import' command."""
    try:
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError as e:
        print(f"Can't read {path}: {e}")
        return
    ser.write(b"import\n")
    time.sleep(0.5)                                  # let the board enter import mode
    for line in lines:
        ser.write(("FEAT," + line + "\n").encode())
        time.sleep(0.02)                             # gentle pace for the board's input buffer
    ser.write(b"FEAT_END\n")
    rows = len(lines) - (1 if lines and lines[0].startswith("board,") else 0)
    print(f"(sent {rows} rows from {path})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--outdir", default=os.path.join(script_dir, "results"))
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    state = {"running": True, "streams": {p: Stream(p, args.outdir) for p in STREAMS}}
    threading.Thread(target=reader, args=(ser, state), daemon=True).start()

    print("Connected. Type commands for the board (e.g. collect, go, fedtrain 30, dump).")
    print("':send <features file>' sends dumped data back to the board. 'quit' to exit.")
    try:
        while state["running"]:
            cmd = input()
            if cmd.strip().lower() == "quit":
                break
            if cmd.strip().startswith(":send "):
                send_features(ser, cmd.strip()[6:].strip().strip('"'))
                continue
            ser.write((cmd.strip() + "\n").encode())
    except (KeyboardInterrupt, EOFError):
        pass
    state["running"] = False
    time.sleep(0.3)
    ser.close()
    for s in state["streams"].values():
        s.close()
    fed = state["streams"]["CSV"]
    if fed.path:
        plot(fed.header, fed.rows, fed.path)


if __name__ == "__main__":
    main()
