"""
Serial terminal + evaluation logger for the coordinator board (board A), works for 2-4 boards.

  pip install pyserial matplotlib
  python fed_logger.py --port COM3

Everything the board prints is shown here, and what you type is sent to the board
(collect, go, fedtrain 30, infer, ...), so you don't need the Arduino Serial Monitor.
Lines starting with "CSV," are saved to results/fedtrain_<time>.csv.
Type 'quit' to exit; if matplotlib is installed, the accuracy/loss curves are plotted.
Close the Arduino Serial Monitor first (only one program can use the port).
"""
import argparse
import csv
import os
import threading
import time

import serial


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
        if line.startswith("CSV,"):
            fields = line.split(",")[1:]
            if fields[0] == "round":                    # header = a new training run
                state["file"] = start_csv(state, fields)
            elif state["file"] is not None:
                state["writer"].writerow(fields)
                state["file"].flush()
                state["rows"].append(fields)


def start_csv(state, header):
    if state["file"] is not None:
        state["file"].close()
    os.makedirs(state["outdir"], exist_ok=True)
    path = os.path.join(state["outdir"], time.strftime("fedtrain_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="")
    state["writer"] = csv.writer(f)
    state["writer"].writerow(header)
    state["rows"] = []
    state["header"] = header
    state["path"] = path
    print(f"(logging evaluation to {path})")
    return f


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--outdir", default=os.path.join(script_dir, "results"))
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0.2)
    state = {"running": True, "file": None, "writer": None, "rows": [], "path": None, "header": None,
             "outdir": args.outdir}
    threading.Thread(target=reader, args=(ser, state), daemon=True).start()

    print("Connected. Type commands for the board (e.g. collect, go, fedtrain 30). 'quit' to exit.")
    try:
        while state["running"]:
            cmd = input()
            if cmd.strip().lower() == "quit":
                break
            ser.write((cmd.strip() + "\n").encode())
    except (KeyboardInterrupt, EOFError):
        pass
    state["running"] = False
    time.sleep(0.3)
    ser.close()
    if state["file"] is not None:
        state["file"].close()
        plot(state["header"], state["rows"], state["path"])


if __name__ == "__main__":
    main()
