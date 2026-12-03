"""
send_mnist.py - send MNIST test images to the ZedBoard over UART and read the prediction.

Protocol (implemented in AIfES.c on the Zynq):
    board -> "READY"                      (waiting for an image)
    PC    -> 784 raw bytes (0..255)       (28x28 image, row-major)
    board -> "SCORES: s0 s1 ... s9"       (softmax outputs)
    board -> "PRED:x"                     (predicted digit)
The board normalises the pixels itself (x/255 - 0.5), exactly like during training.

Uses the same MNIST test set as parts 1 and 2 (../../1_CNN_STM32_XCubeAI/model/),
so the 100 images are the same on the three boards.

Usage:
    pip install pyserial numpy
    python3 send_mnist.py /dev/tty.usbmodemXXXX 100 | tee ../results/log_zynq_uart.txt
    (Windows: COM5 instead of /dev/tty...)

Close the serial terminal of Vitis first: only one program can open the port.
"""
import os
import sys
import serial
import numpy as np

PORT = sys.argv[1] if len(sys.argv) > 1 else "/dev/tty.usbmodem0000"
N    = int(sys.argv[2]) if len(sys.argv) > 2 else 100
BAUD = 115200

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "1_CNN_STM32_XCubeAI", "model")
X_test = np.load(os.path.join(MODEL_DIR, "MNIST_xtest_NN_C2_16_10.npz"))["x_test"]   # (10000, 28, 28, 1), values k/255
Y_test = np.load(os.path.join(MODEL_DIR, "MNIST_ytest_NN_C2_16_10.npy"))             # (10000, 10), one-hot

def wait_for(ser, token):
    """Read lines until one starts with token; print what the board sends."""
    while True:
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            print("  <", line)
        if line.startswith(token):
            return line

with serial.Serial(PORT, BAUD, timeout=30) as ser:
    ok = 0
    for i in range(N):
        wait_for(ser, "READY")
        img = np.round(X_test[i].reshape(784) * 255).astype(np.uint8)   # back to raw 0..255 pixels
        ser.write(img.tobytes())
        pred  = int(wait_for(ser, "PRED:").split(":")[1])
        label = int(np.argmax(Y_test[i]))
        ok += (pred == label)
        print(f"----- Iteration {i+1}: label={label} pred={pred} -----")
    print(f"\nAccuracy on {N} images: {ok}/{N}")
