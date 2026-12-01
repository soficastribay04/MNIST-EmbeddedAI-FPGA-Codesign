"""
plot_board_results.py — build a results figure from the log written by Test_Comunication.py

Usage:
    python3 plot_board_results.py log_parte1_cnn.txt board_results_cnn.png "CNN C2_16_10 on STM32L4R9"
"""
import re
import sys
import ast
import numpy as np
import matplotlib.pyplot as plt

log_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else "board_results.png"
title    = sys.argv[3] if len(sys.argv) > 3 else "Inference on STM32"

text = open(log_path).read()
expected = [np.array(ast.literal_eval("[" + ",".join(m.split()) + "]"))
            for m in re.findall(r"Expected output: \[([^\]]*)\]", text)]
received = [np.array(ast.literal_eval("[" + m + "]"))
            for m in re.findall(r"Received output: \[([^\]]*)\]", text)]
n = min(len(expected), len(received))
labels = np.array([int(np.argmax(e)) for e in expected[:n]])
preds  = np.array([int(np.argmax(r)) for r in received[:n]])
conf   = np.array([float(np.max(r)) for r in received[:n]])
ok     = labels == preds
print(f"{ok.sum()}/{n} correct")
for i in np.where(~ok)[0]:
    print(f"  iteration {i+1}: label {labels[i]} predicted {preds[i]} (score {conf[i]:.3f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})

# Left: confidence of the predicted class for each image
x = np.arange(1, n + 1)
ax1.bar(x[ok],  conf[ok],  color="#4C78A8", width=0.8, label="correct")
if (~ok).any():
    ax1.bar(x[~ok], conf[~ok], color="#E45756", width=0.8, label="wrong")
for i in np.where(~ok)[0]:
    ax1.annotate(f"{labels[i]}→{preds[i]}", (x[i], conf[i]), xytext=(0, 6),
                 textcoords="offset points", ha="center", fontsize=10, fontweight="bold", color="#E45756",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
ax1.set_xlim(0, n + 1)
ax1.set_ylim(0, 1.15)
ax1.set_xlabel("Test image (iteration)")
ax1.set_ylabel("Score of the predicted class")
ax1.set_title(f"{title}: {ok.sum()}/{n} correct")
ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
ax1.spines[["top", "right"]].set_visible(False)

# Right: confusion matrix over the n images
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(labels, preds):
    cm[t, p] += 1
ax2.imshow(cm, cmap="Blues")
for t in range(10):
    for p in range(10):
        if cm[t, p]:
            ax2.text(p, t, cm[t, p], ha="center", va="center", fontsize=8,
                     color="white" if cm[t, p] > cm.max() / 2 else "black")
ax2.set_xticks(range(10)); ax2.set_yticks(range(10))
ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")
ax2.set_title("Confusion matrix")

plt.tight_layout()
plt.savefig(out_path, dpi=150)
print("Saved", out_path)
