import os
import sys
import numpy as np
import onnxruntime as ort

MODEL_PATH = os.environ.get("ONNX_MODEL", "rfdetr-small.onnx")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

raw = sys.stdin.buffer.read()
x = np.frombuffer(raw, dtype=np.float32).reshape(1, 3, 512, 512)
dets, labels = session.run(None, {"input": x})

sys.stdout.buffer.write(dets.astype(np.float32).tobytes() + labels.astype(np.float32).tobytes())
