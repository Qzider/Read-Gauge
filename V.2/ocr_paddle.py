import sys
import json
import cv2
import numpy as np
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)

def main():
    img_bytes = sys.stdin.buffer.read()
    if not img_bytes:
        print(json.dumps({"results": [], "error": "Empty image buffer"}))
        return

    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        print(json.dumps({"results": [], "error": "Failed to decode image"}))
        return

    result = ocr.ocr(img, cls=True)
    texts = []
    if result and result[0]:
        for line in result[0]:
            box = line[0]
            text, conf = line[1]
            texts.append({
                "text": text,
                "conf": round(float(conf), 4),
                "box": box
            })

    print(json.dumps({"results": texts}))

if __name__ == "__main__":
    main()
