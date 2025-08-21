# detect_debug.py
import sys, cv2
from pathlib import Path
from insightface.app import FaceAnalysis

img_path = sys.argv[1]
bundle   = sys.argv[2] if len(sys.argv) > 2 else "antelopev2"
root     = sys.argv[3] if len(sys.argv) > 3 else "weights"

img = cv2.imread(img_path)
if img is None:
    raise SystemExit(f"Не смог открыть {img_path}")

app = FaceAnalysis(name=bundle, root=root)
# ↓ смягчим порог и сделаем крупный размер входа
app.prepare(ctx_id=-1, det_size=(1280,1280), det_thresh=0.3)

def detect_and_draw(im, tag):
    faces = app.get(im)
    vis = im.copy()
    for f in faces:
        x1,y1,x2,y2 = f.bbox.astype(int)
        cv2.rectangle(vis,(x1,y1),(x2,y2),(0,255,0),2)
    out = Path(f"out_debug/selfie_{tag}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    print(f"{tag}: faces={len(faces)} -> {out}")
    return len(faces)

# пробуем 0/90/270
c0 = detect_and_draw(img, "r0")
c1 = detect_and_draw(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "r90")
c2 = detect_and_draw(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "r270")
print("RESULT:", c0, c1, c2)
