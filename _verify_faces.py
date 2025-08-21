# verify_faces.py
import argparse
from pathlib import Path
from typing import List, Optional
import cv2
from PIL import Image, ImageOps
import numpy as np
from insightface.app import FaceAnalysis

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32); b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)

def imread_exif(path: str) -> np.ndarray:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)  # учитываем EXIF Orientation
    im = im.convert("RGB")
    arr = np.array(im)                # RGB
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)  # в BGR под OpenCV

def pick_best_face(faces):
    if not faces: return None
    return sorted(
        faces,
        key=lambda f: ((f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), getattr(f, "det_score", 0.0)),
        reverse=True,
    )[0]

def draw_face(img: np.ndarray, face, out_path: Path) -> None:
    vis = img.copy()
    if face is not None:
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0,255,0), 2)
        if getattr(face, "kps", None) is not None:
            for (x, y) in face.kps.astype(int):
                cv2.circle(vis, (x, y), 2, (255,0,0), -1)
    cv2.imwrite(str(out_path), vis)

def crop_expand(img: np.ndarray, face, scale: float = 1.6) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(int)
    cx, cy = (x1+x2)//2, (y1+y2)//2
    bw, bh = int((x2-x1)*scale), int((y2-y1)*scale)
    x1n, y1n = max(0, cx-bw//2), max(0, cy-bh//2)
    x2n, y2n = min(w, cx+bw//2), min(h, cy+bh//2)
    return img[y1n:y2n, x1n:x2n].copy()

def rotate_img(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def autorotate_by_detection(app: FaceAnalysis, img: np.ndarray) -> np.ndarray:
    """Выбираем поворот 0/90/-90, где детекция даёт лучший score."""
    cands = [
        img,
        cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]
    best = img; best_score = -1.0
    for im in cands:
        faces = app.get(im)
        sc = max((getattr(f, "det_score", 0.0) for f in faces), default=-1.0)
        if sc > best_score:
            best_score = sc; best = im
    return best

def tiny_face(img: np.ndarray, face) -> bool:
    h, w = img.shape[:2]
    area = (face.bbox[2]-face.bbox[0])*(face.bbox[3]-face.bbox[1])
    return area < 0.025*(w*h)

def get_best_face_with_upscale(app: FaceAnalysis, img: np.ndarray) -> Optional[object]:
    faces = app.get(img)
    best = pick_best_face(faces)
    if best is None: return None
    if tiny_face(img, best):
        big = crop_expand(img, best, scale=1.9)
        faces2 = app.get(big)
        return pick_best_face(faces2) or best
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--selfie", required=True)
    ap.add_argument("--out", default="out_debug")
    ap.add_argument("--use-gpu", type=int, default=0)
    ap.add_argument("--det-size", type=int, nargs=2, default=[1280, 1280])
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--model-name", default="antelopev2")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--doc-angles", default="0,90,-90,10,-10")  # NEW: расширили углы
    ap.add_argument("--det-thresh", type=float, default=0.30)    # NEW: настраиваемый порог детектора
    ap.add_argument("--selfie-max-side", type=int, default=1600) # NEW: мягкий даунскейл селфи без поворота
    args = ap.parse_args()

    out_dir = Path(args.out); ensure_dir(out_dir)

    # root должен содержать models/<bundle>
    root = Path(args.weights_dir)
    assert (root / "models" / args.model_name).exists(), \
        f"Ожидаю веса в {root/'models'/args.model_name}"

    ctx_id = 0 if args.use_gpu else -1
    app = FaceAnalysis(name=args.model_name, root=str(root))
    # NEW: детектор делаем чуточку “мягче” через det_thresh (по умолчанию 0.30)
    app.prepare(ctx_id=ctx_id, det_size=tuple(args.det_size), det_thresh=args.det_thresh)  # NEW

    # --- Читаем изображения ---
    doc = imread_exif(args.doc); selfie = imread_exif(args.selfie)

    if doc is None or selfie is None:
        raise RuntimeError("Не удалось загрузить --doc/--selfie")

    # --- ВАЖНО: крутим ТОЛЬКО ДОКУМЕНТ ---
    # авто-ротейт документа по детекции
    doc = autorotate_by_detection(app, doc)  # оставляем
    # далее ещё попробуем перечисленные углы (0,90,-90,...) в цикле ниже

    # --- СЕЛФИ НЕ ПОВОРАЧИВАЕМ ---
    # но, если селфи слишком большое, мягко уменьшим (без поворота), чтобы детектор стабильно сработал
    h, w = selfie.shape[:2]                            # NEW
    scale = float(args.selfie_max_side) / max(h, w)    # NEW
    if scale < 1.0:                                    # NEW
        selfie = cv2.resize(selfie, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)  # NEW

    # Детекция на селфи “как есть“ (без поворота)
    faces_selfie = app.get(selfie)
    best_selfie = pick_best_face(faces_selfie)
    draw_face(selfie, best_selfie, out_dir / "selfie_det.jpg")
    if best_selfie is None:
        print("❌ На селфи лицо не найдено (без поворота)."); return  # оставляем ранний выход

    emb_selfie = best_selfie.normed_embedding

    # --- Документ: перебор углов + апскейл-кроп для мелких лиц ---
    angles: List[float] = [float(x) for x in args.doc_angles.split(",") if x.strip()]
    best_score, best_doc, best_img = -1.0, None, None
    for ang in angles:
        img = rotate_img(doc, ang) if abs(ang) > 1e-3 else doc
        face = get_best_face_with_upscale(app, img)
        if face is None:
            continue
        s = cosine_sim(face.normed_embedding, emb_selfie)
        if s > best_score:
            best_score, best_doc, best_img = s, face, img

    draw_face(best_img if best_img is not None else doc, best_doc, out_dir / "doc_det.jpg")
    if best_doc is None:
        print("❌ На документе лицо не найдено."); return

    verdict = "✅ MATCH" if best_score >= args.threshold else "❌ NO MATCH"
    print(f"Cosine(best): {best_score:.4f} | Threshold: {args.threshold:.2f} | {verdict}")

    with open(out_dir / "report.txt", "w", encoding="utf-8") as f:
        f.write(f"Документ: {args.doc}\n")
        f.write(f"Селфи:   {args.selfie}\n")
        f.write(f"Bundle:  {args.model_name}\n")
        f.write(f"Weights: {root.resolve()}\n")
        f.write(f"DetSize: {tuple(args.det_size)}\n")
        f.write(f"DetThresh: {args.det_thresh}\n")        # NEW
        f.write(f"SelfieMaxSide: {args.selfie_max_side}\n")  # NEW
        f.write(f"Angles:  {angles}\n")
        f.write(f"Cosine(best): {best_score:.4f}\n")
        f.write(f"Threshold: {args.threshold:.2f}\n")
        f.write(f"Verdict: {verdict}\n")

if __name__ == "__main__":
    main()
