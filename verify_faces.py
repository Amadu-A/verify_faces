# verify_faces.py
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple, Any, Dict
import cv2
import numpy as np
from PIL import Image, ImageOps
from insightface.app import FaceAnalysis

# Python 3.11+: stdlib TOML reader
import tomllib


# ====================== Config ======================

def load_config(path: Path) -> Dict[str, Any]:
    """
    Загружает config.toml, возвращает плоский словарь с удобными ключами.
    Отсутствующие секции/ключи — не фатальны, подставим дефолты ниже.
    """
    if not path.exists():
        return {}

    with path.open("rb") as f:
        raw = tomllib.load(f)

    cfg: Dict[str, Any] = {}

    # bundle
    bundle = raw.get("bundle", {})
    cfg["model_name"] = bundle.get("model_name") or bundle.get("name")

    # paths
    paths = raw.get("paths", {})
    cfg["weights_dir"] = paths.get("weights_dir")

    # inputs
    inputs = raw.get("inputs", {})
    cfg["doc"] = inputs.get("doc")
    cfg["selfie"] = inputs.get("selfie")
    cfg["out"] = inputs.get("out")

    # settings
    settings = raw.get("settings", {})
    cfg["use_gpu"] = settings.get("use_gpu")
    cfg["det_size"] = settings.get("det_size")
    cfg["det_thresh"] = settings.get("det_thresh")
    cfg["doc_angles"] = settings.get("doc_angles")
    cfg["threshold"] = settings.get("threshold")

    return cfg


def merge_cli_overrides(base: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """
    Склеивает конфиг + CLI, где CLI имеет приоритет.
    Для параметров, которые не переданы в CLI (None), оставляем значения из base.
    """
    out = dict(base)

    def set_if(val, key):
        if val is not None:
            out[key] = val

    set_if(args.model_name, "model_name")
    set_if(args.weights_dir, "weights_dir")
    set_if(args.doc, "doc")
    set_if(args.selfie, "selfie")
    set_if(args.out, "out")
    set_if(args.use_gpu, "use_gpu")
    set_if(args.det_size, "det_size")
    set_if(args.det_thresh, "det_thresh")
    set_if(args.threshold, "threshold")
    set_if(args.doc_angles, "doc_angles")

    return out


# ====================== Utils ======================

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def imread_exif(path: str) -> np.ndarray:
    """Чтение изображения с учётом EXIF Orientation (без «угадываний» поворота)."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    im = im.convert("RGB")
    arr = np.array(im)              # RGB
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)  # в BGR под OpenCV

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32); b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)

def pick_best_face(faces):
    if not faces:
        return None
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
    """Расширенный кроп вокруг бокса (для очень маленьких лиц на документах)."""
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


# ================== Doc-specific filters ==================

def filter_doc_faces(
    faces,
    img_shape,
    min_area_frac: float = 0.003,    # >= 0.3% площади кадра
    border_frac: float = 0.06,       # игнорируем боксы у краёв (по 6% с каждой стороны)
    min_ar: float = 0.7,             # разумный aspect ratio (ширина/высота)
    max_ar: float = 1.6,
    prefer_bottom: bool = True       # мягкий бонус за нижнюю половину кадра
):
    H, W = img_shape[:2]
    area_img = W * H
    x_border = int(W * border_frac)
    y_border = int(H * border_frac)

    good = []
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        area = w * h
        ar = w / h

        # площадь
        if area < min_area_frac * area_img:
            continue
        # отступ от краёв
        if x1 < x_border or y1 < y_border or x2 > W - x_border or y2 > H - y_border:
            continue
        # форма бокса
        if not (min_ar <= ar <= max_ar):
            continue

        # мягкий бонус за нижнюю половину (где обычно расположено фото в развороте)
        bonus = 0.15 if ( ((y1 + y2) / 2) > H * 0.45 and prefer_bottom ) else 0.0

        # интегральный скор: площадь + детектор + бонус
        score = ((area / area_img) * 0.7 + getattr(f, "det_score", 0.0) * 0.3) + bonus
        good.append((score, f))

    if not good:
        return faces  # fallback — не ломаем пайплайн
    good.sort(key=lambda t: t[0], reverse=True)
    return [f for _, f in good]

def pick_best_doc_face(faces, img_shape):
    if not faces:
        return None
    filtered = filter_doc_faces(faces, img_shape)
    if not filtered:
        return None
    return sorted(
        filtered,
        key=lambda f: ((f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), getattr(f, "det_score", 0.0)),
        reverse=True,
    )[0]


# ====================== Main ======================

def parse_cli() -> argparse.Namespace:
    """CLI без required: всё можно взять из config.toml, а CLI — только override."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.toml", help="Путь к конфигу TOML")
    ap.add_argument("--doc")
    ap.add_argument("--selfie")
    ap.add_argument("--out")
    ap.add_argument("--use-gpu", type=int)
    ap.add_argument("--det-size", type=int, nargs=2)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--model-name")
    ap.add_argument("--weights-dir")
    ap.add_argument("--doc-angles")
    ap.add_argument("--det-thresh", type=float)
    ap.add_argument("--selfie-max-side", type=int)
    return ap.parse_args()


def coerce_config_types(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Приводим типы и подставляем дефолты для отсутствующих ключей."""
    out = dict(cfg)

    # defaults
    out.setdefault("model_name", "antelopev2")
    out.setdefault("weights_dir", "weights")
    out.setdefault("out", "out_dir")
    out.setdefault("use_gpu", 0)
    out.setdefault("det_size", [960, 960])
    out.setdefault("det_thresh", 0.30)
    out.setdefault("threshold", 0.60)
    out.setdefault("doc_angles", [0, 90, -90, 10, -10])
    out.setdefault("selfie_max_side", 1600)

    # det_size -> tuple[int, int]
    ds = out.get("det_size")
    if isinstance(ds, (list, tuple)) and len(ds) == 2:
        out["det_size"] = (int(ds[0]), int(ds[1]))
    elif isinstance(ds, str):
        parts = [p for p in ds.replace(",", " ").split() if p]
        if len(parts) == 2:
            out["det_size"] = (int(parts[0]), int(parts[1]))
        else:
            out["det_size"] = (960, 960)

    # doc_angles -> List[float]
    da = out.get("doc_angles")
    if isinstance(da, str):
        out["doc_angles"] = [float(x) for x in da.replace(";", ",").split(",") if x.strip()]
    elif isinstance(da, (list, tuple)):
        out["doc_angles"] = [float(x) for x in da]
    else:
        out["doc_angles"] = [0.0]

    # numbers
    out["use_gpu"] = int(out.get("use_gpu", 0))
    out["det_thresh"] = float(out.get("det_thresh", 0.30))
    out["threshold"] = float(out.get("threshold", 0.60))
    out["selfie_max_side"] = int(out.get("selfie_max_side", 1600))

    # sanity
    if out.get("doc") is None or out.get("selfie") is None:
        raise SystemExit(
            "Не заданы пути к изображениям. Укажите их в config.toml (inputs.doc/selfie) "
            "или передайте через CLI: --doc ... --selfie ..."
        )

    return out


def main():
    # 1) читаем CLI (без required)
    args = parse_cli()

    # 2) читаем config.toml
    cfg_file = Path(args.config)
    base_cfg = load_config(cfg_file)

    # 3) применяем CLI как override
    merged = merge_cli_overrides(base_cfg, args)

    # 4) приводим типы и подставляем дефолты
    C = coerce_config_types(merged)

    # 5) готовим выходную директорию
    out_dir = Path(C["out"]); ensure_dir(out_dir)

    # 6) проверим веса
    root = Path(C["weights_dir"])
    assert (root / "models" / C["model_name"]).exists(), \
        f"Ожидаю веса в {root/'models'/C['model_name']}"

    # 7) инициализация моделей
    ctx_id = 0 if C["use_gpu"] else -1
    app = FaceAnalysis(name=C["model_name"], root=str(root))
    app.prepare(ctx_id=ctx_id, det_size=C["det_size"], det_thresh=C["det_thresh"])

    # 8) читаем изображения (с EXIF-ориентацией)
    doc = imread_exif(C["doc"])
    selfie = imread_exif(C["selfie"])
    if doc is None or selfie is None:
        raise RuntimeError("Не удалось загрузить изображения (--doc/--selfie).")

    # 9) мягкий даунскейл селфи (без поворотов)
    sh, sw = selfie.shape[:2]
    scale = float(C["selfie_max_side"]) / max(sh, sw)
    if scale < 1.0:
        selfie = cv2.resize(selfie, (int(sw*scale), int(sh*scale)), interpolation=cv2.INTER_AREA)

    # --- детекция на селфи (как есть) ---
    faces_selfie = app.get(selfie)
    best_selfie = pick_best_face(faces_selfie)
    draw_face(selfie, best_selfie, out_dir / "selfie_det.jpg")
    if best_selfie is None:
        print("❌ На селфи лицо не найдено (без поворота).")
        return
    emb_selfie = best_selfie.normed_embedding

    # --- документ: перебор углов + двухпроходный детект + фильтры боксов ---
    best_score, best_doc, best_img = -1.0, None, None

    for ang in C["doc_angles"]:
        img = rotate_img(doc, ang) if abs(ang) > 1e-3 else doc

        # 1-й проход: построже (меньше мусора/фона)
        strict_thresh = max(0.35, C["det_thresh"])
        app.prepare(ctx_id=ctx_id, det_size=C["det_size"], det_thresh=strict_thresh)
        faces = app.get(img)
        face = pick_best_doc_face(faces, img.shape)

        # 2-й проход: базовый порог + осторожный апскейл
        if face is None:
            app.prepare(ctx_id=ctx_id, det_size=C["det_size"], det_thresh=C["det_thresh"])
            faces = app.get(img)
            face = pick_best_doc_face(faces, img.shape)
            if face is None:
                cand = pick_best_face(faces)
                if cand is not None:
                    big = crop_expand(img, cand, scale=1.9)
                    faces2 = app.get(big)
                    face = pick_best_doc_face(faces2, big.shape) or cand

        if face is None:
            continue

        s = cosine_sim(face.normed_embedding, emb_selfie)
        if s > best_score:
            best_score, best_doc, best_img = s, face, img

    draw_face(best_img if best_img is not None else doc, best_doc, out_dir / "doc_det.jpg")
    if best_doc is None:
        print("❌ На документе лицо не найдено.")
        return

    verdict = "✅ MATCH" if best_score >= C["threshold"] else "❌ NO MATCH"
    print(f"Cosine(best): {best_score:.4f} | Threshold: {C['threshold']:.2f} | {verdict}")

    with open(out_dir / "report.txt", "w", encoding="utf-8") as f:
        f.write(f"Документ: {C['doc']}\n")
        f.write(f"Селфи:   {C['selfie']}\n")
        f.write(f"Bundle:  {C['model_name']}\n")
        f.write(f"Weights: {root.resolve()}\n")
        f.write(f"DetSize: {C['det_size']}\n")
        f.write(f"DetThresh: {C['det_thresh']}\n")
        f.write(f"Angles:  {C['doc_angles']}\n")
        f.write(f"Cosine(best): {best_score:.4f}\n")
        f.write(f"Threshold: {C['threshold']:.2f}\n")
        f.write(f"Verdict: {verdict}\n")


if __name__ == "__main__":
    main()
