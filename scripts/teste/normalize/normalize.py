from pathlib import Path
import shutil
import yaml

SRC_DIR = Path("projeto/Vegetables-Fruits Detection.v5-5.0.yolo26")
DST_DIR = Path("projeto/dataset_yolo26_preparado")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def polygon_to_bbox(parts: list[str]) -> tuple[int, float, float, float, float] | None:
    """Converte 'cls x1 y1 x2 y2 ...' em 'cls cx cy w h' normalizados em [0, 1]."""
    if len(parts) < 7 or len(parts) % 2 == 0:
        return None
    cls_id = int(float(parts[0]))
    coords = [float(v) for v in parts[1:]]
    xs = [min(1.0, max(0.0, v)) for v in coords[0::2]]
    ys = [min(1.0, max(0.0, v)) for v in coords[1::2]]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0.0 or h <= 0.0:
        return None
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    return cls_id, cx, cy, w, h


def normalize_line(raw_line: str, convert_polygons: bool) -> str | None:
    parts = raw_line.strip().split()
    if not parts:
        return None
    if len(parts) == 5:
        cls_id = int(float(parts[0]))
        cx, cy, w, h = [min(1.0, max(0.0, float(v))) for v in parts[1:]]
        if w <= 0.0 or h <= 0.0:
            return None
        return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
    if convert_polygons:
        converted = polygon_to_bbox(parts)
        if converted is None:
            return None
        cls_id, cx, cy, w, h = converted
        return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
    return None


def prepare_dataset(src_dir: Path, dst_dir: Path, convert_polygons: bool = False) -> None:
    for split in ["train", "valid", "test"]:
        split_src = src_dir / split
        if not split_src.exists():
            continue
        img_src_dir = split_src / "images" if (split_src / "images").exists() else split_src
        lbl_src_dir = split_src / "labels" if (split_src / "labels").exists() else split_src
        img_dst_dir = dst_dir / split / "images"
        lbl_dst_dir = dst_dir / split / "labels"
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)

        for img_path in img_src_dir.rglob("*"):
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            txt_path = lbl_src_dir / f"{img_path.stem}.txt"
            if not txt_path.exists():
                continue
            valid_lines = []
            for ln in txt_path.read_text(encoding="utf-8").splitlines():
                out_ln = normalize_line(ln, convert_polygons=convert_polygons)
                if out_ln:
                    valid_lines.append(out_ln)
            if not valid_lines:
                continue
            shutil.copy2(img_path, img_dst_dir / img_path.name)
            (lbl_dst_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(valid_lines) + "\n", encoding="utf-8"
            )

    yaml_src = src_dir / "data.yaml"
    if yaml_src.exists():
        cfg = yaml.safe_load(yaml_src.read_text(encoding="utf-8"))
        cfg["path"] = str(dst_dir.resolve())
        cfg["train"] = "train/images"
        cfg["val"] = "valid/images"
        if (dst_dir / "test" / "images").exists():
            cfg["test"] = "test/images"
        (dst_dir / "data.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )


if __name__ == "__main__":
    prepare_dataset(SRC_DIR, DST_DIR, convert_polygons=False)