from collections import Counter
from pathlib import Path
import yaml

DATASET_DIR = Path("projeto/Vegetables-Fruits Detection.v5-5.0.yolo26")  # ajuste para sua pasta local
yaml_path = DATASET_DIR / "data.yaml"

with yaml_path.open("r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

names = data.get("names", {})
if isinstance(names, list):
    id_to_name = {i: n for i, n in enumerate(names)}
else:
    id_to_name = {int(k): v for k, v in names.items()}

print(f"Classes declaradas (nc={data.get('nc')}): {id_to_name}\n")

img_exts = {".jpg", ".jpeg", ".png", ".webp"}

for split in ["train", "valid", "test"]:
    split_dir = DATASET_DIR / split
    if not split_dir.exists():
        print(f"[{split}] pasta não encontrada")
        continue

    # Roboflow geralmente organiza como split/images e split/labels
    images_dir = split_dir / "images" if (split_dir / "images").exists() else split_dir
    labels_dir = split_dir / "labels" if (split_dir / "labels").exists() else split_dir

    images = [p for p in images_dir.rglob("*") if p.suffix.lower() in img_exts]
    class_counts = Counter()
    missing_txt = 0
    empty_txt = 0
    bad_coords = 0

    for img_path in images:
        txt_path = labels_dir / f"{img_path.stem}.txt"
        if not txt_path.exists():
            missing_txt += 1
            continue

        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_txt += 1
            continue

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                bad_coords += 1
                continue
            cls_id = int(float(parts[0]))
            vals = [float(x) for x in parts[1:]]
            if any(v < 0.0 or v > 1.0 for v in vals):
                bad_coords += 1
            class_counts[cls_id] += 1

    print(f"=== {split.upper()} ===")
    print(f"Imagens: {len(images)} | Sem .txt: {missing_txt} | .txt vazio: {empty_txt} | Coordenadas inválidas: {bad_coords}")
    for cls_id, cls_name in sorted(id_to_name.items()):
        print(f"  [{cls_id}] {cls_name}: {class_counts[cls_id]} instâncias")
    print()