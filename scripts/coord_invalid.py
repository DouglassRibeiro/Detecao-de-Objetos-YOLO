from pathlib import Path

split_dir = Path("projeto/Vegetables-Fruits Detection.v5-5.0.yolo26/test")
labels_dir = split_dir / "labels"
invalid_format = []
quant = 0

for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = ln.strip().split()
        if len(parts) != 5:
            quant += 1
            continue

print(f'\nPartes fora do padrão: {quant}') 


for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        clean_ln = ln.strip()
        if not clean_ln:
            continue 

        parts = clean_ln.split()
        if len(parts) != 5:
            invalid_format.append((txt_path.name, idx, len(parts), clean_ln))
            continue

print('\nPrimeiras 10 ocorrências:')
for fname, line_num, col_count, raw_text in invalid_format[:10]:
    print(f"\n  {fname} (linha {line_num}, {col_count} colunas): {raw_text}")
    
print(f"\n= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =")

split_dir = Path("projeto/Vegetables-Fruits Detection.v5-5.0.yolo26/train")
labels_dir = split_dir / "labels"
invalid_format.clear()
quant = 0

for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = ln.strip().split()
        if len(parts) != 5:
            quant += 1
            continue

print(f'\nPartes fora do padrão: {quant}') 


for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        clean_ln = ln.strip()
        if not clean_ln:
            continue 

        parts = clean_ln.split()
        if len(parts) != 5:
            invalid_format.append((txt_path.name, idx, len(parts), clean_ln))
            continue


print('\nPrimeiras 10 ocorrências:')
for fname, line_num, col_count, raw_text in invalid_format[:10]:
    print(f"\n  {fname} (linha {line_num}, {col_count} colunas): {raw_text}")

print(f"\n= = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = =")

split_dir = Path("projeto/Vegetables-Fruits Detection.v5-5.0.yolo26/valid")
labels_dir = split_dir / "labels"
invalid_format.clear()
quant = 0

for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = ln.strip().split()
        if len(parts) != 5:
            quant += 1
            continue

print(f'\nPartes fora do padrão: {quant}') 


for txt_path in labels_dir.glob("*.txt"):
    for idx, ln in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        clean_ln = ln.strip()
        if not clean_ln:
            continue 

        parts = clean_ln.split()
        if len(parts) != 5:
            invalid_format.append((txt_path.name, idx, len(parts), clean_ln))
            continue


print('\nPrimeiras 10 ocorrências:')
for fname, line_num, col_count, raw_text in invalid_format[:10]:
    print(f"\n  {fname} (linha {line_num}, {col_count} colunas): {raw_text}")

