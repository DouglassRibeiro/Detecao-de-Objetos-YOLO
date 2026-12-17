# Vegetables-Fruits Detection.v5-5.0.yolo26<br><br>

## YOLO26:

![print roboflow.com](docs/image/roboflow%20vegetables%20fruits.png)

## script temporario para inspecionar:
1. O conteúdo de `data.yaml`
2. Quantas imagens existem em cada *split*.
3. Se há arquivos `.txt` faltando, vazios ou coordenadas fora do intervalo normalizado `[0.0, 1.0]`.

[scripts/audit_dataset01.py](scripts/audit_dataset01.py)

```python
Classes declaradas (nc=10): {0: 'apple', 1: 'banana', 2: 'carrot', 3: 'cucumber', 4: 'lemon', 5: 'onion', 6: 'orange', 7: 'pepper', 8: 'potato', 9: 'tomato'}
=== TRAIN ===
Imagens: 34976 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 3758
  [0] apple: 12790 instâncias
  [1] banana: 698 instâncias
  [2] carrot: 4350 instâncias
  [3] cucumber: 22896 instâncias
  [4] lemon: 7503 instâncias
  [5] onion: 5814 instâncias
  [6] orange: 9304 instâncias
  [7] pepper: 52 instâncias
  [8] potato: 5954 instâncias
  [9] tomato: 3424 instâncias

=== VALID ===
Imagens: 2371 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 362
  [0] apple: 1342 instâncias
  [1] banana: 28 instâncias
  [2] carrot: 162 instâncias
  [3] cucumber: 1209 instâncias
  [4] lemon: 255 instâncias
  [5] onion: 411 instâncias
  [6] orange: 980 instâncias
  [7] pepper: 0 instâncias
  [8] potato: 748 instâncias
  [9] tomato: 143 instâncias

=== TEST ===
Imagens: 982 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 229
  [0] apple: 730 instâncias
  [1] banana: 18 instâncias
  [2] carrot: 84 instâncias
  [3] cucumber: 527 instâncias
  [4] lemon: 104 instâncias
  [5] onion: 143 instâncias
  [6] orange: 538 instâncias
  [7] pepper: 0 instâncias
  [8] potato: 22 instâncias
  [9] tomato: 80 instâncias
```

- ↑ Papper 0 e outros valores provavelmente fora da escala apontam problemas de saída.
  - Nisso foi encontrado coordenadas invalidas mais não fora de escala
    - [scripts/coord_invalid_train.py](scripts/coord_invalid.py)
    - Linhas invalidas tendo 229 em valid, 362 em train além de 3758 em test, mesmo assim com segmentos normais e possuindo caixas dentro do padrão, tendo vários pares de coordenadas (x, y) após o ID da classe
      - Apesar de misturadas com limitadores de caixas possuem seu padrão de 5 valores (classe cx cy w h)
