# YOLO26:

### No início foi estudado o dataset [Vegetables-Fruits Detection.v5-5.0.yolo26](https://universe.roboflow.com/lideiras-6pjhg/vegetables-fruits-detection/dataset/5) porém por diversas inconsistências o dataset principal foi alterado para [fruit-detector Computer Vision Model](https://universe.roboflow.com/mywork-xaxr2/fruit-detector-yahev/dataset/10) com 17517 imagens YOLO26 2024-08-19

![print roboflow.com](docs/image/fruit-detector%20-%20v10%202024-08-19%203%2008pm.png)

## script a se inspecionar:
1. O conteúdo de `data.yaml`
2. Quantas imagens existem em cada *split*.
3. Se há arquivos `.txt` faltando, vazios ou coordenadas fora do intervalo normalizado `[0.0, 1.0]`.

[scripts/teste/verefic/audit_dataset.py](scripts/teste/verefic/audit_dataset.py)

```python
Classes declaradas (nc=10): {0: 'Apple', 1: 'Banana', 2: 'Grape', 3: 'Lemon', 4: 'Mango', 5: 'Orange', 6: 'Peach', 7: 'Pear', 8: 'Pomegranate', 9: 'Strawberry'}

=== TRAIN ===
Imagens: 11650 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 0
  [0] Apple: 11069 instâncias
  [1] Banana: 6047 instâncias
  [2] Grape: 5190 instâncias
  [3] Lemon: 839 instâncias
  [4] Mango: 688 instâncias
  [5] Orange: 15588 instâncias
  [6] Peach: 605 instâncias
  [7] Pear: 961 instâncias
  [8] Pomegranate: 608 instâncias
  [9] Strawberry: 2118 instâncias

=== VALID ===
Imagens: 5012 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 1
  [0] Apple: 3109 instâncias
  [1] Banana: 1246 instâncias
  [2] Grape: 1378 instâncias
  [3] Lemon: 284 instâncias
  [4] Mango: 662 instâncias
  [5] Orange: 4622 instâncias
  [6] Peach: 479 instâncias
  [7] Pear: 108 instâncias
  [8] Pomegranate: 1098 instâncias
  [9] Strawberry: 1843 instâncias

=== TEST ===
Imagens: 1733 | Sem .txt: 0 | .txt vazio: 0 | Coordenadas inválidas: 0
  [0] Apple: 1258 instâncias
  [1] Banana: 831 instâncias
  [2] Grape: 863 instâncias
  [3] Lemon: 134 instâncias
  [4] Mango: 236 instâncias
  [5] Orange: 2383 instâncias
  [6] Peach: 31 instâncias
  [7] Pear: 117 instâncias
  [8] Pomegranate: 117 instâncias
  [9] Strawberry: 263 instâncias
```

- ↑ Provavelmente temos 1 problema de saída o qual não traz uma grande interferencia.
  - Nisso foi definida 1 coordenada invalida mais não fora de escala
    - [scripts/teste/verefic/coord_invalid.py](scripts/teste/verefic/coord_invalid.py)
    - Linhas invalidas tendo 11650 em TRAIN, 5012 em VALID além de 1733 em TEST, mesmo assim com segmentos normais e possuindo caixas dentro do padrão.
      - Praticamente todos possuem seu padrão de 5 valores (classe cx cy w h)

# train_yolo26n.py > .pt

## Teste YOLO com seus hiperparâmetros de configuração já definindo como o treino vai acontecer > `model.train(...`
## Com pré treinamento COCO - padrão no YOLO26

```python
from pathlib import Path
from ultralytics import YOLO # se for em no Windows por exemplo instale PyToch com cuda pra garantir que ele use a GPU


def main() -> None:
    data_yaml = Path("projeto/fruit detector.v5i.yolo26_preparado/data.yaml")
    model = YOLO("yolo26n.pt")  # ou "yolo26s.pt" se quiser testar um porte acima

    model.train(
        data=str(data_yaml.resolve()),
        epochs=30,      # épocas de treino
        imgsz=640,      # resolução em que a imagem entra na rede  
        batch=16,       # quantas imagens são processadas por vez na GPU
        device=0,       # no meu caso usei a GPU NVIDIA RTX 3050
        workers=4,      # processos paralelos
        project="runs/detect",
        name="yolo26_fruits_baseline",
        exist_ok=True,
    )

    metrics = model.val(data=str(data_yaml.resolve()), split="val") # O YOLO acaba cuidando do trabalho
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":  
    main()
```
<br> <br>
- O qual trouxe uma magem de acerto até que favoravel <br> <br>
![confusion_matrix_normalized.svg](docs/experimentos/baseline_v1_yolo26n_pt/dados/confusion_matrix_normalized.svg)
<br> <br>
- Mas preciso ver o por que de algumas confuções aparenteme obvias a nossa analise mais confusa nesse modelo <br> <br>
![val_batch1_pred.jpg](docs/experimentos/baseline_v1_yolo26n_pt/image_confusao/val_batch1_pred.jpg)

# train_yolo26s.py > .pt

## Testando um porte maior do modelo:

```python
from pathlib import Path
from ultralytics import YOLO # se for em no Windows por exemplo instale PyToch com cuda pra garantir que ele use a GPU


def main() -> None:
    data_yaml = Path("projeto/fruit detector.v5i.yolo26_preparado/data.yaml")
    model = YOLO("yolo26s.pt") 

    model.train(
        data=str(data_yaml.resolve()),
        epochs=30,      # épocas de treino
        imgsz=640,      # resolução em que a imagem entra na rede  
        batch=16,       # quantas imagens são processadas por vez na GPU
        device=0,       # no meu caso usei a GPU NVIDIA RTX 3050
        workers=4,      # processos paralelos
        project="runs/detect",
        name="yolo26_fruits_baseline",
        exist_ok=True,
    )

    metrics = model.val(data=str(data_yaml.resolve()), split="val") # O YOLO acaba cuidando do trabalho
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":  
    main()
```
<br> <br>
- Acabou trazendo uma margem de acerto sem tanta variação, melhorando mais muito pouco tendo seu tempo de treino triplicado <br> <br> 
![confusion_matrix_normalized.svg](docs/experimentos/baseline_v2_yolo26s_pt/dados/confusion_matrix_normalized.svg)
<br> <br>
- praticamente a confuções continua apesar de pequenas variações <br> <br>
![val_batch2_pred.jpg](docs/experimentos/baseline_v2_yolo26s_pt/image_confusao/val_batch2_pred.jpg)

<br><br>

# Também foi feito testes .yaml (pesos aleatórios, sem pré-treino COCO)

# train_yolo26n.py > .yaml

```python
from pathlib import Path
from ultralytics import YOLO # se for em no Windows por exemplo instale PyToch com cuda pra garantir que ele use a GPU


def main() -> None:
    data_yaml = Path("projeto/fruit detector.v5i.yolo26_preparado/data.yaml")
    model = YOLO("yolo26n.yaml") # .yaml < yolo26n sem pré treinamento
    
    model.train(
        data=str(data_yaml.resolve()),
        epochs=30,      # épocas de treino
        imgsz=640,      # resolução em que a imagem entra na rede  
        batch=16,       # quantas imagens são processadas por vez na GPU
        device=0,       # no meu caso usei a GPU NVIDIA RTX 3050
        workers=4,      # processos paralelos
        project="runs/detect",
        name="yolo26_fruits_baseline",
        exist_ok=True,
    )

    metrics = model.val(data=str(data_yaml.resolve()), split="val") # O YOLO acaba cuidando do trabalho
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":  
    main()
# yolo26s.pt possui mais parâmetros para absorver detalhes finos - tanto que é mais pesado  
```
<br> <br>
- Treinar a partir do .yaml (pesos aleatórios, sem pré-treino COCO) confirmou na prática exatamente o valor do transfer learning nesse dataset: o modelo levou praticamente o mesmo tempo de GPU, mas perdeu bastante desempenho geral e aumentou a confusão entre classes
. <br> <br> 
![confusion_matrix_normalized.svg](docs/experimentos/baseline_v3_yolo26n_yaml/dados/confusion_matrix_normalized.svg)
<br> <br>
- praticamente a confuções continua apesar de pequenas variações <br> <br>
![val_batch2_pred.jpg](docs/experimentos/baseline_v3_yolo26n_yaml/image_confusao/val_batch1_pred.jpg)
<br><br><br>


# train_yolo26n.py > .yaml

``` python
from pathlib import Path
from ultralytics import YOLO # se for em no Windows por exemplo instale PyToch com cuda pra garantir que ele use a GPU


def main() -> None:
    data_yaml = Path("projeto/fruit detector.v5i.yolo26_preparado/data.yaml")
    model = YOLO("yolo26n.yaml") # .yaml < yolo26n sem pré treinamento
    
    model.train(
        data=str(data_yaml.resolve()),
        epochs=30,      # épocas de treino
        imgsz=640,      # resolução em que a imagem entra na rede  
        batch=16,       # quantas imagens são processadas por vez na GPU
        device=0,       # no meu caso usei a GPU NVIDIA RTX 3050
        workers=4,      # processos paralelos
        project="runs/detect",
        name="yolo26_fruits_baseline",
        exist_ok=True,
    )

    metrics = model.val(data=str(data_yaml.resolve()), split="val") # O YOLO acaba cuidando do trabalho
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":  
    main()

# yolo26s.pt possui mais parâmetros para absorver detalhes finos - tanto que é mais pesado  
```

- Queda forte nas métricas: Sem os pesos do COCO, o mAP@50 caiu ~16,5 pontos percentuais no n (0.8007 → 0.6353) e ~13,4 pontos no s (0.8022 → 0.6678), e o mAP@50-95 despencou ainda mais. Em 30 épocas, a rede não teve tempo nem dados suficientes para aprender do zero bordas, texturas, iluminação e geometria que o pré-treino já trazia prontos.

<br>

- Surgimento de "acertos inéditos" e confusões bizarras: O modelo do zero errou até o que o pré-treinado acertava fácil - classificando maçãs como Peach 0.3, Grape 0.3 (nas folhas verdes!) e várias como Pomegranate. Ao mesmo tempo, na maçã alongada (linha 3, coluna 2), o yolo26n.yaml chutou Apple 0.7 onde os pré-treinados disseram Pomegranate 0.8/0.9 — isso acontece porque, estando ainda subtreinado (loss de classe bem mais alta), o modelo não fixou aquele viés específico de forma/cor ainda.


<br> <br>
- Posso até ter achado melhor no começo porém ficou explicito que virou uma bagunça <br> <br> 
![confusion_matrix_normalized.svg](docs/experimentos/baseline_v4_yolo26s_yaml/dados/confusion_matrix_normalized.svg)
<br> <br>
- praticamente a confuções continua apesar de pequenas variações <br> <br>
![val_batch2_pred.jpg](docs/experimentos/baseline_v4_yolo26s_yaml/image_confusao/val_batch2_pred.jpg)
<br><br><br>


<br>

- E apesar de um teste levando praticamente o mesmo tempo, não se da pra treinar do zero quando temos apenas ~11 mil imagens e 30 épocas disponíveis. (pesos pré-treinados do COCO continuam relevantes)




### Comparação direta dos 4 treinos (`30 épocas`, `imgsz=640`, `batch=16`)

| Modelo | Origem dos pesos | Tempo | Precision | Recall | mAP@50 (melhor) | mAP@50-95 (melhor) | val/cls_loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`yolo26n.pt`** | Pré-treinado (COCO) | 67,3 min | 0.7874 | 0.7513 | **0.8007** (ép. 28) | **0.6348** (ép. 28) | 0.9276 |
| **`yolo26s.pt`** | Pré-treinado (COCO) | 124,6 min | 0.7902 | 0.7543 | **0.8022** (ép. 29) | **0.6409** (ép. 29) | 0.8773 |
| **`yolo26n.yaml`** | Do zero (sem COCO) | 63,9 min | 0.6696 | 0.6041 | 0.6353 (ép. 30) | 0.4651 (ép. 30) | 1.3991 |
| **`yolo26s.yaml`** | Do zero (sem COCO) | 124,6 min | 0.6815 | 0.6322 | 0.6678 (ép. 28) | 0.5018 (ép. 30) | 1.2949 |
```