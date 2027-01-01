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