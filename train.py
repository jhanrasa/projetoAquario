from pathlib import Path
import shutil
from ultralytics import YOLO, settings

def main():
    # 1. Configurar caminhos do projeto
    PROJECT_ROOT = Path(__file__).resolve().parent
    DATASET_YAML = PROJECT_ROOT / "meu_dataset" / "data.yaml"
    MODELS_DIR = PROJECT_ROOT / "models"
    RUNS_DIR = PROJECT_ROOT / "runs"

    # Criar pasta de modelos se não existir
    MODELS_DIR.mkdir(exist_ok=True)

    # Configurar pasta de resultados do YOLO
    settings.update({"runs_dir": str(RUNS_DIR)})

    print("=" * 60)
    print("🚀 INICIANDO TREINAMENTO CUSTOMIZADO DO YOLOv8 🐠")
    print(f"• Raiz do projeto: {PROJECT_ROOT}")
    print(f"• Dataset config: {DATASET_YAML}")
    print(f"• Pasta de modelos: {MODELS_DIR}")
    print(f"• Pasta de resultados: {RUNS_DIR}")
    print("=" * 60)

    # 2. Carregar o modelo base pré-treinado Nano
    print("\n[1/3] Carregando modelo base pré-treinado (yolov8n.pt)...")
    model = YOLO("yolov8n.pt")

    # 3. Iniciar o treinamento
    # Treinaremos com 5 epochs por padrão (ideal para testar em CPU)
    # imgsz=416 para ser rápido e batch=2
    epochs = 5
    imgsz = 416
    batch = 2
    name = "aquario_yolo"

    print(f"\n[2/3] Iniciando treinamento por {epochs} épocas...")
    print(f"• Resolução da imagem: {imgsz}x{imgsz}")
    print(f"• Batch size: {batch}")
    print("O modelo começará a analisar as imagens do aquário. Isso pode levar alguns minutos...\n")

    results = model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        exist_ok=True
    )

    # 4. Copiar o melhor modelo para a pasta models/
    print("\n[3/3] Finalizando o treinamento e organizando arquivos...")
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    final_model_path = MODELS_DIR / "modelo_aquario.pt"

    if best_weights.exists():
        shutil.copy(best_weights, final_model_path)
        print(f"\n✨ TREINAMENTO CONCLUÍDO COM SUCESSO! 🎉")
        print(f"• Resultados salvos em: {results.save_dir}")
        print(f"• Modelo final exportado para: {final_model_path}")
        print(f"• Agora você pode usar o modelo para fazer predições no notebook!")
    else:
        print("\n⚠️ O arquivo best.pt não foi encontrado. Verifique se o treinamento completou sem erros.")
    print("=" * 60)

if __name__ == "__main__":
    main()
