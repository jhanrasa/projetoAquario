from pathlib import Path
from ultralytics import YOLO

def main():
    # 1. Configurar caminhos do projeto
    PROJECT_ROOT = Path(__file__).resolve().parent
    MODEL_PATH = PROJECT_ROOT / "models" / "modelo_aquario.pt"
    
    # Vídeo fornecido pelo usuário
    VIDEO_PATH = Path(r"C:\Users\jean\Downloads\dd\YTDown_YouTube_Sinfonia-de-Cores-Peixes-Tropicais-do-Re_Media_nJs9HaBH0Zw_001_1080p.mp4")

    print("=" * 60)
    print("🎥 DETECTOR DE PEIXES EM VÍDEO 🐠")
    print(f"• Raiz do projeto: {PROJECT_ROOT}")
    print(f"• Modelo: {MODEL_PATH}")
    print(f"• Vídeo original: {VIDEO_PATH}")
    print("=" * 60)

    # 2. Verificar se o modelo e o vídeo existem
    if not MODEL_PATH.exists():
        print(f"⚠️ Erro: O modelo treinado não foi encontrado em: {MODEL_PATH}")
        print("Certifique-se de que o treinamento foi concluído com sucesso.")
        return

    if not VIDEO_PATH.exists():
        print(f"⚠️ Erro: O arquivo de vídeo não foi encontrado no caminho especificado:")
        print(f"  {VIDEO_PATH}")
        print("Por favor, verifique se o arquivo está no local correto.")
        return

    # 3. Carregar o modelo YOLOv8 treinado
    print("\n[1/2] Carregando o modelo customizado...")
    model = YOLO(str(MODEL_PATH))

    # 4. Executar a predição no vídeo
    print("\n[2/2] Processando o vídeo e aplicando detecções...")
    print("Isso pode levar algum tempo dependendo do tamanho do vídeo e do hardware...\n")
    
    results = model.predict(
        source=str(VIDEO_PATH),
        save=True,          # Salva o vídeo com as caixas delimitadoras desenhadas
        conf=0.25,          # Limiar de confiança para detecção (25%)
        project=str(PROJECT_ROOT / "runs"),
        name="clips_processados",
        exist_ok=True       # Sobrescreve/salva na mesma pasta se já existir
    )

    # O YOLO salva os resultados em runs/detect/clips_processados
    save_dir = PROJECT_ROOT / "runs" / "clips_processados"
    print("\n" + "=" * 60)
    print("✨ DETECÇÃO CONCLUÍDA COM SUCESSO! 🎉")
    print(f"• O vídeo processado foi salvo na pasta:")
    print(f"  {save_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
