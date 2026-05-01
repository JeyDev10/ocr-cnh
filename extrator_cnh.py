import os
import torch
import warnings
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, PretrainedConfig

warnings.filterwarnings("ignore")

# Patch necessário para compatibilidade com alguns checkpoints salvos
setattr(PretrainedConfig, "forced_bos_token_id", None)

# --- CONFIGURAÇÕES ---
PASTA_MODELO       = "./modelo_cnh_final"
IMAGE_SIZE         = 768

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype  = torch.float16 if device == "cuda" else torch.float32

# Variáveis globais para segurar o modelo na memória do Streamlit
_model = None
_processor = None

def carregar_modelo():
    """Carrega o modelo uma única vez para não travar a interface Web."""
    global _model, _processor
    if _model is None:
        print(f"🚀 Iniciando em modo: {device.upper()}")
        print("⏳ Carregando modelo local...")
        try:
            _processor = AutoProcessor.from_pretrained(PASTA_MODELO, trust_remote_code=True)
            _model = AutoModelForCausalLM.from_pretrained(
                PASTA_MODELO,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="eager"
            ).to(device)
            _model.eval()
            print("✅ Modelo carregado com sucesso!")
        except Exception as e:
            import traceback
            print(f"\n❌ Erro ao carregar: {e}")
            traceback.print_exc()
            raise e
    return _model, _processor

def extrair_dados(image):
    """Agora recebe o objeto Image (PIL) diretamente da Web ou do terminal."""
    model, processor = carregar_modelo()

    # Garante que a imagem está em RGB antes de (opcionalmente) redimensionar
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)

    inputs = processor(text="<EXTRAIR_CNH>", images=image, return_tensors="pt").to(device, dtype)

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3,
        )

    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

# --- Execução local via Terminal ---
if __name__ == "__main__":
    IMAGEM_PARA_TESTAR = "cnh_test.jpeg"
    if os.path.exists(IMAGEM_PARA_TESTAR):
        print(f"\n🔍 Analisando: {IMAGEM_PARA_TESTAR}...")
        try:
            # Abre a imagem localmente e passa para a função
            imagem_local = Image.open(IMAGEM_PARA_TESTAR)
            resultado = extrair_dados(imagem_local)
            print("\n" + "=" * 50)
            print("📄 RESULTADO:")
            print("=" * 50)
            print(resultado)
            print("=" * 50)
        except Exception as e:
            import traceback
            print(f"❌ Erro na inferência: {e}")
            traceback.print_exc()
    else:
        print(f"⚠️ Imagem '{IMAGEM_PARA_TESTAR}' não encontrada na pasta.")