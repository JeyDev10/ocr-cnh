import os
import re
import sys
import json
import types
import importlib.machinery
import torch
import warnings
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, PretrainedConfig

# Stub para flash_attn — o código remoto do Florence-2 declara essa dependência
# mas não a usa em ambientes sem GPU. Injeta módulos vazios se não estiver instalado.
# __spec__ precisa ser definido explicitamente para importlib.util.find_spec() não rejeitar.
if 'flash_attn' not in sys.modules:
    _fa = types.ModuleType('flash_attn')
    _fa.__version__ = '2.5.8'
    _fa.__spec__ = importlib.machinery.ModuleSpec('flash_attn', None, is_package=True)
    _fa.flash_attn_func = lambda *a, **k: None
    _fa.flash_attn_varlen_func = lambda *a, **k: None
    sys.modules['flash_attn'] = _fa

    _bp = types.ModuleType('flash_attn.bert_padding')
    _bp.__spec__ = importlib.machinery.ModuleSpec('flash_attn.bert_padding', None)
    _bp.index_first_axis = lambda t, i: t[i]
    _bp.pad_input = lambda h, i, b, s: (h, i, b, s)
    _bp.unpad_input = lambda s, i: s
    sys.modules['flash_attn.bert_padding'] = _bp

warnings.filterwarnings("ignore")

# Patch necessário para compatibilidade com alguns checkpoints salvos
setattr(PretrainedConfig, "forced_bos_token_id", None)

# --- CONFIGURAÇÕES ---
PASTA_MODELO = "./modelo_cnh_final"
IMAGE_SIZE   = 768

# Validações de formato por campo: garante que o conteúdo extraído faz sentido,
# não apenas que a chave existe no JSON.
VALIDACOES_CNH = {
    "nome":       re.compile(r"[A-Za-zÀ-ÿ]+\s+[A-Za-zÀ-ÿ]+"),  # ao menos dois nomes com letras
    "nascimento": re.compile(r"\d{2}/\d{2}/\d{4}"),              # data DD/MM/AAAA
    "identidade": re.compile(r"\d{5,}"),                          # ao menos 5 dígitos
    "cpf":        re.compile(r"\d{3}\.\d{3}\.\d{3}-\d{2}"),      # formato xxx.xxx.xxx-xx
}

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

def _score_resultado(texto):
    """Pontua: +1 por campo presente, +1 por campo com formato válido. Máx = 8."""
    try:
        dados = json.loads(texto)
    except Exception:
        return 0
    score = 0
    for campo, regex in VALIDACOES_CNH.items():
        valor = str(dados.get(campo, ""))
        if valor and valor != "None":
            score += 1
            if regex.search(valor):
                score += 1
    return score

def _inferir(image, model, processor):
    """Roda uma inferência em uma imagem PIL já convertida para RGB."""
    img = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    inputs = processor(text="<EXTRAIR_CNH>", images=img, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3,
        )
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

def extrair_dados(image):
    """Recebe objeto PIL Image. Tenta auto-rotação se a orientação estiver incorreta."""
    model, processor = carregar_modelo()

    if image.mode != "RGB":
        image = image.convert("RGB")

    melhor_resultado = None
    melhor_score = -1

    # Testa rotações em ordem de probabilidade: normal → vertical direita → vertical esquerda → invertida
    for graus in [0, 90, 270, 180]:
        img_rot = image.rotate(graus, expand=True) if graus != 0 else image
        resultado = _inferir(img_rot, model, processor)
        score = _score_resultado(resultado)

        if score > melhor_score:
            melhor_score = score
            melhor_resultado = resultado

        if score == len(VALIDACOES_CNH) * 2:  # todos os campos presentes e com formato válido
            break

    return melhor_resultado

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