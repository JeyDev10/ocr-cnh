import cv2
import json
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from faker import Faker
import albumentations as A

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker('pt_BR')
Faker.seed(SEED)

TEMPLATE_PATH = "template_cnh.jpg"
OUTPUT_DIR = "dataset"
TOTAL_IMAGENS = 2500

# Fontes proporcionais para texto (nome, nascimento)
FONTS_TEXTO  = ["arial.ttf", "tahoma.ttf", "verdana.ttf"]
# Fontes monoespaçadas para números (RG, CPF) — dígitos mais distintos
FONTS_NUMERO = ["cour.ttf", "lucon.ttf", "consola.ttf"]

os.makedirs(f"{OUTPUT_DIR}/imagens", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/gabaritos", exist_ok=True)

augmentations = A.Compose([
    A.Perspective(scale=(0.03, 0.10), p=0.7),
    A.Affine(scale=(0.8, 0.98), rotate=(-8, 8), shear=(-3, 3), p=0.8),
    A.RandomShadow(p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.5),
    A.MotionBlur(blur_limit=5, p=0.2),
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
    A.GaussNoise(p=0.2),
    A.ImageCompression(quality_range=(50, 85), p=0.5)
])

ORGAOS_EMISSORES = ["SSP", "PC", "DETRAN", "SESP", "SEDS", "SESED"]

# Cidades reais mais comuns — reduz alucinações de nomes inventados
CIDADES_COMUNS = [
    "São Paulo", "Rio de Janeiro", "Belo Horizonte", "Salvador", "Fortaleza",
    "Manaus", "Curitiba", "Recife", "Porto Alegre", "Belém", "Goiânia",
    "Guarulhos", "Campinas", "São Luís", "Maceió", "Natal", "Teresina",
    "Campo Grande", "João Pessoa", "Contagem", "Uberlândia", "Aracaju",
    "Feira de Santana", "Cuiabá", "Joinville", "Florianópolis", "São Bernardo do Campo",
    "Santo André", "Osasco", "Sorocaba", "Ribeirão Preto", "Niterói",
    "Londrina", "Juiz de Fora", "Ananindeua", "Porto Velho", "Serra",
    "Macapá", "Mogi das Cruzes", "São José dos Campos", "Betim", "Olinda",
]

def gerar_cidade():
    # 70% cidades reais comuns, 30% Faker — equilíbrio entre precisão e variedade
    if random.random() < 0.7:
        return random.choice(CIDADES_COMUNS)
    return fake.city()

def gerar_dados_cnh():
    data_nasc = fake.date_of_birth(minimum_age=18, maximum_age=70)
    try:
        start_habilitacao = data_nasc.replace(year=data_nasc.year + 18)
    except ValueError:
        start_habilitacao = data_nasc.replace(year=data_nasc.year + 18, day=28)
    data_emissao = fake.date_between(start_date=start_habilitacao, end_date="today")
    anos_validade = random.choice([5, 10])
    orgao = random.choice(ORGAOS_EMISSORES)
    estado = fake.state_abbr()
    return {
        "nome":       fake.name().upper(),
        "nascimento": f"{data_nasc.strftime('%d/%m/%Y')}, {gerar_cidade()}, {estado}",
        "identidade": f"{fake.rg()} {orgao} {estado}",
        "cpf":        fake.cpf(),
        "_habilitacao": data_emissao.strftime("%d/%m/%Y"),
        "_emissao":     data_emissao.strftime("%d/%m/%Y"),
        "_validade":    (data_emissao.replace(year=data_emissao.year + anos_validade, day=28)
                         if data_emissao.month == 2 and data_emissao.day == 29
                         else data_emissao.replace(year=data_emissao.year + anos_validade)).strftime("%d/%m/%Y"),
        "_registro":    str(random.randint(10000000, 99999999)),
    }

def carregar_fonte(lista, tamanho):
    for nome in lista:
        try:
            return ImageFont.truetype(nome, tamanho)
        except:
            continue
    return ImageFont.load_default()

def aplicar_espessura(img_cv2):
    escolha = random.choice(['normal', 'grosso', 'fino'])
    kernel = np.ones((2, 2), np.uint8)
    if escolha == 'grosso':
        return cv2.erode(img_cv2, kernel, iterations=1)
    elif escolha == 'fino':
        return cv2.dilate(img_cv2, kernel, iterations=1)
    return img_cv2

def adicionar_fundo_falso(img_cv2):
    top = bottom = random.randint(50, 200)
    left = right = random.randint(50, 200)
    cores_realistas = [
        [33,  67,  101],
        [43,  90,  139],
        [63,  133, 205],
        [220, 245, 245],
        [220, 220, 220],
        [140, 180, 200],
        [150, 150, 150],
    ]
    cor_fundo = random.choice(cores_realistas)
    img_com_borda = cv2.copyMakeBorder(img_cv2, top, bottom, left, right, cv2.BORDER_CONSTANT, value=cor_fundo)
    ruido = np.random.randint(-30, 30, img_com_borda.shape, dtype='int16')
    return np.clip(img_com_borda + ruido, 0, 255).astype('uint8')

def criar_imagem_cnh(id_img):
    img_pil = Image.open(TEMPLATE_PATH).convert("RGB")
    draw = ImageDraw.Draw(img_pil)

    # Tamanhos realistas por tipo de campo (range menor = menos distorção)
    tam_texto  = random.randint(14, 17)   # nome e nascimento
    tam_numero = random.randint(13, 16)   # identidade e cpf (monoespaçado)
    tam_extra  = random.randint(11, 13)   # campos secundários

    font_texto  = carregar_fonte(FONTS_TEXTO,  tam_texto)
    font_numero = carregar_fonte(FONTS_NUMERO, tam_numero)
    font_extra  = carregar_fonte(FONTS_NUMERO, tam_extra)

    dados = gerar_dados_cnh()

    # Campos principais
    draw.text((190, 205), dados["nome"],        font=font_texto,  fill=(30, 30, 30))
    draw.text((448, 258), dados["nascimento"],  font=font_texto,  fill=(30, 30, 30))
    draw.text((448, 368), dados["identidade"],  font=font_numero, fill=(30, 30, 30))
    draw.text((448, 422), dados["cpf"],         font=font_numero, fill=(30, 30, 30))

    # Campos extras
    draw.text((822, 205), dados["_habilitacao"], font=font_extra, fill=(30, 30, 30))
    draw.text((448, 314), dados["_emissao"],     font=font_extra, fill=(30, 30, 30))
    draw.text((628, 314), dados["_validade"],    font=font_extra, fill=(30, 30, 30))
    draw.text((638, 422), dados["_registro"],    font=font_extra, fill=(30, 30, 30))

    img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    img_cv2 = aplicar_espessura(img_cv2)
    img_cv2 = adicionar_fundo_falso(img_cv2)
    # 20% das imagens ficam sem augmentação — modelo aprende com imagens nítidas também
    if random.random() < 0.8:
        img_final = augmentations(image=img_cv2)["image"]
    else:
        img_final = img_cv2

    nome_base = f"cnh_v2_{id_img}"
    cv2.imwrite(f"{OUTPUT_DIR}/imagens/{nome_base}.jpg", img_final)

    dados_sufixo = {k: v for k, v in dados.items() if not k.startswith("_")}
    dados_jsonl = {
        "image":  f"imagens/{nome_base}.jpg",
        "prefix": "<EXTRAIR_CNH>",
        "suffix": json.dumps(dados_sufixo, ensure_ascii=False)
    }
    with open(f"{OUTPUT_DIR}/gabaritos/{nome_base}.json", "w", encoding="utf-8") as f:
        json.dump(dados_jsonl, f, ensure_ascii=False)

print("Gerando dataset SIM2REAL...")
linhas_jsonl = []

for i in range(TOTAL_IMAGENS):
    criar_imagem_cnh(i)
    with open(f"{OUTPUT_DIR}/gabaritos/cnh_v2_{i}.json", "r", encoding="utf-8") as f:
        linhas_jsonl.append(json.load(f))
    if i > 0 and i % 500 == 0:
        print(f"  {i}/{TOTAL_IMAGENS} imagens criadas...")

with open("dataset_cnh.jsonl", "w", encoding="utf-8") as f:
    for linha in linhas_jsonl:
        f.write(json.dumps(linha, ensure_ascii=False) + "\n")

print(f"Finalizado! {TOTAL_IMAGENS} imagens em: {OUTPUT_DIR}/imagens")
print(f"Arquivo 'dataset_cnh.jsonl' pronto para o Colab!")
