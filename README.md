# 🪪 OCR de CNH com Florence-2

Este projeto utiliza o modelo Florence-2 da Microsoft (via Hugging Face) para realizar Extração de Informações (OCR Estruturado) em imagens da Carteira Nacional de Habilitação (CNH) brasileira. Ele inclui um back-end de inferência em PyTorch e uma interface Web interativa construída com Streamlit.

## 🤖 Como este projeto foi construído

A concepção deste projeto envolveu um pipeline completo de Engenharia de Machine Learning, contando com o suporte de Inteligência Artificial para estruturação e otimização do código:

1. **Geração de Dados Sintéticos (Sim2Real):** Para superar o desafio da falta de dados reais, foi criado um script que gera milhares de CNHs fictícias e aplica um "motor de caos" (via `Albumentations`). Isso adicionou ruídos do mundo real às imagens, como sombras, desfoque de movimento, mudanças de perspectiva e compressão de WhatsApp, preparando o modelo para cenários adversos.
2. **Fine-Tuning Avançado:** O modelo base `microsoft/Florence-2-large` foi treinado utilizando uma GPU A100 no Google Colab Pro. O treinamento ajustou a rede neural para focar na estrutura do documento e extrair os dados principais diretamente no formato JSON.
3. **Desenvolvimento da Interface:** O front-end foi projetado de forma desacoplada do motor de extração, utilizando Streamlit e controle de estado em memória para uma experiência de usuário fluida, com suporte a reset dinâmico da tela.

## 🛠️ Tecnologias Utilizadas

- **Python 3**
- **PyTorch & Transformers (Hugging Face)**
- **Streamlit** (Interface Web)
- **Albumentations** (Data Augmentation e Simulação do Mundo Real)
- **Taskipy** (Gerenciador de scripts automatizados)
- **Pillow, einops e timm** (Processamento de Imagens e Visão Computacional)

---

## 📦 Observação sobre Arquivos Pesados

Devido ao limite de tamanho de arquivos do GitHub, os pesos da Inteligência Artificial (a pasta com os arquivos `.safetensors` e `.bin`) **não estão inclusos neste repositório**. Eles foram devidamente mapeados no arquivo `.gitignore` para não bloquear o repositório. Siga as instruções abaixo para realizar o download correto.

---

## 💡 Dica de Uso

O modelo apresenta melhor desempenho ao extrair dados de documentos CNH exportados pelo aplicativo oficial da CNH Digital.

---

## 🚀 Passo a Passo Completo para Execução (Setup Local)

Siga **rigorosamente** a ordem dos passos abaixo no seu terminal para configurar e executar o projeto com sucesso em qualquer sistema operacional.

### Passo 1: Clonar o repositório

Faça o clone do projeto para a sua máquina local e entre na pasta:

```bash
git clone https://github.com/JeyDev10/ocr-cnh
cd ocr-cnh
```
### Passo 2: Baixar o Arquivo do Modelo

Para que a IA funcione, é obrigatório baixar os "cérebros" do modelo treinado que não vieram no repositório.

Para realizar o download do arquivo `.zip` com os pesos do modelo [clique aqui](https://drive.google.com/file/d/1QVnei7cclPT7SjREm2mbOmw0lVwd2Seu/view?usp=sharing).

Extraia o conteúdo baixado na raiz do projeto clonado.

Confirme se a pasta descompactada está com o nome exato de `modelo_cnh_final`.

### Passo 3: Criar o Ambiente Virtual

Na raiz do repositório, crie um ambiente isolado para instalar as dependências do Python sem conflitos com o seu computador:

```bash
python -m venv env
```

### Passo 4: Ativar o Ambiente Virtual

Ative o ambiente criado de acordo com o seu Sistema Operacional:

**Windows (Prompt de Comando, PowerShell ou VS Code):**

```bash
.\env\Scripts\activate
```

**Linux ou macOS:**

```bash
source env/bin/activate
```

> Você saberá que deu certo quando o prefixo `(env)` aparecer no começo da linha de comando do seu terminal.

### Passo 5: Instalar as Dependências

Com o ambiente ativado e a pasta do modelo extraída (`modelo_cnh_final`), instale todas as bibliotecas necessárias:

```bash
pip install -r requirements.txt
```

### Passo 6: Rodar o Projeto (Comandos do Taskipy)

O ecossistema deste projeto utiliza a biblioteca `taskipy` para simplificar a inicialização. Sempre que quiser trabalhar no projeto ou abri-lo, garanta que o ambiente virtual está ativado (Passo 4) e utilize um dos comandos de execução abaixo:

**Iniciando a Interface Web:**

Este comando sobe o servidor do Streamlit e abre a aplicação visual automaticamente no seu navegador padrão (geralmente na porta `http://localhost:8501`).

```bash
task run
```

**Testando o Back-end no Terminal:**

Executa a inferência de forma pura pelo terminal, chamando o arquivo `extrator_cnh.py`. Útil para desenvolvedores que querem analisar logs, debugar erros ou verificar o tempo bruto de resposta da IA sem carregar componentes visuais.

```bash
task teste
```