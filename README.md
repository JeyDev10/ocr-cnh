# 🪪 OCR de CNH com Florence-2

Este projeto utiliza o modelo Florence-2 da Microsoft (via Hugging Face) para realizar Extração de Informações (OCR Estruturado) em imagens da Carteira Nacional de Habilitação (CNH) brasileira. Ele inclui um back-end de inferência em PyTorch e uma interface Web interativa construída com Streamlit.

## 🛠️ Tecnologias Utilizadas
* Python 3
* PyTorch & Transformers (Hugging Face)
* Streamlit (Interface Web)
* Taskipy (Gerenciador de scripts)

## ⚙️ Como configurar o projeto (Setup Local)

Siga os passos abaixo no seu terminal para preparar o ambiente de desenvolvimento.

### 1. Crie o Ambiente Virtual
É recomendado isolar as dependências do projeto. Na raiz do repositório, rode:
```bash
python -m venv env