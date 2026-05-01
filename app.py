import streamlit as st
from PIL import Image
import json
import time

# Importa a sua função do script principal
from extrator_cnh import extrair_dados 

st.set_page_config(page_title="Leitor de CNH com IA", page_icon="🪪", layout="centered")

# --- Lógica de Reset (Callback de Alta Prioridade) ---
def limpar_tela():
    """Esta função roda antes da página recarregar, garantindo a limpeza."""
    st.session_state["uploader_key"] += 1

if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

st.title("🪪 OCR CNH - Florence 2")
st.write("Faça o upload de uma Carteira Nacional de Habilitação para extrair os dados.")

# Área de upload de arquivo (com a chave dinâmica)
arquivo_upload = st.file_uploader(
    "Escolha uma imagem (JPG, JPEG, PNG)", 
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False, 
    key=str(st.session_state["uploader_key"]) 
)

if arquivo_upload is not None:
    # O Streamlit guarda a imagem na memória RAM
    imagem_pil = Image.open(arquivo_upload)
    
    st.image(imagem_pil, caption="Imagem Original", use_container_width=True)
    
    if st.button("Extrair Informações", type="primary"):
        with st.spinner('Analisando documento...'):
            inicio = time.time()
            
            resultado_bruto = extrair_dados(imagem_pil)
            resultado_limpo = resultado_bruto.replace("<EXTRAIR_CNH>", "").strip()
            
            tempo_gasto = round(time.time() - inicio, 2)
            
        st.success(f"Extração concluída em {tempo_gasto} segundos!")
        
        # 1. Limpeza de formatação Markdown
        resultado_limpo = resultado_limpo.strip("`").replace("json\n", "").strip()
        
        # Exibição do JSON
        try:
            dados_json = json.loads(resultado_limpo)
            st.json(dados_json)
        except json.JSONDecodeError:
            try:
                import ast
                dados_json = ast.literal_eval(resultado_limpo)
                st.json(dados_json)
            except Exception:
                st.warning("O modelo extraiu os dados, mas a formatação estruturada falhou. Veja o resultado bruto:")
                st.code(resultado_limpo)

    # --- NOVO: Botão de Reset usando on_click ---
    st.write("---") 
    # O parâmetro on_click executa a função limpar_tela e força o recarregamento imediato
    st.button("🔄 Analisar outra CNH", on_click=limpar_tela)