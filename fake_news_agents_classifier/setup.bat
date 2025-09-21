@echo off
echo ========================================
echo Desativando e removendo ambiente virtual
echo ========================================
if exist .venv (
    rmdir /s /q .venv
)

echo ========================================
echo Criando novo ambiente virtual
echo ========================================
python -m venv .venv

echo ========================================
echo Ativando ambiente virtual
echo ========================================
call .venv\Scripts\activate

echo ========================================
echo Atualizando pip e ferramentas de build
echo ========================================
pip install --upgrade pip setuptools wheel

echo ========================================
echo Instalando dependências do projeto
echo ========================================
pip install -r requirements.txt

echo ========================================
echo Baixando modelo spaCy pt_core_news_lg
echo ========================================
python -m spacy download pt_core_news_lg

echo ========================================
echo Baixando punkt_tab (NLTK)
echo ========================================
python -c "import nltk; nltk.download('punkt_tab')"

echo ========================================
echo Ambiente pronto! Rode:
echo call .venv\Scripts\activate
echo streamlit run chat.py
echo ========================================
pause
