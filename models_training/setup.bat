
@echo off
echo ========================================
echo Iniciando setup do projeto Python
echo ========================================

echo Removendo ambiente virtual antigo (se existir)
if exist .venv (
    rmdir /s /q .venv
)

echo Criando novo ambiente virtual
python -m venv .venv

echo Ativando ambiente virtual
call .venv\Scripts\activate

echo Atualizando pip e ferramentas de build
pip install --upgrade pip setuptools wheel

echo Instalando dependências do requirements.txt
pip install -r requirements.txt

echo Baixando modelo spaCy pt_core_news_lg
python -m spacy download pt_core_news_lg

echo Setup concluído!
echo Ative o ambiente com:
echo call .venv\Scripts\activate
pause
