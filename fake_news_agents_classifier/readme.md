# 🧠 Fake News Agent Classifier

Este projeto é uma aplicação interativa desenvolvida em **Python** com **Streamlit**, que utiliza diferentes agentes de inteligência artificial para ajudar na **análise e verificação de notícias falsas**. Modelos de machine learning e buscas em fontes confiáveis são usados para indicar se uma notícia é verdadeira ou falsa.

---

## 🚀 Requisitos

* Python **3.11**
* Git
* Recomendado: ambiente virtual (`venv`)

---

## 📦 Instalação

Clone o repositório e entre na pasta do projeto:

```bash
git clone https://github.com/rkfranco/fake_news_agent_classifier.git
cd fake_news_agent_classifier
```
---
## ⚙️ Script setup.bat (Windows)

Script de inicialização rápida.

```bash
setup.bat
```

O arquivo `setup.bat` é um script de automação para Windows que realiza as seguintes tarefas:

1. **Cria e ativa o ambiente virtual** Python (.venv)
2. **Instala todas as dependências** listadas no requirements.txt
3. **Baixa o modelo de linguagem do spaCy** (pt_core_news_lg)
4. **Verifica arquivos ausentes** e fornece orientações se necessário

### Como usar:
1. Abra o Prompt de Comando (CMD) como administrador
2. Navegue até a pasta do projeto
3. Execute o comando acima

Recomenda-se executar este script antes de iniciar a aplicação para garantir que todas as dependências estejam corretamente instaladas.

---

Crie e ative um ambiente virtual:

### Linux/macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

### Windows

```cmd
python -m venv .venv
.venv\Scripts\activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

⚠️ **Importante:**
Alguns modelos e arquivos grandes não estão incluídos no repositório por limitação do GitHub. Certifique-se de adicionar manualmente os arquivos indicados na documentação do projeto, se necessário.

---

## 📚 Baixar modelo do spaCy

Este projeto utiliza o modelo de linguagem em português do spaCy. Para instalá-lo:

```bash
python -m spacy download pt_core_news_lg
```
---

## ▶️ Executando a aplicação

Você pode executar diferentes módulos da aplicação via Streamlit:

### 📝 Formulário
```bash
streamlit run app.py
```

### 💬 Chat

```bash
streamlit run chat.py
```

Após o comando, a aplicação será aberta automaticamente no navegador. Você poderá inserir o conteúdo de uma notícia para análise.

---

## 🤖 Tecnologias Utilizadas

* [Python](https://www.python.org/)
* [Streamlit](https://streamlit.io/)
* [spaCy](https://spacy.io/)
* [scikit-learn](https://scikit-learn.org/)
* [TensorFlow](https://www.tensorflow.org/)
* [Google Search API](https://developers.google.com/custom-search)

---
## 📌 Funcionalidades

* ✅ Análise de notícias com modelos de Machine Learning
* 🔍 Verificação cruzada com resultados de busca em fontes confiáveis
* 🧠 Interface interativa com múltiplos agentes de IA
* 💬 Chat com modelo classificador para análise conversacional
