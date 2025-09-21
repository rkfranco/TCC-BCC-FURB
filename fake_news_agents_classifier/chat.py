from datetime import datetime

import streamlit as st

from agent.agent_manager import AgentManager

if 'agent_manager' not in st.session_state:
    st.session_state.agent_manager = AgentManager()

st._is_running_with_streamlit = True  # Prevents watcher from inspecting PyTorch internals

# Lista de perguntas em ordem
questions = [
    {
        "pergunta": "Por favor, insira o conteúdo da notícia que deseja classificar. Para um melhor funcionamento da aplicação, o ideal é disponibilizar todo o corpo da notícia",
        "campo": "news"},
    {"pergunta": "Qual é a fonte desta notícia?", "campo": "font"},
    {"pergunta": "Você tem o link da notícia?", "campo": "link"},
    {"pergunta": "Quem é o autor da notícia?", "campo": "author"},
    {"pergunta": "Qual o meio principal de propagação da notícia? (oral, internet ou físico (impresso))",
     "campo": "propagation"}
]


def to_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() == "true"
    return bool(val)


def initialize():
    # Inicia a conversa com a primeira pergunta
    st.session_state.block_input = False
    st.session_state.pdf = False
    st.session_state.current_question = 0
    st.session_state.form_data = {
        "news": "",
        "font": "",
        "link": "",
        "author": "",
        "propagation": ""
    }
    question = questions[st.session_state.current_question]["pergunta"]
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": question
        }
    )
    return question


def format_report(resultado):
    data_atual = datetime.now().strftime("%d/%m/%Y")
    final_result = to_bool(resultado['analysis']['result'])
    justificativa = resultado['analysis'].get('justification', 'Justificativa não disponível.')
    confianca = get_confidence(resultado)

    relatorio = f"""
## 📌 Relatório de Análise de Notícia  
**Data da análise:** {data_atual}  

### 🔎 Resultado Final: {'✅ VERDADEIRA' if final_result else '❌ FALSA'}  

**Justificação:** {justificativa}  
**Confiança na resposta:** {confianca}%  
"""

    # Detalhes por agente
    relatorio += "\n### 🧠 Detalhes da Análise por Agente:\n"

    for agente in resultado['agents']:
        if 'newsConfirmationUrls' in agente:
            analise_busca = to_bool(agente['analysis']['result'])
            justificativa_busca = agente['analysis'].get('justification', 'Justificativa não disponível.')
            relatorio += f"""
#### 🔍 Agente de Busca (Peso: {agente['weight']})
**Resultado:** {'✅ Verdadeira' if analise_busca else '❌ Falsa'}  
**Justificativa:** {justificativa_busca}  
"""
            fontes = agente.get('newsConfirmationUrls', [])
            if fontes:
                relatorio += "**Fontes encontradas:**\n"
                for fonte in fontes:
                    url = fonte.get('url', 'URL não encontrada')
                    confiabilidade = fonte.get('reliability', 'N/A')
                    relatorio += f"- 📰 [{url}]({url}) (Confiabilidade: {confiabilidade}/10)\n"
            else:
                relatorio += "ℹ️ Nenhuma fonte confirmatória encontrada\n"

        elif 'cnnNewsClassification' in agente:
            classificacao = to_bool(agente['cnnNewsClassification'])
            relatorio += f"""
#### 🧠 Análise Profunda (CNN) - Peso: {agente['weight']}
**Classificação:** {'✅ Verdadeira' if classificacao else '❌ Falsa'}  
*Análise avançada de padrões no texto*
"""

        elif 'rfMetadataClassification' in agente:
            classificacao = to_bool(agente['rfMetadataClassification'])
            relatorio += f"""
#### 🔤 Análise de Metadados (Random Forest) - Peso: {agente['weight']}
**Classificação:** {'✅ Verdadeira' if classificacao else '❌ Falsa'}  
*Análise baseada em padrões de escrita e metadados*
"""

        elif 'svmNewsClassification' in agente:
            classificacao = to_bool(agente['svmNewsClassification'])
            relatorio += f"""
#### 🤖 Análise de Conteúdo (SVM) - Peso: {agente['weight']}
**Classificação:** {'✅ Verdadeira' if classificacao else '❌ Falsa'}  
*Análise baseada em comparação com milhares de notícias verdadeiras e falsas*
"""

        elif 'sentimentDetection' in agente:
            classificacao = to_bool(agente['sentimentDetection'])
            sentimento = agente.get('class', 'Não detectado')
            relatorio += f"""
#### 😊 Análise de Sentimento - Peso: {agente['weight']}
**Classificação:** {'✅ Verdadeira' if classificacao else '❌ Falsa'}  
**Detalhes:** {sentimento}  
*Notícias falsas frequentemente usam linguagem mais emocional*
"""

    # Recomendação final
    relatorio += f"""
### 📌 Recomendação Final:
{'👍 Esta notícia parece ser confiável.' if final_result else '👎 Cuidado! Esta notícia apresenta características suspeitas.'}

*Lembre-se: sempre verifique informações em fontes oficiais.*
"""

    return relatorio


def get_confidence(resultado):
    final_result = to_bool(resultado['analysis']['result'])
    total_peso = 0
    peso_concordante = 0

    for agente in resultado['agents']:
        peso = agente.get('weight', 1)
        classificacao = None

        if 'cnnNewsClassification' in agente:
            classificacao = to_bool(agente['cnnNewsClassification'])
        elif 'rfMetadataClassification' in agente:
            classificacao = to_bool(agente['rfMetadataClassification'])
        elif 'svmNewsClassification' in agente:
            classificacao = to_bool(agente['svmNewsClassification'])
        elif 'sentimentDetection' in agente:
            classificacao = to_bool(agente['sentimentDetection'])
        elif 'newsConfirmationUrls' in agente:
            classificacao = to_bool(agente['analysis']['result'])

        if classificacao is not None:
            if classificacao == final_result:
                peso_concordante += peso
            total_peso += peso

    return round((peso_concordante / total_peso) * 100, 2) if total_peso > 0 else 'N/A'


def add_message(role, msg):
    with st.chat_message(role):
        st.markdown(msg)
    st.session_state.messages.append({"role": role, "content": msg})


st.set_page_config(
    page_title="Verifica aí",
    page_icon="📰",
    layout="wide"
)

st.title("Verifica aí")

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.report = False
    initialize()

if st.session_state.report:
    st.download_button(
        label="⬇️ Baixar ultimo relátorio em formato .md",
        data=st.session_state.report,
        file_name="Relatorio.md",
        key="unique_download_button"
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not st.session_state.block_input:
    if prompt := st.chat_input("Digite aqui", disabled=st.session_state.block_input):
        add_message("user", prompt)

        # Armazena a resposta
        current_q = questions[st.session_state.current_question]
        st.session_state.form_data[current_q["campo"]] = prompt

        st.session_state.current_question += 1

        # Se ainda houver perguntas, mostra a próxima
        if st.session_state.current_question < len(questions):
            next_q = questions[st.session_state.current_question]
            add_message("assistant", next_q["pergunta"])
        else:
            st.session_state.block_input = True
            st.rerun()
else:
    with st.chat_message("assistant"):
        with st.spinner("Analisando..."):
            try:
                result = st.session_state.agent_manager.agent_analysis(
                    st.session_state.form_data.get(f'news'),
                    st.session_state.form_data.get(f'font'),
                    st.session_state.form_data.get(f'link'),
                    st.session_state.form_data.get(f'author'),
                    st.session_state.form_data.get(f'propagation'),
                )

                report = format_report(result)
                st.markdown(report)
                st.session_state.messages.append({"role": "assistant", "content": report})
                st.session_state.report = report

                st.markdown(initialize())
                st.rerun()
            except Exception as e:
                erro = f"⚠️ Erro na análise: {str(e)}"
                st.error(erro)
                st.session_state.messages.append({"role": "assistant", "content": erro})
