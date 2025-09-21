import json

import streamlit as st

from agent.agent_manager import agent_analysis

# 🎯 Título
st.title("Verificador de Notícias Falsas")

# 📝 Formulário
with st.form("formulario_noticia"):
    news = st.text_area("Conteúdo da notícia", height=200)
    font = st.text_input("Fonte da notícia")
    link = st.text_input("Link da notícia")
    author = st.text_input("Autor da notícia")
    propagation = st.selectbox(
        "Meio de Propagação",
        options=["ORAL", "INTERNET", "FÍSICO (IMPRESSO)"],
        index=1,
        help="Selecione o meio principal de propagação da notícia"
    )

    submitted = st.form_submit_button("Analisar")
    if submitted:
        if not news:
            submitted = False
            st.error("O conteúdo da notícia deve ser informado!")
        else:
            st.success("Formulário enviado com sucesso!")

if submitted:
    resultado = agent_analysis(news, font, link, author, propagation)

    # Exibição completa do JSON formatado
    st.subheader("🔍 Resultado Completo da Análise")
    st.json(resultado)

    # Resumo visual
    st.subheader("📊 Resumo da Análise")

    resultado_final = resultado['analysis']['result']
    st.markdown(f"**Resultado Final:** {'✅ Verdadeira' if resultado_final else '❌ Falsa'}")
    st.markdown(f"**Justificativa Final:** {resultado['analysis']['justification']}")

    # Detalhes por agente
    st.subheader("🧠 Análise por Agente")

    for agente in resultado['agents']:
        if 'newsConfirmationUrls' in agente:
            with st.expander(f"Agente de Verificação (Peso: {agente['weight']})"):
                st.markdown(f"**Resultado:** {'✅ Verdadeira' if agente['analysis']['result'] else '❌ Falsa'}")
                st.markdown(f"**Justificativa:** {agente['analysis']['justification']}")

                fontes = agente.get('newsConfirmationUrls', [])
                if fontes:
                    st.markdown("**Fontes confirmatórias:**")
                    for fonte in fontes:
                        st.markdown(f"- {fonte['url']} (Confiabilidade: {fonte['reliability']}/10)")
                else:
                    st.info("Nenhuma fonte encontrada.")

        elif 'rfMetadataClassification' in agente:
            with st.expander(f"Agente Random Forest de Conteúdo (Peso: {agente['weight']})"):
                st.markdown(f"**Resultado:** {'✅ Verdadeira' if agente['rfMetadataClassification'] else '❌ Falsa'}")

        elif 'svmNewsClassification' in agente:
            with st.expander(f"Agente SVM de Metadados (Peso: {agente['weight']})"):
                st.markdown(f"**Resultado:** {'✅ Verdadeira' if agente['svmNewsClassification'] else '❌ Falsa'}")

        elif 'cnnNewsClassification' in agente:
            with st.expander(f"Agente CNN (Peso: {agente['weight']})"):
                st.markdown(f"**Resultado:** {'✅ Verdadeira' if agente['cnnNewsClassification'] else '❌ Falsa'}")

        elif 'sentimentDetection' in agente:
            with st.expander(f"Agente de Detecção de Sentimentos (Peso: {agente['weight']})"):
                resultado_sentimento = agente['sentimentDetection']
                sentimento_classe = agente.get('class', 'Sem informação de sentimento.')
                st.markdown(
                    f"**Resultado de Sentimento:** {'✅ Positivo/Neutro' if resultado_sentimento else '❌ Negativo'}")
                st.markdown(f"**Classificação de Sentimento:** {sentimento_classe}")

    # Botão para download
    st.download_button(
        label="📥 Baixar Resultado Completo",
        data=json.dumps(resultado, indent=2, ensure_ascii=False),
        file_name="resultado_analise.json",
        mime="application/json"
    )
