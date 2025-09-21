import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import spacy
from joblib import dump
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

nlp = spacy.load("pt_core_news_lg")

os.makedirs("metadata/resultados/metricas", exist_ok=True)
os.makedirs("metadata/resultados/matrizes", exist_ok=True)
os.makedirs("metadata/modelos_treinados", exist_ok=True)


def extract_features(text):
    """Extrai features linguísticas do texto usando spaCy"""
    doc = nlp(text)
    if not doc or len(doc.text.strip()) == 0:
        return {
            'qtde_NOUN': 0, 'qtde_VERB': 0, 'qtde_ADJ': 0, 'qtde_PROPN': 0,
            'qtde_PER': 0, 'qtde_ORG': 0, 'qtde_LOC': 0,
            'qtde_nsubj': 0, 'qtde_obj': 0, 'qtde_amod': 0, 'qtde_advmod': 0,
            'qtd_total_tokens': 0, 'qtd_tokens_unicos': 0, 'razao_unicos': 0,
            'qtd_entidades': 0, 'razao_entidades': 0,
        }

    # Features linguísticas
    tokens = [token.text for token in doc]
    tokens_unicos = set(tokens)
    entidades = [ent.text for ent in doc.ents]

    pos_counts = Counter([token.pos_ for token in doc])
    ent_types = Counter([ent.label_ for ent in doc.ents])
    dep_counts = Counter([token.dep_ for token in doc])

    qtd_total_tokens = len(tokens)
    qtd_tokens_unicos = len(tokens_unicos)
    razao_unicos = qtd_tokens_unicos / qtd_total_tokens if qtd_total_tokens > 0 else 0
    qtd_entidades = len(entidades)
    razao_entidades = qtd_entidades / qtd_total_tokens if qtd_total_tokens > 0 else 0

    return {
        'qtde_NOUN': float(pos_counts.get('NOUN', 0)),
        'qtde_VERB': float(pos_counts.get('VERB', 0)),
        'qtde_ADJ': float(pos_counts.get('ADJ', 0)),
        'qtde_PROPN': float(pos_counts.get('PROPN', 0)),
        'qtde_PER': float(ent_types.get('PER', 0)),
        'qtde_ORG': float(ent_types.get('ORG', 0)),
        'qtde_LOC': float(ent_types.get('LOC', 0)),
        'qtde_nsubj': float(dep_counts.get('nsubj', 0)),
        'qtde_obj': float(dep_counts.get('obj', 0)),
        'qtde_amod': float(dep_counts.get('amod', 0)),
        'qtde_advmod': float(dep_counts.get('advmod', 0)),
        'qtd_total_tokens': float(qtd_total_tokens),
        'qtd_tokens_unicos': float(qtd_tokens_unicos),
        'razao_unicos': float(razao_unicos),
        'qtd_entidades': float(qtd_entidades),
        'razao_entidades': float(razao_entidades)
    }


def load_and_process_data(filepath):
    """Carrega os dados e extrai apenas os metadados"""
    df = pd.read_excel(filepath)

    features_list = []
    for text in df['Noticia']:
        features = extract_features(text)
        features_list.append(features)

    features_df = pd.DataFrame(features_list)
    return df['Classe'], features_df


def salvar_matriz_confusao(cm, model_name):
    """Salva a matriz de confusão como imagem"""

    """Salva a matriz de confusão como imagem com rótulos 'Falso' e 'Verdadeiro'"""
    plt.figure(figsize=(6, 4))

    labels = ['Falso', 'Verdadeiro']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f"Matriz de Confusão - {model_name}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.savefig(f"metadata/resultados/matrizes/{model_name}.png")
    plt.close()


def salvar_metricas(report_dict, accuracy, model_name):
    """Salva gráfico com as métricas de avaliação"""
    plt.figure(figsize=(10, 6))
    classes = list(report_dict.keys())[:-3]
    metrics = ['precision', 'recall', 'f1-score']

    for i, metric in enumerate(metrics):
        values = [report_dict[c][metric] for c in classes]
        plt.bar(np.arange(len(classes)) + i * 0.25, values, width=0.25, label=metric)

    plt.xticks(np.arange(len(classes)) + 0.25, classes)
    plt.ylim(0, 1)
    plt.title(f"Métricas - {model_name} (Acurácia: {accuracy:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"metadata/resultados/metricas/{model_name}.png")
    plt.close()


def salvar_modelo_completo(modelo, scaler, features, nome_modelo):
    """Salva todos os componentes do modelo"""
    dump({
        'model': modelo,
        'scaler': scaler,
        'features': features
    }, f'metadata/modelos_treinados/{nome_modelo}_completo.joblib')

    dump(modelo, f'metadata/modelos_treinados/{nome_modelo}_modelo.joblib')
    dump(scaler, f'metadata/modelos_treinados/{nome_modelo}_scaler.joblib')
    dump(features, f'metadata/modelos_treinados/{nome_modelo}_features.joblib')


if __name__ == '__main__':
    labels, metadata = load_and_process_data('dataset.xlsx')

    numeric_features = [
        'qtde_NOUN', 'qtde_VERB', 'qtde_ADJ', 'qtde_PROPN',
        'qtde_PER', 'qtde_ORG', 'qtde_LOC',
        'qtde_nsubj', 'qtde_obj', 'qtde_amod', 'qtde_advmod',
        'qtd_total_tokens', 'qtd_tokens_unicos', 'razao_unicos',
        'qtd_entidades', 'razao_entidades'
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(metadata[numeric_features])

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=0.2, random_state=42, stratify=labels
    )

    modelos = {
        "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=10),
        "SVM": SVC(kernel='linear', C=1.0, probability=True),
        "Regressao_Logistica": LogisticRegression(max_iter=1000, C=0.5, penalty='l2'),
        "Arvore_Decisao": DecisionTreeClassifier(max_depth=5, min_samples_split=10),
        "Bagging": BaggingClassifier(n_estimators=50),
        "AdaBoost": AdaBoostClassifier(n_estimators=100)
    }

    for nome, modelo in modelos.items():
        print(f"\n=== Treinando {nome} ===")
        modelo.fit(X_train, y_train)

        y_pred = modelo.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        acc = accuracy_score(y_test, y_pred)

        salvar_matriz_confusao(confusion_matrix(y_test, y_pred), nome)
        salvar_metricas(report, acc, nome)
        salvar_modelo_completo(modelo, scaler, numeric_features, nome)

        print(f"\nRelatório {nome}:")
        print(classification_report(y_test, y_pred))
        print(f"Acurácia: {acc:.4f}")
