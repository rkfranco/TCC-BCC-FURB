import os
from typing import Tuple, Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score, \
    precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


os.makedirs("corpus/resultados/metricas", exist_ok=True)
os.makedirs("corpus/resultados/matrizes", exist_ok=True)
os.makedirs("corpus/modelos_noticias", exist_ok=True)  # Novo diretório para salvar modelos

vectorizer = TfidfVectorizer()


def load_dataset() -> Tuple[Any, Any]:
    dataset = pd.read_excel('dataset.xlsx')
    return dataset['Classe'], dataset['Noticia']



def salvar_matriz_confusao(cm, model_name):
    """Salva a matriz de confusão como imagem"""

    """Salva a matriz de confusão como imagem com rótulos 'Falso' e 'Verdadeiro'"""
    plt.figure(figsize=(6, 4))

    labels = ['Falso', 'Verdadeiro']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f"Matriz de Confusão - {model_name}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.savefig(f"corpus/resultados/matrizes/{model_name}.png")
    plt.close()


def salvar_metricas(report_dict, accuracy, model_name):
    plt.figure(figsize=(8, 5))
    classes = list(report_dict.keys())[:-3]  # Remove avg/total/etc
    precisions = [report_dict[c]['precision'] for c in classes]
    recalls = [report_dict[c]['recall'] for c in classes]
    f1s = [report_dict[c]['f1-score'] for c in classes]

    x = np.arange(len(classes))
    width = 0.2

    plt.bar(x - width, precisions, width=width, label='Precisão')
    plt.bar(x, recalls, width=width, label='Revocação')
    plt.bar(x + width, f1s, width=width, label='F1-score')
    plt.xticks(ticks=x, labels=classes)
    plt.ylim(0, 1)
    plt.title(f"Métricas - {model_name} (Acc: {accuracy:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"corpus/resultados/metricas/{model_name}_metricas.png")
    plt.close()


if __name__ == '__main__':
    labels, news = load_dataset()

    labels = np.array(labels)
    news = np.array(news)

    news = vectorizer.fit_transform(news)

    joblib.dump(vectorizer, 'corpus/modelos_noticias/tfidf_vectorizer.pkl')

    x_train, x_test, y_train, y_test = train_test_split(
        news, labels, test_size=0.2, random_state=42, stratify=labels
    )

    modelos = {
        "Regressao_Logistica": LogisticRegression(max_iter=1000),
        "Arvore_Decisao": DecisionTreeClassifier(),
        "Random_Forest": RandomForestClassifier(),
        "SVM": SVC(kernel='linear', C=1.0, probability=True),  # Adicionado probability=True para permitir predict_proba
        "Bagging": BaggingClassifier(),
        "AdaBoost": AdaBoostClassifier()
    }

    for nome, modelo in modelos.items():
        print(f"Treinando modelo: {nome}")
        modelo.fit(x_train, y_train)
        y_pred = modelo.predict(x_test)

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        try:
            y_proba = modelo.predict_proba(x_test)[:, 1]
            auc = roc_auc_score(y_test, y_proba)
        except:
            auc = None

        salvar_matriz_confusao(cm, nome)
        salvar_metricas(report, acc, nome)

        joblib.dump(modelo, f'corpus/modelos_noticias/{nome}.pkl')

        print(f"{nome} - Acurácia: {acc:.4f}")
        print(f"Precisão (weighted): {prec:.4f}")
        print(f"Revocação (weighted): {rec:.4f}")
        print(f"F1-score (weighted): {f1:.4f}")
        if auc is not None:
            print(f"ROC AUC: {auc:.4f}")
        print()
