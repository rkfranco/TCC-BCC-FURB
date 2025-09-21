import re
import string
from collections import Counter

import spacy
from nltk.tokenize import word_tokenize
from sympy import false


class TextProcessor:
    def __init__(self):
        self.nlp = spacy.load("pt_core_news_lg")
        self.stopwords = self.nlp.Defaults.stop_words

    def normalize(self, text: str) -> str:
        """
        Substitui números por 0, URLs por 'URL' e e-mails por 'EMAIL'.
        """
        text = re.sub(r'\d+', '0', text)
        text = re.sub(r'http[s]?://\S+', 'URL', text)
        text = re.sub(r'\S+@\S+', 'EMAIL', text)
        return text

    def preprocess(self, text: str, remove_stopwords=False) -> str:
        """
        Converte texto para minúsculas, normaliza, remove pontuação e tokeniza.
        """
        text = text.lower()
        text = self.normalize(text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(text)
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stopwords]
        return ' '.join(tokens)

    def extract_features(self, text: str) -> dict:
        """
        Extrai features linguísticas (POS tags, entidades, dependências, etc.).
        """
        doc = self.nlp(text)

        if not doc or len(doc.text.strip()) == 0:
            return {  # Features zeradas
                'qtde_NOUN': 0,
                'qtde_VERB': 0,
                'qtde_ADJ': 0,
                'qtde_PROPN': 0,
                'qtde_PER': 0,
                'qtde_ORG': 0,
                'qtde_LOC': 0,
                'qtde_nsubj': 0,
                'qtde_obj': 0,
                'qtde_amod': 0,
                'qtde_advmod': 0,
                'qtd_total_tokens': 0,
                'qtd_tokens_unicos': 0,
                'razao_unicos': 0,
                'qtd_entidades': 0,
                'razao_entidades': 0,
            }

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
            'qtde_NOUN': pos_counts.get('NOUN', 0),
            'qtde_VERB': pos_counts.get('VERB', 0),
            'qtde_ADJ': pos_counts.get('ADJ', 0),
            'qtde_PROPN': pos_counts.get('PROPN', 0),
            'qtde_PER': ent_types.get('PER', 0),
            'qtde_ORG': ent_types.get('ORG', 0),
            'qtde_LOC': ent_types.get('LOC', 0),
            'qtde_nsubj': dep_counts.get('nsubj', 0),
            'qtde_obj': dep_counts.get('obj', 0),
            'qtde_amod': dep_counts.get('amod', 0),
            'qtde_advmod': dep_counts.get('advmod', 0),
            'qtd_total_tokens': qtd_total_tokens,
            'qtd_tokens_unicos': qtd_tokens_unicos,
            'razao_unicos': razao_unicos,
            'qtd_entidades': qtd_entidades,
            'razao_entidades': razao_entidades
        }
