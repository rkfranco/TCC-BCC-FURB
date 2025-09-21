import os

from joblib import load


class SVMNewsClassifier:
    def __init__(self):
        base_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'svm', 'news')
        self.vectorizer = load(os.path.join(base_path, 'vectorizer_news_svm.joblib'))
        self.model = load(os.path.join(base_path, 'model_svm_news.joblib'))

    def predict(self, news: str) -> bool:
        scaled = self.vectorizer.transform([news])
        return bool(self.model.predict(scaled)[0])
