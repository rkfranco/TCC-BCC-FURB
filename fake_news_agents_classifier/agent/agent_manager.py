from agent.cnn import CNNAnalyser
from agent.llm import LLMAnalyser
from agent.rf_news import RFMetadataAnalyzer
from agent.sentiment_detector import SentimentAnalyzer
from agent.svm_tokens import SVMNewsClassifier
from utils.text_utils import TextProcessor


class AgentManager:
    def __init__(self):
        self.rf_analyzer = RFMetadataAnalyzer()
        self.svm_classifier = SVMNewsClassifier()
        self.cnn_analyzer = CNNAnalyser()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.llm_analyzer = LLMAnalyser()
        self.text_processor = TextProcessor()

    def agent_analysis(self, news, font, link, author, propagation):
        processed_news = self.text_processor.preprocess(news)
        features = self.text_processor.extract_features(self.text_processor.preprocess(news, True))

        news_result = self.rf_analyzer.analyze(features)
        tokens_result = self.svm_classifier.predict(news)
        cnn_news_result = self.cnn_analyzer.cnn_news_analyse(processed_news)
        sentiment = self.sentiment_analyzer.analyze(news)
        llm_result = self.llm_analyzer.llm_analyze(news, font, link, author, propagation)

        rf_result = news_result > 0.5
        cnn_result = cnn_news_result > 0.5
        sentiment_result = not sentiment['label'].startswith("Very")

        return self.llm_analyzer.llm_build_report(llm_result, news_result, tokens_result, cnn_news_result, sentiment,
                                                  rf_result, cnn_result, sentiment_result)
