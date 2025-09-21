import json
import os
from datetime import datetime

import google.generativeai as genai
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from googlesearch import search


class LLMAnalyser:
    NOT_INFORMED = 'Não informado'

    def __init__(self):
        self.google_key = os.getenv('GOOGLE_SEARCH_KEY')
        self.google_cx = os.getenv('GOOGLE_SEARCH_ENGINE')
        self.api_key = os.getenv('GEMINI_API_KEY')

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')

    def get_key_words(self, news: str) -> str:
        prompt = '''Extract the most relevant keywords from the news article below, focusing on terms suitable for an internet search.  
                    Include proper names, places, events, and central concepts. Exclude articles, prepositions, and generic words.  
                    Return a single keyword string (in Portuguese) with a **maximum of 125 characters**, separated by spaces.  
                    
                    News: "{news}"  
                    
                    Return ONLY the keyword string. Example: "eleições presidenciais 2024 Brasil candidatos"'''

        try:
            response = self.model.generate_content(prompt.format(news=news))
            keywords = response.text.strip()
            keywords = keywords.replace('"', '').replace("'", "")
            return keywords[:125]
        except Exception as e:
            print(f"Erro ao extrair palavras-chave: {e}")
            return " ".join(news.split()[:10])[:125]

    def search_news(self, news, num_results=10):
        query = self.get_key_words(news)
        url = "https://www.googleapis.com/customsearch/v1"

        params = {
            "key": self.google_key,
            "cx": self.google_cx,
            "num": num_results,
            "q": query,
        }

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            return [item["link"] for item in data.get("items", [])]
        except Exception as e:
            print(f"Erro na API do Google: {e}")

        try:
            results = search(query, num_results=num_results, lang='pt-br')
            return list(results)
        except Exception as e:
            print(f"[Google Search API] Erro: {e}")

        try:
            print("[Fallback 1] Usando DuckDuckGo API...")
            ddg_results = DDGS(timeout=20).text(
                query,
                max_results=num_results,
                region="br",
                safesearch="off"
            )
            links = [r["href"] for r in ddg_results]
            if links:
                return links
        except Exception as e2:
            print(f"[DuckDuckGo API] Erro: {e2}")

        try:
            print("[Fallback 2] Usando scraping do DuckDuckGo HTML...")
            html_url = "https://html.duckduckgo.com/html/"
            headers = {
                "User-Agent": "Mozilla/5.0",
                "Content-Type": "application/x-www-form-urlencoded"
            }
            data = {
                "q": query,
                "kl": "br-pt",
                "df": "d"
            }

            response = requests.post(html_url, headers=headers, data=data, timeout=20)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            links = []

            for result in soup.select('.results_links > a'):
                href = result.get('href', '')
                if href and not any(href.startswith(x) for x in ['//ad', 'https://duckduckgo.com/y.js?']):
                    if href.startswith('/') or href.startswith('//'):
                        href = f"https:{href}"
                    links.append(href)

            unique_links = []
            seen = set()
            for link in links:
                if link not in seen:
                    seen.add(link)
                    unique_links.append(link)

            return unique_links[:num_results]

        except Exception as html_error:
            print(f"[DuckDuckGo HTML] Erro: {html_error}")

        return []

    def insert_values_prompt(self, prompt_txt, news, font, link, author, propagation) -> str:
        search_values = self.search_news(news)
        prompt_txt = prompt_txt.replace('<NOTICIA>', news or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<FONTE>', font or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<LINK>', link or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<AUTOR>', author or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<DIVULGACAO>', propagation or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<DATA_ATUAL>', datetime.now().strftime("%d/%m/%Y"))
        prompt_txt = prompt_txt.replace('<NOTICIAS_INTERNET>', '\n'.join(search_values))
        return prompt_txt

    def insert_values_prompt_report(self, prompt_txt, llm_analyze_result, rf_news, svm_tokens, cnn_news,
                                    sentiment, rf_result, cnn_result, sentiment_result) -> str:
        prompt_txt = prompt_txt.replace('<LLM>', json.dumps(llm_analyze_result) or self.NOT_INFORMED)
        prompt_txt = prompt_txt.replace('<RF_METADATA>', str(rf_news))
        prompt_txt = prompt_txt.replace('<SVM_NEWS>', str(svm_tokens))
        prompt_txt = prompt_txt.replace('<CNN_NEWS>', str(cnn_news))
        prompt_txt = prompt_txt.replace('<SENTIMENTO>', str(sentiment))
        prompt_txt = prompt_txt.replace('<RF_RESULT>', str(rf_result))
        prompt_txt = prompt_txt.replace('<CNN_RESULT>', str(cnn_result))
        prompt_txt = prompt_txt.replace('<SENTIMENT_RESULT>', str(sentiment_result))
        return prompt_txt

    def format_response_json(self, value: str) -> str:
        return value.replace("```", "").replace("json", "")

    def llm_analyze(self, news, font, link, author, propagation):
        path = os.path.join(os.path.dirname(__file__), '..', 'data', 'prompt.txt')
        with open(path, 'r', encoding='utf-8') as file:
            prompt = file.read()

        prompt = self.insert_values_prompt(prompt, news, font, link, author, propagation)

        response = self.model.generate_content(prompt)
        json_response = self.format_response_json(response.text)

        return json.loads(json_response)

    def llm_build_report(self, llm_analyze_result, rf_news, svm_tokens, cnn_news, sentiment, rf_result, cnn_result,
                         sentiment_result):
        path = os.path.join(os.path.dirname(__file__), '..', 'data', 'prompt_report.txt')
        with open(path, 'r', encoding='utf-8') as file:
            prompt = file.read()

        prompt = self.insert_values_prompt_report(prompt, llm_analyze_result, rf_news, svm_tokens, cnn_news, sentiment,
                                                  rf_result, cnn_result, sentiment_result)

        response = self.model.generate_content(prompt)
        json_response = self.format_response_json(response.text)

        return json.loads(json_response)
