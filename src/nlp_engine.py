"""
NLP Engine for E-commerce FAQ Chatbot
Handles text preprocessing, vectorization, and similarity matching using Scikit-learn only.
Optimized for Vercel serverless deployment with no external NLP dependencies.
"""

import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os


class NLPEngine:
    """
    Natural Language Processing Engine for FAQ matching.
    Uses TF-IDF vectorization and cosine similarity to find the best matching FAQ.
    Relies on Scikit-learn's built-in preprocessing for lightweight deployment.
    """
    
    def __init__(self, faq_path: str = "data/faqs.json"):
        """
        Initialize the NLP Engine.
        
        Args:
            faq_path: Path to the FAQs JSON file
        """
        self.faq_path = faq_path
        self.faqs = []
        self.questions = []
        self.answers = []
        self.vectorizer = None
        self.question_vectors = None
        
        # Initialize the engine
        self._load_faqs()
        self._initialize_vectorizer()
    
    def _load_faqs(self):
        """
        Load FAQs from the JSON file.
        """
        # Get absolute path to the FAQ file
        script_dir = os.path.dirname(os.path.abspath(__file__))
        faq_path = os.path.join(os.path.dirname(script_dir), self.faq_path)
        
        try:
            with open(faq_path, 'r', encoding='utf-8') as f:
                self.faqs = json.load(f)
            
            # Extract questions and answers
            self.questions = [faq['question'] for faq in self.faqs]
            self.answers = {faq['question']: faq['answer'] for faq in self.faqs}
            
            print(f"Loaded {len(self.faqs)} FAQs successfully.")
            
        except FileNotFoundError:
            print(f"Error: FAQ file not found at {faq_path}")
            self.faqs = []
            self.questions = []
            self.answers = {}
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON format in {faq_path}")
            self.faqs = []
            self.questions = []
            self.answers = {}
    
    def preprocess_text(self, text: str) -> str:
        """
        Basic text preprocessing using regex.
        Scikit-learn's TfidfVectorizer will handle tokenization, lowercasing, and stop words.
        
        Args:
            text: Input text to preprocess
            
        Returns:
            Preprocessed text string
        """
        if not text:
            return ""
        
        # Basic cleanup: remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _initialize_vectorizer(self):
        """
        Initialize the TF-IDF vectorizer and fit it on the FAQ questions.
        Uses Scikit-learn's built-in preprocessing for lightweight deployment.
        """
        if not self.questions:
            print("Warning: No questions loaded. Cannot initialize vectorizer.")
            return
        
        # Initialize and fit TF-IDF vectorizer with built-in preprocessing
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),           # Use unigrams and bigrams
            max_features=1000,           # Limit vocabulary size
            lowercase=True,              # Built-in lowercasing
            stop_words='english',        # Built-in stop word removal
            strip_accents='unicode',     # Built-in accent stripping
            token_pattern=r'(?u)\b\w\w+\b'  # Built-in tokenization
        )
        
        # Fit on the questions (preprocessing handled by TfidfVectorizer)
        self.question_vectors = self.vectorizer.fit_transform(self.questions)
        print("TF-IDF vectorizer initialized successfully.")
    
    def get_best_match(self, user_query: str, threshold: float = 0.3) -> dict:
        """
        Find the best matching FAQ for a user query using cosine similarity.
        
        Args:
            user_query: The user's input question
            threshold: Minimum similarity score to return a match (default: 0.3)
            
        Returns:
            Dictionary containing:
            - 'answer': The matched answer or fallback message
            - 'similarity': The similarity score
            - 'matched_question': The question that was matched (if any)
        """
        if not self.vectorizer or self.question_vectors is None:
            return {
                'answer': "I'm sorry, the FAQ system is not properly initialized. Please contact support.",
                'similarity': 0.0,
                'matched_question': None
            }
        
        # Basic cleanup of user query
        cleaned_query = self.preprocess_text(user_query)
        
        if not cleaned_query.strip():
            return {
                'answer': "Please enter a valid question.",
                'similarity': 0.0,
                'matched_question': None
            }
        
        # Vectorize the user query (TfidfVectorizer handles preprocessing)
        query_vector = self.vectorizer.transform([cleaned_query])
        
        # Calculate cosine similarity with all FAQ questions
        similarities = cosine_similarity(query_vector, self.question_vectors)
        
        # Get the best match
        best_match_idx = similarities.argmax()
        best_similarity = similarities[0, best_match_idx]
        
        # Check if similarity meets threshold
        if best_similarity >= threshold:
            matched_question = self.questions[best_match_idx]
            matched_answer = self.answers.get(matched_question, "Answer not found.")
            
            return {
                'answer': matched_answer,
                'similarity': float(best_similarity),
                'matched_question': matched_question
            }
        else:
            # Fallback response when no good match is found
            fallback_response = (
                "I'm sorry, I couldn't find an exact answer to your question. "
                "Please contact our customer support for specific advice, "
                "or try rephrasing your question."
            )
            
            return {
                'answer': fallback_response,
                'similarity': float(best_similarity),
                'matched_question': None
            }
    
    def get_all_questions(self) -> list:
        """
        Return a list of all FAQ questions.
        
        Returns:
            List of question strings
        """
        return self.questions.copy()
    
    def reload_faqs(self):
        """
        Reload the FAQs from the JSON file and reinitialize the vectorizer.
        Useful for updating FAQs without restarting the application.
        """
        self._load_faqs()
        self._initialize_vectorizer()


# Example usage and testing
if __name__ == "__main__":
    # Initialize the NLP Engine
    engine = NLPEngine()
    
    # Test queries
    test_queries = [
        "What is your shipping policy?",
        "How do I track my order?",
        "Can I get a refund?",
        "Do you sell gift cards?",
        "What if my item is damaged?"
    ]
    
    print("\n" + "="*60)
    print("Testing NLP Engine")
    print("="*60)
    
    for query in test_queries:
        result = engine.get_best_match(query)
        print(f"\nQuery: {query}")
        print(f"Similarity: {result['similarity']:.3f}")
        print(f"Answer: {result['answer']}")
        print("-" * 60)
