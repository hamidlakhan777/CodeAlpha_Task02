"""
E-commerce FAQ Chatbot - Flask Backend Server
A robust Flask application serving the e-commerce FAQ chatbot with a modern web interface.
Optimized for Vercel serverless deployment.
"""

import os
import logging
from flask import Flask, render_template, request, jsonify
from src.nlp_engine import NLPEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask application
app = Flask(__name__)

# Initialize NLP Engine (lazy-loaded for serverless compatibility)
nlp_engine = None


def get_nlp_engine():
    """
    Get or initialize the NLP Engine with lazy loading.
    This pattern is optimized for Vercel's serverless environment.
    """
    global nlp_engine
    if nlp_engine is None:
        try:
            nlp_engine = NLPEngine(faq_path="data/faqs.json")
            logger.info("NLP Engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize NLP Engine: {str(e)}")
            nlp_engine = None
    return nlp_engine


@app.route('/')
def index():
    """
    Serve the main UI page.
    """
    return render_template('index.html')


@app.route('/get_response', methods=['POST'])
def get_response():
    """
    API endpoint to process user messages and return chatbot responses.
    
    Expected JSON payload:
    {
        "message": "user input here"
    }
    
    Returns:
    {
        "response": "chatbot answer here"
    }
    """
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data or 'message' not in data:
            logger.warning("Invalid request: missing 'message' field")
            return jsonify({
                'response': "Please provide a valid message.",
                'error': 'missing_message'
            }), 400
        
        user_message = data['message'].strip()
        
        if not user_message:
            logger.warning("Empty message received")
            return jsonify({
                'response': "Please enter a valid question.",
                'error': 'empty_message'
            }), 400
        
        # Get NLP engine (lazy-loaded for serverless)
        engine = get_nlp_engine()
        
        # Check if NLP engine is initialized
        if engine is None:
            logger.error("NLP Engine not initialized")
            return jsonify({
                'response': "I'm sorry, the chatbot is not available right now. Please try again later.",
                'error': 'engine_not_initialized'
            }), 500
        
        # Get response from NLP engine
        result = engine.get_best_match(user_message, threshold=0.3)
        
        logger.info(f"Processed message: '{user_message[:50]}...' - Similarity: {result['similarity']:.3f}")
        
        return jsonify({
            'response': result['answer'],
            'similarity': result['similarity'],
            'matched_question': result['matched_question']
        }), 200
        
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}", exc_info=True)
        return jsonify({
            'response': "I'm sorry, an error occurred while processing your request. Please try again.",
            'error': 'internal_error'
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint for monitoring.
    """
    engine = get_nlp_engine()
    status = {
        'status': 'healthy' if engine is not None else 'unhealthy',
        'nlp_engine_initialized': engine is not None
    }
    return jsonify(status), 200 if engine is not None else 503


@app.errorhandler(404)
def not_found(error):
    """
    Handle 404 errors.
    """
    return jsonify({'error': 'Not found', 'message': 'The requested endpoint does not exist'}), 404


@app.errorhandler(500)
def internal_error(error):
    """
    Handle 500 errors.
    """
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error', 'message': 'An unexpected error occurred'}), 500


if __name__ == '__main__':
    logger.info("Starting Flask server...")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
