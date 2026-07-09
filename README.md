# E-commerce FAQ Chatbot 🛍️

A production-ready, intelligent e-commerce FAQ chatbot with advanced NLP processing and a modern, aesthetic web interface.

## Features

- **Advanced NLP Processing**: Uses Scikit-learn for TF-IDF vectorization
- **Intelligent Matching**: Cosine similarity-based FAQ matching with configurable thresholds
- **Modern UI**: Beautiful web interface built with Tailwind CSS and custom styling
- **Responsive Design**: Clean, professional interface with e-commerce-inspired color palette (light green and white)
- **Quick Shopping Tips**: Helpful tips for customers directly on the interface

## Project Structure

```
E-commerce_chatbot/
├── data/
│   └── faqs.json              # Comprehensive e-commerce FAQs
├── src/
│   └── nlp_engine.py          # NLP processing and similarity matching
├── static/
│   └── style.css              # Custom styling
├── templates/
│   └── index.html             # Frontend layout
├── app.py                     # Flask web application
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Tech Stack

- **Language**: Python 3.10+
- **NLP Libraries**: Scikit-learn
- **UI Framework**: HTML, Tailwind CSS, Vanilla JS
- **Backend Framework**: Flask
- **Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Similarity Metric**: Cosine Similarity

## Installation

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Step 1: Clone or Navigate to the Project

```bash
cd E-commerce_chatbot
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

### Start the Flask App

```bash
python app.py
```

The application will automatically be available at `http://localhost:5000`

## Usage

### Web Interface

1. Open the application in your browser (`http://localhost:5000`)
2. Type your shopping-related question in the input field
3. Click "Send" or press Enter
4. View the chatbot's response
5. Browse quick shopping tips below the chat interface

### Example Questions

- "What is your shipping policy?"
- "How do I return an item?"
- "Do you ship internationally?"
- "Do you sell gift cards?"
- "How can I track my order?"

## Configuration

### Add or Modify FAQs

Edit `data/faqs.json` to add new questions and answers:

```json
{
  "intent": "unique_intent_name",
  "question": "Your question here?",
  "answer": "Your detailed answer here."
}
```

## Architecture

### NLP Engine (`src/nlp_engine.py`)

- **Text Preprocessing**: Tokenization, lowercasing, stop word removal, punctuation removal
- **Vectorization**: TF-IDF with unigrams and bigrams
- **Similarity Matching**: Cosine similarity between user query and FAQ vectors
- **Fallback Response**: Polite message when no good match is found

### Backend (`app.py`)

- **Flask App**: Clean API endpoints and page routing
- **Endpoint**: `/get_response` processes user input and returns FAQ matches

### Frontend (`templates/index.html` & `static/style.css`)

- **Custom CSS**: E-commerce-inspired design with green accents
- **Chat Interface**: Interactive chat with animated styling

## Color Palette

- **Primary Accent**: `#4CAF50` (Green)
- **Secondary Accent**: `#81C784` (Light Green)
- **Background**: `#f8f9fa` (Soft Pastel)

## License

This project is provided as-is for educational and demonstration purposes.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.
