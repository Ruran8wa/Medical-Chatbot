# Getting Started

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

## Usage

### Web Interface (Recommended)
```bash
python src/interact.py --mode web
```
Opens a browser-based chat interface at `http://localhost:7860`

### Command-Line Interface
```bash
python src/interact.py --mode cli
```
Interactive terminal-based Q&A

### Quick Test
```bash
python src/quick_test.py
```
Minimal testing script

## Example Questions

Try: symptoms of diabetes, treating headaches, high blood pressure causes, asthma management, anxiety help

## Troubleshooting

- **Model not found:** Ensure model exists at `./model/medical_qa_model_transformers/`
- **Import errors:** Run `pip install tensorflow transformers gradio nltk`
- **Detailed docs:** See `README.md`

---

**Requirements:** Python 3.8+, TensorFlow 2.12.0+  
**Note:** For educational purposes only. Always consult healthcare professionals for medical advice.
