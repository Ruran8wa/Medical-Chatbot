# Source Code Directory

This directory contains scripts for interacting with the trained medical chatbot model.

## Files

### `interact.py`
Main interactive script with two modes:
- **CLI Mode**: Command-line interface for asking questions
- **Web Mode**: Gradio-based web interface

**Features:**
- Intelligent context matching based on question keywords
- Confidence scoring for answers
- Medical context database for common conditions
- User-friendly interfaces

**Usage:**

Command-line mode:
```bash
python src/interact.py --mode cli
```

Web interface:
```bash
python src/interact.py --mode web
```

### `quick_test.py`
Simplified testing script for quick model interaction.

**Usage:**
```bash
python src/quick_test.py
```

## Requirements

Make sure you have the required dependencies installed:
```bash
pip install tensorflow>=2.12.0 transformers==4.30.0 gradio
```

## Important Notes

- The model is located in the `model/medical_qa_model_transformers/` directory
- Both scripts assume you're running from the project root directory
- The model may produce inaccurate information (hallucinations)
- Always verify medical information with healthcare professionals

## Example Questions

The chatbot has knowledge about 10+ medical conditions. Here are example questions for each:

### Diabetes
- "What are the symptoms of diabetes?"
- "How is diabetes treated?"
- "What causes high blood sugar?"

### Headaches & Migraines
- "How to treat a headache?"
- "What causes migraines?"
- "What helps with tension headaches?"

### Blood Pressure & Heart Health
- "What causes high blood pressure?"
- "What is heart disease?"
- "What are the symptoms of heart disease?"
- "How to prevent heart problems?"

### Fever & Infections
- "When should I see a doctor for fever?"
- "What causes a fever?"
- "How to reduce fever naturally?"

### Flu & Respiratory Issues
- "What is the flu?"
- "What are flu symptoms?"
- "How to treat a cold?"

### Dehydration
- "How to prevent dehydration?"
- "What are signs of dehydration?"
- "How much water should I drink?"

### Asthma
- "What is asthma?"
- "What triggers asthma attacks?"
- "How to manage asthma symptoms?"

### Arthritis
- "What causes arthritis?"
- "How to treat joint pain?"
- "What is rheumatoid arthritis?"

### Anxiety & Mental Health
- "What are symptoms of anxiety?"
- "How to manage stress?"
- "What helps with panic attacks?"

**Try asking questions about any of these topics!**

## Troubleshooting

If you encounter model loading errors:
1. Ensure you're in the project root directory
2. Verify the model exists in `./model/medical_qa_model_transformers/`
3. Check that all model files are present (config.json, tf_model.h5, etc.)

If Gradio installation fails:
```bash
pip install --upgrade gradio
```
