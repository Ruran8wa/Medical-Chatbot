#!/usr/bin/env python3
"""
Demo script showing how to use the medical chatbot
This script demonstrates the usage without actually running the model.
"""

print("""
╔══════════════════════════════════════════════════════════════════╗
║     Medical Question Answering Chatbot - Usage Demo             ║
╚══════════════════════════════════════════════════════════════════╝

This demo shows how to interact with your trained medical chatbot model.

SETUP:
------
1. Install dependencies:
   pip install -r requirements.txt

2. Ensure your model is in: ./model/medical_qa_model_transformers/

USAGE OPTIONS:
--------------

Option 1: Command-Line Interface (CLI)
   python src/interact.py --mode cli
   
   Example interaction:
   > Your Question: What are the symptoms of diabetes?
   > 
   > Answer: increased thirst frequent urination extreme hunger 
   >         unexplained weight loss fatigue
   > Confidence: 85.2%

Option 2: Web Interface (Gradio)
   python src/interact.py --mode web
   
   This will launch a web interface at http://localhost:7860
   You can share it publicly with a generated link.

Option 3: Quick Test Script
   python src/quick_test.py
   
   Minimal script for quick testing without extra features.

EXAMPLE QUESTIONS:
------------------
• What are the symptoms of diabetes?
• How to treat a headache?
• What causes high blood pressure?
• How to prevent dehydration?
• What is the flu?
• When should I see a doctor for fever?

PROGRAMMATIC USAGE:
-------------------
You can also use the chatbot in your own Python scripts:

    from src.interact import MedicalChatbot
    
    # Initialize
    chatbot = MedicalChatbot()
    
    # Ask a question
    result = chatbot.answer_question("What are the symptoms of diabetes?")
    
    # Access results
    print(result['answer'])        # The answer text
    print(result['confidence'])    # Confidence score (0-1)
    print(result['context_used'])  # Context that was used

IMPORTANT WARNINGS:
-------------------
⚠️  This model may produce hallucinations (false information)
⚠️  Always verify medical information with healthcare professionals
⚠️  This is for educational purposes only
⚠️  Not suitable for actual medical diagnosis or treatment

For more information, see:
- src/README.md for detailed usage instructions
- Main README.md for project documentation

╔══════════════════════════════════════════════════════════════════╗
║  Ready to try? Run one of the commands above to get started!    ║
╚══════════════════════════════════════════════════════════════════╝
""")
