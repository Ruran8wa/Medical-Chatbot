#!/usr/bin/env python3
"""
Medical Chatbot Interactive Script
Allows users to interact with the trained model via command line or web interface.
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from transformers import AutoTokenizer, TFDistilBertForQuestionAnswering

# Medical context templates
MEDICAL_CONTEXTS = {
    "diabetes": "Diabetes is a chronic condition affecting blood sugar levels. Type 1 diabetes occurs when the pancreas produces little or no insulin. Type 2 diabetes occurs when the body becomes resistant to insulin or doesn't produce enough. Common symptoms include increased thirst, frequent urination, extreme hunger, unexplained weight loss, fatigue, blurred vision, and slow-healing sores. Treatment includes insulin therapy, medications, diet management, and regular exercise.",
    
    "hypertension": "High blood pressure (hypertension) occurs when blood force against artery walls is consistently too high. Normal blood pressure is below 120/80 mmHg. Risk factors include obesity, lack of exercise, high salt intake, stress, and genetics. Treatment includes lifestyle changes such as diet modification, regular exercise, stress management, and medications like ACE inhibitors, diuretics, or beta-blockers.",
    
    "fever": "Fever is a temporary increase in body temperature, often due to illness. Normal body temperature is around 98.6°F (37°C). Fever above 100.4°F (38°C) indicates infection or illness. Common causes include viral infections, bacterial infections, heat exhaustion, and inflammatory conditions. Treatment includes rest, hydration, acetaminophen or ibuprofen, and seeking medical attention if fever exceeds 103°F or persists.",
    
    "headache": "Headaches can be primary (like migraines or tension headaches) or secondary (caused by another condition). Tension headaches are the most common type, causing mild to moderate pain. Migraines cause severe throbbing pain, often with nausea and light sensitivity. Treatment includes rest, hydration, over-the-counter pain relievers like acetaminophen or ibuprofen, stress management, and avoiding triggers.",
    
    "cold": "The common cold is a viral infection of the upper respiratory tract. Symptoms include runny nose, sore throat, cough, congestion, sneezing, and mild body aches. It typically lasts 7-10 days. Treatment includes rest, fluids, over-the-counter medications for symptom relief, throat lozenges, and humidifiers. Antibiotics are not effective against viruses.",
    
    "flu": "Influenza (flu) is a respiratory illness caused by influenza viruses. Symptoms include high fever, severe body aches, fatigue, dry cough, headache, and sometimes gastrointestinal symptoms. Treatment includes rest, fluids, antiviral medications if prescribed within 48 hours of symptom onset, and over-the-counter medications for symptom relief.",
    
    "dehydration": "Dehydration occurs when the body loses more fluids than it takes in. Symptoms include thirst, dry mouth, fatigue, dizziness, dark urine, and decreased urination. Prevention includes drinking plenty of water, especially during exercise, hot weather, or illness. Treatment includes oral rehydration solutions, water, and in severe cases, intravenous fluids.",
    
    "asthma": "Asthma is a chronic respiratory condition causing airway inflammation and narrowing. Symptoms include wheezing, shortness of breath, chest tightness, and coughing. Triggers include allergens, exercise, cold air, and stress. Treatment includes quick-relief inhalers (bronchodilators) for acute symptoms and long-term control medications (corticosteroids) to prevent attacks.",
    
    "allergy": "Allergies occur when the immune system reacts to harmless substances. Common allergens include pollen, dust mites, pet dander, certain foods, and insect stings. Symptoms include sneezing, itchy eyes, runny nose, skin rashes, and in severe cases, anaphylaxis. Treatment includes avoiding allergens, antihistamines, nasal corticosteroids, and in severe cases, epinephrine.",
    
    "infection": "Infections are caused by harmful microorganisms including bacteria, viruses, fungi, or parasites. Symptoms vary by type but may include fever, pain, inflammation, fatigue, and localized symptoms. Bacterial infections may require antibiotics, while viral infections typically resolve on their own with supportive care. Prevention includes good hygiene, vaccination, and avoiding contact with sick individuals."
}


class MedicalChatbot:
    def __init__(self, model_path="./model/medical_qa_model_transformers"):
        """Initialize the medical chatbot with trained model."""
        print("Loading Medical Chatbot...")
        print(f"Model path: {model_path}")
        
        try:
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = TFDistilBertForQuestionAnswering.from_pretrained(model_path)
            self.max_length = 512
            print("✓ Model loaded successfully!")
            
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("\nPlease ensure the model is in the correct location:")
            print(f"  {os.path.abspath(model_path)}")
            sys.exit(1)
    
    def find_relevant_context(self, question):
        """Find the most relevant medical context based on question keywords."""
        question_lower = question.lower()
        
        # Check for keywords in question
        for keyword, context in MEDICAL_CONTEXTS.items():
            if keyword in question_lower:
                return context
        
        # Check for related terms
        related_terms = {
            "sugar": "diabetes",
            "blood pressure": "hypertension",
            "bp": "hypertension",
            "temperature": "fever",
            "migraine": "headache",
            "cough": "cold",
            "influenza": "flu",
            "water": "dehydration",
            "breathing": "asthma",
            "wheeze": "asthma",
            "allergic": "allergy",
            "bacteria": "infection",
            "virus": "infection"
        }
        
        for term, keyword in related_terms.items():
            if term in question_lower:
                return MEDICAL_CONTEXTS[keyword]
        
        # Default context
        return "This is a medical question that may require professional consultation. Common health concerns include managing chronic conditions, recognizing symptoms, understanding treatments, and maintaining preventive care through healthy lifestyle choices."
    
    def answer_question(self, question, context=None):
        """Generate answer for the given question."""
        # Clean question
        question = question.strip()
        if not question:
            return {
                "answer": "Please provide a question.",
                "confidence": 0.0,
                "context_used": ""
            }
        
        # Get context
        if context is None:
            context = self.find_relevant_context(question)
        
        try:
            # Tokenize
            inputs = self.tokenizer(
                question,
                context,
                max_length=self.max_length,
                truncation=True,
                padding='max_length',
                return_tensors="tf"
            )
            
            # Get predictions
            outputs = self.model({
                'input_ids': inputs['input_ids'],
                'attention_mask': inputs['attention_mask']
            })
            
            # Extract answer span
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits
            
            start_idx = tf.argmax(start_logits, axis=1)[0].numpy()
            end_idx = tf.argmax(end_logits, axis=1)[0].numpy()
            
            # Ensure valid span
            if end_idx < start_idx:
                end_idx = start_idx + 10
            
            # Extract answer
            answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
            answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True)
            
            # Calculate confidence
            start_probs = tf.nn.softmax(start_logits, axis=1)[0]
            end_probs = tf.nn.softmax(end_logits, axis=1)[0]
            confidence = float((start_probs[start_idx] + end_probs[end_idx]) / 2)
            
            # Clean answer
            if not answer or answer.strip() == "":
                answer = "I couldn't find a specific answer. Please consult a healthcare professional."
                confidence = 0.0
            
            return {
                "answer": answer.strip(),
                "confidence": confidence,
                "context_used": context[:200] + "..." if len(context) > 200 else context
            }
            
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "confidence": 0.0,
                "context_used": ""
            }


def run_cli():
    """Run command-line interface."""
    print("\n" + "="*70)
    print("Medical Question Answering Chatbot - CLI Mode")
    print("="*70)
    print("\nWARNING: This is an educational tool only.")
    print("Always consult healthcare professionals for medical advice.")
    print("\nType 'quit' or 'exit' to stop.")
    print("="*70 + "\n")
    
    # Initialize chatbot
    chatbot = MedicalChatbot()
    
    # Interaction loop
    while True:
        try:
            # Get question
            question = input("\nYour Question: ").strip()
            
            # Check for exit
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nThank you for using the Medical Chatbot. Stay healthy!")
                break
            
            if not question:
                continue
            
            # Get answer
            print("\nProcessing...")
            result = chatbot.answer_question(question)
            
            # Display result
            print("\n" + "-"*70)
            print(f"Answer: {result['answer']}")
            print(f"\nConfidence: {result['confidence']:.1%}")
            
            if result['confidence'] < 0.5:
                print("\n⚠ Low confidence - Please verify this information")
            
            print("-"*70)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Exiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")


def run_gradio():
    """Run Gradio web interface."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio not installed. Installing...")
        os.system("pip install gradio")
        import gradio as gr
    
    print("\n" + "="*70)
    print("Medical Question Answering Chatbot - Web Interface")
    print("="*70)
    
    # Initialize chatbot
    chatbot = MedicalChatbot()
    
    def chat_interface(question, chat_history):
        """Process question and update chat history."""
        if not question.strip():
            return "", chat_history
        
        result = chatbot.answer_question(question)
        
        # Format response
        response = f"""**Answer:** {result['answer']}

**Confidence:** {result['confidence']:.1%}

---
⚠️ *This is for educational purposes only. Always consult healthcare professionals for medical advice.*
        """
        
        chat_history.append([question, response])
        return "", chat_history
    
    # Create interface
    with gr.Blocks(title="Medical Q&A Chatbot") as interface:
        gr.Markdown("""
        # Medical Question Answering Chatbot
        
        Ask medical questions and get AI-generated answers based on the trained model.
        
        **⚠️ IMPORTANT:** This chatbot may produce inaccurate information (hallucinations). 
        Always verify medical information with qualified healthcare professionals.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                question_input = gr.Textbox(
                    label="Your Medical Question",
                    placeholder="E.g., What are the symptoms of diabetes?",
                    lines=3
                )
                
                with gr.Row():
                    submit_btn = gr.Button("Ask", variant="primary")
                    clear_btn = gr.Button("Clear")
                
                gr.Markdown("### Example Questions:")
                examples = [
                    "What are the symptoms of diabetes?",
                    "How to treat a headache?",
                    "What causes high blood pressure?",
                    "How to prevent dehydration?",
                    "What is the flu?",
                ]
                
                for example in examples:
                    btn = gr.Button(example, size="sm")
                    btn.click(fn=lambda x=example: x, outputs=question_input)
            
            with gr.Column(scale=2):
                chatbot_ui = gr.Chatbot(label="Conversation", height=500)
        
        # Event handlers
        submit_btn.click(
            fn=chat_interface,
            inputs=[question_input, chatbot_ui],
            outputs=[question_input, chatbot_ui]
        )
        
        question_input.submit(
            fn=chat_interface,
            inputs=[question_input, chatbot_ui],
            outputs=[question_input, chatbot_ui]
        )
        
        clear_btn.click(
            fn=lambda: ("", []),
            outputs=[question_input, chatbot_ui]
        )
    
    # Launch
    print("\nLaunching web interface...")
    interface.launch(share=True, server_name="0.0.0.0")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Medical Chatbot Interactive Interface")
    parser.add_argument(
        "--mode",
        choices=["cli", "web"],
        default="cli",
        help="Interface mode: 'cli' for command line or 'web' for Gradio interface"
    )
    
    args = parser.parse_args()
    
    if args.mode == "cli":
        run_cli()
    else:
        run_gradio()
