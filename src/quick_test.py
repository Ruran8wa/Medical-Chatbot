#!/usr/bin/env python3
"""
Quick test script for the Medical Chatbot
Simple command-line interaction without extra features.
"""

import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from transformers import AutoTokenizer, TFDistilBertForQuestionAnswering

# Load model
print("Loading model...")
model_path = "./model/medical_qa_model_transformers"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = TFDistilBertForQuestionAnswering.from_pretrained(model_path)
print("Model loaded!\n")

# Default medical context
default_context = """
Medical information about common health conditions: Diabetes is a chronic condition 
affecting blood sugar levels with symptoms including increased thirst, frequent urination, 
and fatigue. High blood pressure (hypertension) occurs when blood force against artery 
walls is too high. Common cold symptoms include runny nose, sore throat, and cough. 
Headaches can be tension-type or migraines causing pain and discomfort. Fever indicates 
body temperature elevation usually due to infection. Proper hydration, rest, and consulting 
healthcare professionals are important for managing health conditions.
"""

def ask_question(question, context=None):
    """Ask a question and get an answer."""
    if context is None:
        context = default_context
    
    # Tokenize
    inputs = tokenizer(
        question,
        context,
        max_length=512,
        truncation=True,
        padding='max_length',
        return_tensors="tf"
    )
    
    # Get predictions
    outputs = model(inputs)
    
    # Extract answer
    start_idx = tf.argmax(outputs.start_logits, axis=1)[0].numpy()
    end_idx = tf.argmax(outputs.end_logits, axis=1)[0].numpy()
    
    if end_idx < start_idx:
        end_idx = start_idx + 5
    
    answer_tokens = inputs["input_ids"][0][start_idx:end_idx+1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    
    # Calculate confidence
    start_probs = tf.nn.softmax(outputs.start_logits, axis=1)[0]
    end_probs = tf.nn.softmax(outputs.end_logits, axis=1)[0]
    confidence = float((start_probs[start_idx] + end_probs[end_idx]) / 2)
    
    return answer, confidence


# Interactive loop
print("Medical Chatbot Ready!")
print("Type 'quit' to exit\n")
print("="*60)

while True:
    question = input("\nYour Question: ").strip()
    
    if question.lower() in ['quit', 'exit', 'q']:
        print("\nGoodbye!")
        break
    
    if not question:
        continue
    
    answer, confidence = ask_question(question)
    
    print(f"\nAnswer: {answer}")
    print(f"Confidence: {confidence:.1%}")
    print("-"*60)
