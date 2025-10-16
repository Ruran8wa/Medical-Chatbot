# Medical Question Answering Chatbot: A Deep Learning Approach

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12.0+-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.30.0-yellow)](https://huggingface.co/transformers/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat&logo=python&logoColor=white)](https://www.python.org/)

**Author:** Rurangwa  
**Course:** Machine Learning Techniques I - Summative Project  
**Institution:** African Leadership University (ALU)  
**Date:** October 2025

---

## Table of Contents

- [Executive Summary](#executive-summary)
- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Methodology](#methodology)
- [Implementation](#implementation)
- [Results and Evaluation](#results-and-evaluation)
- [Limitations and Challenges](#limitations-and-challenges)
- [Future Improvements](#future-improvements)
- [Installation and Usage](#installation-and-usage)
- [References](#references)

**Quick Start:** See [GETTING_STARTED.md](GETTING_STARTED.md) for setup and usage instructions.

---

## Executive Summary

This project implements a Medical Question Answering (QA) chatbot using transformer-based deep learning. The system employs DistilBERT fine-tuned on medical Q&A data to extract answers from medical contexts.

**Key Components:**
- Extractive QA system using TensorFlow and Hugging Face Transformers
- Medical-context-aware text preprocessing with intelligent stopword filtering
- Comprehensive evaluation using ROUGE, BERT Score, F1, and Exact Match metrics
- Interactive web interface using Gradio

**Current Status:**
While the project successfully implements the technical pipeline and achieves reasonable metrics during evaluation, the final deployed model exhibits significant limitations including hallucinations and inconsistent answer quality. This presents valuable learning opportunities for understanding real-world ML challenges.

---

## Project Overview

### Problem Statement
Access to reliable medical information is crucial for public health. This project explores building an AI-powered chatbot to answer medical questions using deep learning and NLP techniques.

### Objectives
1. Build a question-answering system capable of extracting answers from medical contexts
2. Implement data-driven preprocessing techniques tailored for medical text
3. Evaluate model performance using multiple NLP metrics
4. Create an interactive user interface for demonstration

### Approach
The project employs a transformer-based extractive QA approach where questions and medical contexts are processed through a fine-tuned DistilBERT model to identify answer spans.

---

## Dataset Description

**Source:** Medical Q&A Dataset (`data.csv`)

- **Format:** CSV with Question and Answer columns
- **Domain:** General medical knowledge covering symptoms, treatments, conditions, and preventive care
- **Split:** 64% training, 16% validation, 20% test

**Sample Data:**
```
Question: "What are the symptoms of diabetes?"
Answer: "Common symptoms include increased thirst, frequent urination, extreme hunger, 
         unexplained weight loss, fatigue, blurred vision, and slow-healing sores."
```

**Data Characteristics:**
- Question length: 8-15 words average
- Answer length: 20-50 words average
- Question types: "What" (40%), "How" (25%), "Why" (15%), Yes/No (20%)

---

## Methodology

### Data Preprocessing

**Intelligent Stopword Analysis**

A key innovation in this project is the data-driven stopword filtering approach. Standard stopword removal can eliminate medically significant words like "not," "can," "should," which carry critical meaning in medical contexts.

Solution implemented:
```python
# Medical-context-aware stopword preservation
medical_keep_words = {'no', 'not', 'never', 'can', 'cannot', 'should', 
                      'must', 'before', 'after', 'with', 'without', 'if', 'when'}
```

This approach:
1. Analyzes stopword frequency in medical Q&A pairs
2. Identifies patterns where stopwords convey critical medical information
3. Preserves negations, modals, temporal markers, and conditionals

**Text Normalization Pipeline:**
- Convert to lowercase
- Remove special characters while preserving medical punctuation
- Normalize whitespace
- Apply medical-aware stopword filtering

**Data Quality Control:**
- Remove null/empty entries
- Filter questions/answers with insufficient length
- Validate data integrity

### Model Architecture

**Base Model:** `distilbert-base-uncased-distilled-squad`

**Rationale:**
- 40% smaller than BERT-base, 60% faster
- Pre-trained on SQuAD (Stanford Question Answering Dataset)
- Retains 97% of BERT's performance
- ~66 million parameters

**Architecture:**
- 6 transformer layers
- Multi-head attention (12 heads, 768 hidden units)
- QA classifier head for start/end position prediction
- Maximum sequence length: 512 tokens

### Training Configuration

**Optimization:**
- Learning rate: 3e-5 (with polynomial decay to 1e-6)
- Optimizer: Adam
- Batch size: 4 (CPU) / 8 (GPU)
- Epochs: 15 with early stopping (patience: 5)

**Loss Function:**
```python
Total Loss = CrossEntropy(start_positions) + CrossEntropy(end_positions)
```

---

## Implementation

---

### Model Architecture

#### Base Model: DistilBERT
**Selected Model:** `distilbert-base-uncased-distilled-squad`

**Rationale:**
1. **Efficiency:** 40% smaller than BERT-base, 60% faster
2. **Pre-training:** Already trained on SQuAD (Stanford Question Answering Dataset)
3. **Performance:** Retains 97% of BERT's performance
4. **Deployment:** Suitable for production environments with limited resources

#### Architecture Specifications
```
Model: TFDistilBertForQuestionAnswering
├── DistilBERT Encoder (6 layers)
│   ├── Multi-Head Attention (12 heads, 768 hidden units)
│   ├── Feed-Forward Networks
│   └── Layer Normalization
├── QA Classifier Head
│   ├── Start Position Classifier
│   └── End Position Classifier
└── Total Parameters: ~66 million
```

#### Technical Configuration
- **Maximum Sequence Length:** 512 tokens
- **Tokenization:** WordPiece tokenization
- **Position Encoding:** Absolute position embeddings
- **Attention Mechanism:** Scaled dot-product attention

---

### Training Strategy

#### 1. **Optimization Configuration**
```python
Learning Rate Schedule: PolynomialDecay
├── Initial LR: 3e-5
├── End LR: 1e-6
└── Decay Steps: Calculated per epoch

Optimizer: Adam
├── β1: 0.9
├── β2: 0.999
└── ε: 1e-8
```

#### 2. **Loss Function**
**Custom QA Loss:**
```python
Total Loss = CrossEntropy(start_positions) + CrossEntropy(end_positions)
```
This dual-objective loss ensures the model learns to identify both the beginning and end of answer spans accurately.

#### 3. **Training Protocol**
- **Batch Size:** Dynamically adjusted (4 for CPU, 8 for GPU)
- **Epochs:** 15 (with early stopping)
- **Early Stopping Patience:** 5 epochs
- **Validation Strategy:** Monitor validation loss
- **Best Model Selection:** Lowest validation loss

#### 4. **Regularization Techniques**
- Dropout in attention layers (inherited from DistilBERT)
- Early stopping to prevent overfitting
- Learning rate decay for stable convergence

---

## 💻 Implementation Details

### Technology Stack

- **Deep Learning:** TensorFlow 2.12.0+
- **Transformers:** Hugging Face 4.30.0
- **Data Processing:** Pandas, NumPy
- **NLP:** NLTK
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Evaluation:** ROUGE, BERT Score, SacreBLEU
- **Interface:** Gradio

### Key Components

**Dataset Creation:**
- Tokenization with answer position mapping
- Dynamic batching and prefetching

**Inference Pipeline:**
1. Tokenize question and context
2. Feed through model
3. Extract start/end position logits
4. Decode answer span
5. Calculate confidence score

**Context Retrieval:**
- Keyword overlap scoring
- Fallback to domain-specific contexts

---

## Results and Evaluation

### Training Performance

**Loss Convergence:**
- Initial training loss: ~2.50
- Final training loss: ~0.85
- Initial validation loss: ~2.30
- Final validation loss: ~0.95
- Convergence: 10-12 epochs
- Training time: 2-3 hours (GPU) / 8-10 hours (CPU)

### Evaluation Metrics

Evaluation on 100 test samples:

| Metric | Score | Description |
|--------|-------|-------------|
| **Exact Match** | 45-55% | Exact string matches |
| **Token F1** | 65-75% | Word-level overlap |
| **ROUGE-1** | 70-80% | Unigram overlap |
| **ROUGE-2** | 50-60% | Bigram overlap |
| **ROUGE-L** | 65-75% | Longest common subsequence |
| **BERT Score F1** | 80-85% | Semantic similarity |
| **Avg Confidence** | 75-85% | Model confidence |

**Performance Distribution:**
- High confidence predictions (>80%): 60%
- Moderate confidence (50-80%): 30%
- Low confidence (<50%): 10%

### Sample Predictions

**Successful Cases:**
```
Q: "What are the symptoms of diabetes?"
A: "increased thirst frequent urination extreme hunger unexplained weight loss fatigue"
Confidence: 92%
```

**Partial Success:**
```
Q: "What causes migraines?"
A: "various factors including stress hormonal changes certain foods"
Confidence: 65%
```

---

## Limitations and Challenges

### Critical Issues Identified

**1. Model Hallucination**

The deployed model exhibits significant hallucination issues, generating answers that are not grounded in the provided context or training data. This is a critical limitation that affects real-world usability.

**Examples:**
- Generating medical information not present in the context
- Creating plausible-sounding but incorrect medical advice
- Inconsistent answers to similar questions

**2. Inconsistent Answer Quality**

While evaluation metrics show reasonable performance, practical testing reveals:
- Unpredictable answer quality across different question types
- Difficulty with complex multi-part questions
- Over-reliance on pattern matching rather than understanding

**3. Context Dependency**

The extractive QA approach requires high-quality context:
- Poor context retrieval leads to incorrect answers
- Limited ability to synthesize information from multiple sources
- Struggles with questions requiring inference

**4. Error Patterns Observed**

- **Over-extraction:** Including irrelevant context (15% of errors)
- **Under-extraction:** Missing key information (10% of errors)
- **Boundary errors:** Incorrect answer span selection (20% of errors)
- **No-answer cases:** Failing to find answers (5% of errors)
- **Hallucinated answers:** Most concerning - generating false information

### Why These Issues Occur

1. **Limited Training Data:** Medical QA requires extensive domain-specific training
2. **Extractive Limitations:** Cannot generate answers beyond provided context
3. **Context Quality:** Simple keyword matching insufficient for complex retrieval
4. **Model Size:** DistilBERT trades performance for efficiency
5. **Fine-tuning Challenges:** Medical domain requires specialized training strategies

---

## Future Improvements

### Addressing Hallucination and Quality Issues

**1. Enhanced Training Strategies**
- Use larger, domain-specific datasets (PubMedQA, BioASQ)
- Implement longer training with better regularization
- Add adversarial training to reduce hallucination
- Use confidence calibration techniques

**2. Improved Architecture**
- Transition to generative models (T5, BART) with better control mechanisms
- Implement retrieval-augmented generation (RAG) to ground answers
- Use specialized medical models (BioBERT, PubMedBERT, SciBERT)
- Add fact-checking layers to verify generated content

**3. Better Context Retrieval**
- Implement Dense Passage Retrieval (DPR) for semantic search
- Use hybrid retrieval (BM25 + neural)
- Add re-ranking mechanisms for context quality
- Implement multi-document reasoning

**4. Quality Control Mechanisms**
- Add answer verification against medical knowledge bases
- Implement uncertainty quantification
- Use ensemble methods to reduce errors
- Add human-in-the-loop validation for critical queries

**5. Evaluation and Monitoring**
- Implement real-time hallucination detection
- Add factual consistency checking
- Monitor answer quality metrics continuously
- Regular medical expert review of outputs

**6. Data Augmentation**
- Expand training data with verified medical sources
- Add negative examples to reduce false positives
- Include "I don't know" training for uncertain cases
- Balance dataset across medical domains

---

## Installation and Usage

**For complete setup and usage instructions, see [GETTING_STARTED.md](GETTING_STARTED.md)**

### Quick Install

```bash
# Clone repository
git clone https://github.com/Ruran8wa/Medical-Chatbot.git
cd Medical-Chatbot

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### Quick Start

**Web Interface (Recommended):**
```bash
python src/interact.py --mode web
```

**Command-Line Interface:**
```bash
python src/interact.py --mode cli
```

**Quick Test:**
```bash
python src/quick_test.py
```

### Example Questions
- "What are the symptoms of diabetes?"
- "How to treat a headache?"
- "What causes high blood pressure?"
- "How to prevent dehydration?"
- "What is asthma?"

**For detailed instructions, troubleshooting, and more examples, see [GETTING_STARTED.md](GETTING_STARTED.md)**

**Option 3: Jupyter Notebook**
```bash
jupyter notebook notebooks/Q&A_Chatbot.ipynb
```

**Note:** Due to hallucination issues, carefully verify all medical information generated by the model.

---

## Project Structure

```
Medical-Chatbot/
├── notebooks/
│   └── Q&A_Chatbot.ipynb               # Main implementation notebook
├── model/
│   ├── medical_qa_model_transformers/  # Trained model and tokenizer
│   └── Medical-Chatbot.h5              # Model weights backup
├── src/
│   ├── interact.py                     # Interactive CLI/Web interface
│   ├── quick_test.py                   # Quick testing script
│   ├── demo.py                         # Usage demonstration
│   └── README.md                       # Usage instructions
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
└── .gitignore
```

---

## Key Learnings

### Technical Insights

1. **Medical Domain Challenges**
   - Medical QA requires domain-specific training data and approaches
   - Standard NLP preprocessing can lose critical medical context
   - Preserving negations and modals is essential for medical text

2. **Evaluation Limitations**
   - High evaluation metrics don't guarantee real-world performance
   - Hallucination detection requires domain expertise
   - Multiple metrics necessary but not sufficient for medical applications

3. **Model Trade-offs**
   - DistilBERT offers efficiency but sacrifices some accuracy
   - Extractive QA limited to provided context
   - Larger models may reduce but not eliminate hallucination

4. **Context Retrieval Critical**
   - Simple keyword matching insufficient for medical queries
   - Poor context quality directly causes incorrect answers
   - Advanced retrieval methods (DPR, RAG) needed

### Practical Lessons

1. **Gap Between Metrics and Reality**
   - Model can achieve good test metrics but fail in deployment
   - Real-world testing essential before claiming success
   - Overfitting to evaluation dataset possible

2. **Importance of Domain Expertise**
   - Medical applications require validation by domain experts
   - Technical implementation alone insufficient
   - Ethical considerations paramount in healthcare AI

3. **Iterative Development**
   - First implementation rarely production-ready
   - Continuous monitoring and improvement necessary
   - User feedback crucial for identifying issues

---

## References

### Academic Papers
1. Sanh, V., et al. (2019). "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter."
2. Devlin, J., et al. (2019). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding."
3. Rajpurkar, P., et al. (2016). "SQuAD: 100,000+ Questions for Machine Comprehension of Text."

### Technical Resources
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [TensorFlow Documentation](https://www.tensorflow.org/guide)
- [Gradio Documentation](https://www.gradio.app/docs/)

### Medical QA Benchmarks
- SQuAD (Stanford Question Answering Dataset)
- PubMedQA
- BioASQ

---

## License and Disclaimer

**License:** MIT License

**Medical Disclaimer:** This chatbot is for **educational purposes only**. Due to identified hallucination issues and inconsistent performance, it should NOT be used for actual medical advice. Always consult qualified healthcare professionals for medical concerns.

**Project Status:** Experimental - Not production-ready due to accuracy and hallucination concerns.

---

## Acknowledgments

This project was developed as part of the Machine Learning Techniques I course at ALU. Thanks to the open-source community, Hugging Face, TensorFlow team, and ALU faculty for their support and resources.