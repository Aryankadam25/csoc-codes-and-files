[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/PKrwP8I5)
All the resources for this assignment are present on the [Notion Site](https://app.notion.com/p/NLP-Level-1-Sequence-to-Sequence-Modeling-35cc140ca46c80bcaaace5239b4a059c). Ensure that you go through it learn the concepts before proceesing with the assignments

# Assignment: Binary Sentiment Classification

## Objective

Build a sequence-based model (RNN/LSTM/GRU) to predict sentiment polarity (positive or negative) from product review text. Go beyond detecting keywords — the model should learn subtle tone, sarcasm, and emotional cues, encouraging thoughtful model design.

**Data Set:**  [Amazon Reviews Dataset](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews/data)

## Task

#### Description

- Preprocess and tokenize the text (cleaning, padding, truncating).
- Use GloVe or Word2Vec embeddings (trainable or pre-trained).
- Train a sequence model (RNN, LSTM and GRU or their variants preferred) for binary classification.
- Evaluate using accuracy, F1-score, and confusion matrix.
- Analyze errors — especially false positives/negatives where the language is ambiguous or sarcastic.

#### Bonus: Minimal Clue Challenge:

- Pick 5–10 short, ambiguous reviews that failed on the trained model and answer:
    - Why might your model misclassify this?
    - What clues could a human pick up that your model can’t?
    - How would you fix this?

#### Stretch Goals:

- Compare the lengths of reviews that the RNN model predicts correctly versus those predicted by the LSTM/GRU models.
- Hence, analyze how review length or rare words affect performance.
