All the resources for this assignment are present on the [Notion Site](https://square-sapphire-b20.notion.site/NLP-Level-2-Sequence-Learning-and-Attention-Mechanisms-37cc140ca46c80c6a54fcd9868104fd0). Ensure that you go through it to learn the concepts before proceeding with the assignments.

# Assignment: Neural Machine Translation (X to Y language)

## Objective

Build a sequence-to-sequence model to perform machine translation. Start simple with an encoder-decoder architecture, extend it using an attention mechanism, and finally implement a transformer-based version.

## Task

#### Description

- **Part 1 (Seq2Seq without Attention):** Build an encoder-decoder model using LSTMs or GRUs.
- **Part 2 (Add Attention):** Integrate Bahdanau or Luong attention into your encoder-decoder model and demonstrate how attention improves performance or convergence.
- **Part 3 (Transformer):** Use pre-trained transformer models from Hugging Face for translation and fine-tune them as needed on your dataset.
- **Evaluation:** Evaluate the models using the BLEU score and compare the performance across all three architectures.

#### Bonus: Attention Lens Challenge:

- Choose 3–5 translation examples and visualize the attention weights from your encoder-decoder model with attention (Part 2).
- Reflect on where your model is attending while generating each word.
- Analyze the visualizations to identify any surprising patterns or failures in focus.

#### Submission Guidelines:

- Write a concise analytical report in LaTeX (via Overleaf) and submit it in PDF format only.
- Focus strictly on your analysis, approach, and reasoning rather than surface-level descriptions.
- Ensure everything (code files and the PDF report) is pushed to the personal repository generated via the CSOC'26 GitHub Classroom link. 
- Adhere strictly to the deadlines, as they will not be extended.
