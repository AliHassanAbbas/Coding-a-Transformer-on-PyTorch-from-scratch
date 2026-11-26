# Build a Transformer from Scratch with PyTorch

An educational, notebook-based implementation of the original **encoder–decoder Transformer** architecture. The project focuses on understanding how attention-based sequence-to-sequence models are assembled, trained, and used for inference—by implementing the core workflow in PyTorch rather than treating the model as a black box.

## Project overview

The notebook walks through a Transformer for **English-to-Italian neural machine translation**, using the **OPUS Books** dataset. It brings together data preparation, tokenization, model components, training, and inference in one practical workflow.

## What this project demonstrates

- **Sequence-to-sequence learning:** an encoder processes the source sentence and a decoder generates the target sequence.
- **Tokenization and vocabulary construction:** a custom WordLevel tokenizer workflow for converting text into token IDs.
- **Embedding layers:** token embeddings and positional information for representing input sequences.
- **Scaled dot-product attention:** query, key, and value projections and attention-weight computation.
- **Multi-head attention:** learning relationships between tokens through multiple attention heads.
- **Encoder and decoder blocks:** composing attention and feed-forward sublayers into a full Transformer.
- **Attention masking:** controlling which positions can be attended to during decoding.
- **Training and inference:** following the model optimization and translation-generation workflow.
- **Experiment tracking:** TensorBoard-based monitoring of training experiments.

## Architecture at a glance

```text
Source sentence
      |
Tokenizer + token IDs
      |
Token embeddings + positional information
      |
Transformer Encoder
      |
Encoded source representation
      |
Transformer Decoder <--- Previous target tokens
      |
Linear projection + vocabulary logits
      |
Next-token prediction / generated translation
```

The encoder–decoder design is useful for tasks where an input sequence is transformed into an output sequence, including machine translation and other conditional generation problems.

## Repository contents

- `Coding_a_Transformer_on_PyTorch_from_scratch_.ipynb` — main implementation notebook.

**[Open the Jupyter notebook](https://github.com/AliHassanAbbas/Coding-a-Transformer-on-PyTorch-from-scratch/blob/main/Coding_a_Transformer_on_PyTorch_from_scratch_.ipynb)**

You can run it in Jupyter Notebook or Google Colab. Install the dependencies imported by the notebook in your environment before executing the cells.

## Suggested learning path

1. Understand the translation dataset and text preprocessing.
2. Inspect vocabulary creation and the tokenizer's text-to-ID conversion.
3. Trace tensor shapes through token and positional embeddings.
4. Follow query, key, and value projections inside scaled dot-product attention.
5. Understand how multi-head attention combines information from multiple heads.
6. Study encoder/decoder blocks and the role of attention masks.
7. Follow the training loop, monitor experiments in TensorBoard, and inspect inference.

## Technical concepts and skills

**PyTorch · Transformer architecture · Encoder–decoder networks · Sequence-to-sequence learning · Neural machine translation · NLP preprocessing · WordLevel tokenization · Vocabulary construction · Token embeddings · Positional embeddings · Scaled dot-product attention · Multi-head attention · Attention masking · Autoregressive decoding · Training loops · TensorBoard experiment tracking**

## Scope and reproducibility

This is an educational implementation intended to make the Transformer architecture and its training workflow easier to study. The notebook is the source of truth for the exact hyperparameters, dependency versions, preprocessing details, and training configuration. Results should not be interpreted as a reproduction of a production-scale or state-of-the-art translation system.

## Author

**Ali Hassan Abbas** — AI Researcher, PyTorch Specialist, and AI Educator.

- [GitHub](https://github.com/AliHassanAbbas)
- [LinkedIn](https://www.linkedin.com/in/alihassanofficial/)
- [YouTube — Mrelan](https://www.youtube.com/@mrelanofficial)
- [Portfolio](https://alihassanabbas.github.io)

---

*Learn the architecture, understand the tensors, implement the components, and experiment with the model.*
