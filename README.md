# Transformer Decoder Block using PyTorch

## Project Overview

This project implements a Transformer Decoder Block using PyTorch. The decoder is one of the most important components of modern Large Language Models (LLMs) such as GPT, LLaMA, Gemma, Mistral, Qwen, DeepSeek and Phi.

The project demonstrates how self-attention, positional encoding, feed forward networks, residual connections and layer normalization work together inside a Transformer Decoder.

---

## Features

- Multi-Head Self Attention
- Feed Forward Neural Network
- Residual Connections
- Layer Normalization
- Dropout Regularization
- Sinusoidal Positional Encoding
- PyTorch Implementation
- Modular Code Structure

---

## Project Structure

```
Week1_TransformerDecoder
│
├── attention.py
├── decoder.py
├── feedforward.py
├── positional_encoding.py
├── main.py
├── requirements.txt
├── README.md
└── venv/
```

---

## Technologies Used

- Python 3.12
- PyTorch 2.7.1
- TorchVision
- TorchAudio

---

## Decoder Architecture

The decoder block consists of:

1. Multi-Head Self Attention
2. Add & Layer Normalization
3. Feed Forward Network
4. Add & Layer Normalization
5. Dropout

---

## Input

Random Tensor

Shape:

```
(batch_size, sequence_length, embedding_dimension)
```

Example:

```
(2, 10, 512)
```

---

## Output

The decoder returns an output tensor having the same shape as the input.

Example:

```
torch.Size([2, 10, 512])
```

---

## How to Run

Create virtual environment

```
py -3.12 -m venv venv
```

Activate

```
venv\Scripts\activate
```

Install requirements

```
pip install -r requirements.txt
```

Run

```
python main.py
```

---

## Sample Output

```
Transformer Decoder Block

Input Shape:
torch.Size([2,10,512])

Output Shape:
torch.Size([2,10,512])
```

---

## Applications

- GPT Models
- LLaMA
- Gemma
- Mistral
- Qwen
- DeepSeek
- Phi Models

---

## Author

AI Internship Project

Transformer Decoder Block using PyTorch