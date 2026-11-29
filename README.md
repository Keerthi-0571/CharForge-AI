# CharForge-AI 🧠

![CharForge-AI Banner](assets/CharForge-AI%20GitHub%20Banner%20(1).png)

### Character-Level Text Generation Using a Bigram Language Model

**CharForge-AI** is a Python-based character-level text generation project that learns patterns from a dataset of names and generates new name-like sequences using a Bigram Language Model.

Developed as part of the **SkillNexis Generative AI & LLM Development Internship – Week 2**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-orange)
![Model](https://img.shields.io/badge/Model-Bigram_Language_Model-purple)
![Tests](https://img.shields.io/badge/Tests-14%20Passed-success)

## ✨ Features

- Character-level text tokenization
- Custom vocabulary with encoding and decoding
- Bigram Language Model implemented using Python and NumPy
- Model training with cross-entropy loss and Adam optimization
- Training and validation loss tracking
- Temperature-based text generation
- Starter-character generation
- Model saving and loading
- Automated unit testing

## 🛠️ Tech Stack

- Python
- NumPy
- Matplotlib
- Jupyter Notebook

## 📁 Project Structure

```text
CharForge-AI/
├── charlm/
├── data/
├── docs/
├── models/
├── notebooks/
├── results/
├── tests/
├── generate.py
├── train.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/Keerthi-0571/CharForge-AI.git
cd CharForge-AI
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

## 🚀 Run the Project

**Train the model**

```bash
python train.py
```

**Generate names**

```bash
python generate.py
```

**Generate names starting with a specific sequence**

```bash
python generate.py --starter ka -n 5
```

## 🧪 Testing

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

**Test Results: 14/14 tests passed.**

## 📊 Model Results

| Metric | Result |
|---|---:|
| Dataset | 341 unique names |
| Vocabulary | 26 characters |
| Best validation loss | 2.538 |
| Automated tests | 14 passed |

### Training and Validation Loss

![Training Loss Curve](results/loss_curve.png)

## 💡 Sample Generated Names

### Generation with Starter: `ka`

```text
kakan
kavan
kavi
ka
karllarun
```

Generated samples and training results are available in the `results/` directory.

## 👩‍💻 Author

**K S Keerthi**

- GitHub: [Keerthi-0571](https://github.com/Keerthi-0571)
- Project Repository: [CharForge-AI](https://github.com/Keerthi-0571/CharForge-AI)

---

*Built to explore character-level language modeling and foundational LLM concepts.*
