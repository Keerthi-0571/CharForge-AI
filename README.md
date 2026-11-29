# CharForge-AI

### Character-Level Text Generation Using a Bigram Language Model

CharForge-AI is a Python-based character-level text generation project that learns character patterns from a dataset of names and generates new name-like sequences.

Developed as part of the **SkillNexis Generative AI & LLM Development Internship – Week 2**.

## Features

- Character-level text tokenization
- Custom vocabulary with encoding and decoding
- Bigram Language Model implemented using Python and NumPy
- Model training with cross-entropy loss and Adam optimization
- Training and validation loss tracking
- Temperature-based text generation
- Starter-character generation
- Model saving and loading
- Automated unit tests

## Tech Stack

- Python
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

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

## Installation

Clone the repository:

```bash
git clone https://github.com/Keerthi-0571/CharForge-AI.git
cd CharForge-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train the model:

```bash
python train.py
```

Generate names:

```bash
python generate.py
```

Generate names beginning with a specific sequence:

```bash
python generate.py --starter ka -n 5
```

## Testing

```bash
python -m unittest discover -s tests -v
```

**Test Results:** 14 tests passed.

## Results

- Dataset: 341 unique names
- Vocabulary: 26 characters
- Best validation loss: 2.538
- Generated samples and training results are available in the `results/` folder.

## Author

**K S Keerthi**

GitHub: https://github.com/Keerthi-0571

---

*Built for learning character-level language modeling and foundational LLM concepts.*
