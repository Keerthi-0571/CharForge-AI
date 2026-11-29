# Character-Level Name Generator

**Skill Nexis | LLM Development | Week 2 – Mini Project 2**

A small language model built from scratch with NumPy. It learns which character tends to follow which in a list of names (a **bigram** model), then generates new name-like strings from nothing or from a starter such as `ka`.

## Features
- Dataset preparation, character vocabulary, and encoding/decoding
- Separate training and validation sets (split by whole name)
- Bigram model with its own gradient and Adam optimizer, no deep-learning library needed
- Training and validation loss recorded every 100 steps, with a loss curve
- Early stopping: the weights with the best validation loss are kept
- Generation from an optional starter, with temperature control
- Saved model, results files and ten generated samples
- Unit tests, including a numerical check of the gradient

## Project structure
```
char-name-generator/
├── charlm/
│   ├── data.py              # load names, vocabulary, encode/decode, split, pairs
│   └── model.py             # BigramModel: loss, gradient, training, generation, save/load
├── train.py                 # trains the model and writes all deliverables
├── generate.py              # command-line name generator
├── data/names.txt           # 341 given names (CC0)
├── notebooks/Week2_Character_Level_Generator.ipynb   # training notebook
├── models/bigram_model.npz  # saved model
├── results/                 # losses.csv, loss_curve.png, metrics.json, samples_*.txt
├── tests/test_charlm.py
├── docs/assignment2.md      # Assignment 2 write-up
└── requirements.txt
```

## Setup
```bash
git clone <your-repo-url>
cd char-name-generator
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
**Train** (takes a few seconds):
```bash
python train.py
```
Use your own names file with `python train.py --data path/to/names.txt` (one name per line).

**Generate names** from the saved model:
```bash
python generate.py                         # 10 names
python generate.py --starter ka -n 5       # names that start with "ka"
python generate.py --temperature 0.7       # safer, more typical names
```

**Notebook:** open `notebooks/Week2_Character_Level_Generator.ipynb` in Jupyter, VS Code or Google Colab and run all cells. It is self-contained and recreates the dataset if the `data` folder is missing.

## Results
| Measure | Training loss | Validation loss |
|---------|:-------------:|:---------------:|
| Random guessing, ln(26) | 3.258 | 3.258 |
| Untrained model | 3.261 | 3.265 |
| Best (step 500, weights kept) | 2.346 | 2.538 |
| End of training (step 3000) | 2.339 | 2.626 |

Validation loss is lowest at step 500 and then rises while training loss stays flat, a mild case of overfitting expected with 341 names.

Ten samples from the trained model (five free, then starters `a`, `k`, `sh`, `m`, `ri`):
`maa`, `cosasthasari`, `uesha`, `kh`, `amititraslar`, `asan`, `kharaf`, `sh`, `men`, `ria`

![Loss curve](results/loss_curve.png)

See [docs/assignment2.md](docs/assignment2.md) for the full write-up.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Limitations
- A bigram model sees only the previous character, so it cannot judge the length or overall shape of a name. Some samples run too long or stop too early.
- With 341 names the model overfits quickly, so early stopping is used.
- Results vary slightly if you change the seed, the data or the split.

## Author
K S Keerthi
