# Assignment 2: Language Model Training

**Skill Nexis | LLM Development | Week 2**
**Name:** K S Keerthi

All numbers below come from running `python train.py` (seed 42) and are saved in `results/metrics.json`. The same steps appear, with live output, in `notebooks/Week2_Character_Level_Generator.ipynb`.

---

## 1. Prepare a small openly licensed text dataset
- **Dataset:** a list of 341 unique given names from several regions, one per line (`data/names.txt`).
- **License:** written for this project and released for free use (CC0), so there are no copyright concerns.
- **Cleaning:** names are lowercased, non-letter entries are dropped, and duplicates are removed (`load_names`).
- **Why names:** they are short, so a small model can learn their patterns quickly, and the output is easy to judge by eye.

## 2. Build a character vocabulary
The vocabulary has **26 symbols**: the 25 letters that appear in the data and a boundary character `.` at index 0. The boundary marks the start and end of every name (`.ananya.`), so the model can learn how names begin and finish. The vocabulary is two lookup tables: `stoi` (character to number) and `chars` (number to character).

## 3. Implement text encoding and decoding
`encode` turns a string into a list of integers and `decode` reverses it. The test suite and the notebook both check that decoding the encoding of every name returns the original name. Encoding a character that is not in the vocabulary raises a clear error.

Example: `ananya` becomes `[1, 14, 1, 14, 24, 1]` and decodes back to `ananya`.

## 4. Create separate training and validation data
Names are split **90% / 10% by whole name**: 307 training names (1,990 character pairs) and 34 validation names (227 pairs). Splitting by name means no name appears in both sets, so the validation loss honestly measures performance on unseen names. Each name becomes (current character, next character) pairs, for example `. -> a`, `a -> n`, `n -> a`, `a -> .`.

## 5. Train a bigram language model and record its losses
**Model:** a 26 x 26 table of scores. Row `x` gives the scores for the next character after `x`. Softmax turns a row into probabilities. It is written from scratch in NumPy, including the gradient, which the tests check against a numerical estimate.

**Training:** cross-entropy loss, Adam optimizer, learning rate 0.05, batches of 256 pairs, 3,000 steps. Losses are measured on the full training and validation sets every 100 steps (`results/losses.csv`, `results/loss_curve.png`).

| Measure | Training loss | Validation loss |
|---------|:-------------:|:---------------:|
| Random guessing, ln(26) | 3.258 | 3.258 |
| Untrained model (step 0) | 3.261 | 3.265 |
| **Best (step 500, weights kept)** | **2.346** | **2.538** |
| End of training (step 3000) | 2.339 | 2.626 |
| Counting model (reference) | 2.457 | 2.579 |

**What the numbers show**
- The untrained model starts at about the random-guessing loss, as it should.
- Both losses drop quickly in the first few hundred steps. The training loss then flattens near 2.34.
- The **validation loss is lowest at step 500 (2.538) and then rises to 2.626**. The model starts fitting details of the training names that do not carry over to new names. This is overfitting, which is expected with only 341 names, and it is why the weights from the best validation step are kept.
- The gap between training and validation loss (about 0.2) is the cost of seeing only 307 names. More data would shrink it.
- The counting model, which needs no training, gets a similar validation loss. This is a useful check that the trained table is sensible. The trained model scores slightly better on validation because stopping early acts as regularization.

## 6. Compare generated samples before and after training
The same random seed and the same starters are used for both lists: five with no starter, then the starters `a`, `k`, `sh`, `m`, `ri`.

| Starter | Before training | After training |
|---------|-----------------|----------------|
| (none) | raeedvxguxmf | maa |
| (none) | vetpyfumfdmo | cosasthasari |
| (none) | d | uesha |
| (none) | lsxpxwewtguw | kh |
| (none) | gmaofudh | amititraslar |
| a | a | asan |
| k | kmlcf | kharaf |
| sh | shiojvofvltokj | sh |
| m | m | men |
| ri | riloykmmjnalot | ria |

**Observations**
- **Before:** random letter strings with no structure. Most run to the length limit because the model ends a name with probability of only about 1 in 26 at each step.
- **After:** the letter pairs look like real names (`ha`, `ri`, `an`, `sa`), and several outputs end at plausible points (`uesha`, `asan`, `ria`, `men`).
- **Still weak:** some samples run long (`cosasthasari`, `amititraslar`) or stop too early (`kh`, `sh`). A bigram model sees only one previous character, so it cannot judge the length or shape of the whole name.

## Required output checklist (Mini Project 2)
| Requirement | Where |
|-------------|-------|
| Training notebook | `notebooks/Week2_Character_Level_Generator.ipynb` |
| Saved model | `models/bigram_model.npz` |
| Training and validation loss results | `results/losses.csv`, `results/loss_curve.png`, `results/metrics.json` |
| Ten generated samples | `results/samples_after.txt` (and the table above) |

---

## Short conceptual note: self-attention
A bigram model looks only at the current character. **Self-attention** lets each position look at every earlier position and learn how much weight to give each one when predicting the next character. Instead of a fixed one-character window, the model decides what part of the context matters. A transformer stacks attention layers, which is how large language models use long context. The training objective stays the same as here: predict the next token. The bigram table is the simplest possible language model, and attention is the step that lets models use more of the text that came before.
