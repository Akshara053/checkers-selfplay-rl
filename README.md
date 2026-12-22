# Self-play English checkers

Can a small neural network learn to judge checkers positions through self-play? This project trains a CPU-only PyTorch model and compares it with a piece-counting bot using the same search algorithm. The included checkpoint lets you play against the model in Streamlit.

## Play locally

Run from the repository root. The commands below were verified on Windows with Python 3.12.10.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. Choose a color, select a legal move, and press **Play move**. The demo loads the [included seed-7 checkpoint](runs/v2/seed7/final.pt) automatically. Training is optional.

![English checkers board and move controls in the Streamlit demo](docs/demo.png)

## Results

Three models trained for 10,000 self-play games each. Each then played 200 games against a material-counting bot, using 100 held-out openings with colors swapped. Both players searched two turns ahead. The score gives one point for a win and half a point for a draw. The intervals resample whole opening pairs.

| Checkpoint | Wins | Draws | Losses | Score | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 7 | 35 | 137 | 28 | 51.75% | 47.99%–55.75% |
| Seed 8 | 56 | 119 | 25 | 57.75% | 53.75%–62.00% |
| Seed 9 | 29 | 144 | 27 | 50.50% | 46.50%–54.50% |
| 500-game prototype | 18 | 63 | 119 | 24.75% | 20.50%–29.50% |

The three longer runs averaged **53.33%**. Seed 8’s interval was entirely above parity, while the other two included 50%. A smaller depth-three check on the same 20 opening pairs put seeds 7 and 8 above parity and seed 9 at 50%. [Full results](runs/v2/results.md) · [Depth-three comparison](runs/v2/depth3.md)

Between **51.0% and 63.5%** of the upgraded models’ depth-two games against material ended at the 200-turn limit and counted as draws. The intervals describe variation across openings for each checkpoint. Results against other opponents or with more training seeds remain open questions. [Decisive-game analysis](runs/v2/decisive.md)

![Score against the material bot and training loss over the course of self-play](runs/v2/learning_curve.png)

## How it works

- **Board encoding.** `pydraughts` handles the rules. Four binary planes represent the current player’s regular pieces and kings and the opponent’s regular pieces and kings.
- **Learning.** A `128 → 64 → 1` network estimates the value for the side to move. One-step temporal-difference learning uses the next position to train the current estimate, with a sign flip when the turn passes to the opponent.
- **Move selection.** Negamax with alpha-beta pruning searches legal moves. At the search limit, the learned evaluator uses the network and the material baseline counts regular pieces as one point and kings as two.

## Explore and reproduce

- [Beginner guide](docs/BEGINNER_GUIDE.md) explains the methods with worked examples.
- [Reproduction guide](docs/REPRODUCIBILITY.md) documents the code, datasets, and commands for testing, training, and evaluation.
- [Hybrid experiment](docs/v1_notes.md) examines a blend of learned value and material scoring, with a replayable position and results.
