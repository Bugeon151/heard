# Heard

Speech recognition for dysarthric speech that **asks before it guesses**.

A standard recognizer always sends its best guess, so every recognition error
becomes a wrong sentence said in the user's name. On the test set below, plain
Whisper did that for **62%** of utterances. Heard sends a sentence on its own
only when it is very sure. Otherwise it shows its top three candidates and the
user taps the right one, or says it again.

![Heard asks instead of guessing](docs/ask.png)

Demo video (2:49): https://youtu.be/BC0JUTmWJFs

## What it does

- **Talk.** Tap, speak, tap. If the model is sure, the sentence is sent and read
  aloud. If not, nothing is sent: you see "Did you say…" with three choices.
- **Partner.** The last sent sentence in large type, with a button that flips it
  for the person across the table.
- **Verify.** The measured numbers below, served by the app itself.
- **Personalization.** A LoRA adapter trained on other speakers, then tuned with
  10, 25 or 50 of the user's own sentences.

## Results

TORGO, 8 speakers with dysarthria, 1,258 test utterances. Every number is
measured on a speaker the base adapter never trained on (leave one speaker out)
and on prompts that never appear in training or enrollment (prompt-disjoint
split, `heard/split.py`). The auto-send threshold for each speaker is calibrated
on the other speakers only, targeting 95% precision.

| Model | Exact sentence | Right answer in top 3 | Wrong sentence sent, plain | Wrong sentence sent, Heard | Message got across with Heard | Sent without asking |
|---|---|---|---|---|---|---|
| Whisper small, as is | 37.8% | 49.5% | 62.2% | 0.0% | 49.5% | 0.0% |
| Whisper large-v3-turbo, as is | 40.9% | 52.5% | 59.1% | 0.0% | 52.5% | 0.0% |
| small + adapter (other speakers) | 43.8% | 62.6% | 56.2% | 0.24% | 62.6% | 0.48% |
| + 10 of your sentences | 45.4% | 63.2% | 54.6% | 0.08% | 63.1% | 0.32% |
| + 25 of your sentences | 46.4% | 65.2% | 53.6% | 0.08% | 65.2% | 0.72% |
| + 50 of your sentences | **49.0%** | **66.5%** | 51.0% | **0.08%** (1 of 1,258) | **66.5%** | 0.87% |

95% bootstrap interval for "message got across": 63.8–69.1% with 50 enrollment
sentences, against 46.8–52.3% for Whisper small as is. Full tables:
`results/g1/*/summary.md` and `results/g2/whisper-small/compare.md`.

![The Verify view](docs/verify.png)

### What did not work

- **Auto-send almost never fires.** Confidence separates right from wrong only
  moderately (AUROC 0.77), so reaching 95% precision needs a 97.7% threshold.
  Heard asks for 99% of utterances. Safe, but slow.
- **Adaptation hurts longer sentences.** With 50 enrollment sentences, exact
  single words rose from 38.5% to 54.4%, but multi-word phrases fell from 35.5%
  to 31.6%, and word error rate rose from 48% to 84% because a wrong guess often
  repeats words. Most TORGO prompts are single words, so the adapters learned
  short outputs. Heard does not send these, because their confidence is low.
- **Two bugs found on the way.** Whisper's built-in `generate()` returned five
  copies of the same hypothesis, so the "top three" were one sentence; Heard now
  runs plain beam search and suppresses punctuation-only tokens (99.5% of test
  clips now get two or more distinct candidates). On Apple GPUs the beam search held about 15 GB of
  cached memory until it ran out; the cache is now released after every batch.

## Run it

```bash
bash mac/run_all.command   # environment, tests, TORGO download, all experiments (Apple silicon)
bash mac/serve.command     # web app at http://localhost:8000 with a personalized adapter
```

`run_all.command` resumes where it stopped. Large files (virtual environment,
data, adapters) go under `~/.cache/heard`. `serve.command` uses the 50-sentence
adapter of speaker M02 and, for the demo, copies four of M02's held-out test
clips next to the repository (never into it).

## How it is built

- Whisper small (Hugging Face Transformers) with an n-best list from beam search;
  candidates are grouped by normalized text and scored by summed posterior.
- LoRA (PEFT, r = 16, attention projections) trained on Apple silicon (MPS).
- FastAPI server; plain HTML, CSS and JavaScript client; browser speech synthesis
  for reading sentences aloud.
- `pytest` suite covering the split, metrics, decoding contract, training loop,
  web API and demo clips.

## Data

TORGO database of dysarthric speech, University of Toronto, used under its
academic (non-profit) terms. Audio is not redistributed in this repository.

> Rudzicz, F., Namasivayam, A.K., Wolff, T. (2012). The TORGO database of
> acoustic and articulatory speech from speakers with dysarthria. *Language
> Resources and Evaluation*, 46(4), 523–541.

## License

Code: MIT (see `LICENSE`).
