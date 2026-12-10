# Heard

Speech recognition for dysarthric speech that **asks before it guesses**.

A standard recognizer always sends its best guess, so every recognition error
becomes a wrong message said on the user's behalf. Heard sends a sentence
automatically only when it is confident, and otherwise shows its top three
candidates for the user to pick from.

## What we measure

| Metric | Meaning |
| --- | --- |
| Wrong-message rate | Share of utterances where a wrong sentence was sent without asking |
| Communication success | Sent correctly on its own, or the right sentence was among the candidates |
| WER / CER | Standard word and character error rates of the top hypothesis |

Every number is measured on speakers the model never trained on
(leave-one-speaker-out) and on prompts that never appear in training or
enrollment (prompt-disjoint split, see `heard/split.py`). Each speaker's
auto-send threshold is calibrated on the other speakers only.

## Reproduce (macOS, Apple silicon)

```bash
bash mac/run_all.command
```

This creates a virtual environment, runs the tests, downloads TORGO, builds the
folds, evaluates zero-shot Whisper (`results/g1/`), then trains a LoRA adapter
per held-out speaker on the other speakers and personalizes it with K = 10, 25
and 50 enrollment utterances (`results/g2/whisper-small/compare.md`). Every
step resumes where it stopped. `mac/run_g1.command` runs the baseline only.

## Data

TORGO database of dysarthric speech, University of Toronto, used under its
academic (non-profit) terms. Required citation:

> Rudzicz, F., Namasivayam, A.K., Wolff, T. (2012). The TORGO database of
> acoustic and articulatory speech from speakers with dysarthria. *Language
> Resources and Evaluation*, 46(4), 523–541.

Audio is not redistributed in this repository.
