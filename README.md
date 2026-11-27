# ISL to English: sign language translation from body and hand landmarks

An end-to-end system that translates **Indian Sign Language (ISL) into English** from tracked body and hand points (MediaPipe landmarks, no video model).
A Transformer encoder-decoder (7.6-7.9 M parameters) is trained on 97,317 clips of the [iSign](https://exploration-lab.github.io/iSign/) benchmark, evaluated with controls that show whether the model really uses the signing,
and wrapped in a **live webcam demo**. An optional Gemini step rewrites the rough output into grammatical English.

Student project (ITW, 2026). Supervisor: Ankita Chand.

## Highlights
- **Full pipeline:** landmark preprocessing, Transformer training on a Colab GPU, evaluation tools, live webcam translation.
- **Honest evaluation:** a *shuffled-pose control* and a *loss gap* show the model reads the signing (test BLEU 1.66 with the real signing, 0.19 with another clip's signing); bootstrap confidence intervals show which differences between runs are real.
- **Controlled experiments:** amount of data (20k, 60k, 97k clips), hand-shape and motion features, face landmarks, simplified latent thoughts from the SignThought paper, longer training, repeat-blocking decoding.
- **Live demo:** webcam, MediaPipe landmarks, automatic start/end of each signed utterance, translation on screen.
- **Full report** (22 pages, LaTeX) and slides in [`docs/`](docs/).

## How it works
```mermaid
flowchart LR
  A[iSign pose files / webcam] --> B[Landmark features<br/>134 values per frame]
  B --> C[Transformer<br/>encoder-decoder]
  C --> D[Rough English sentence]
  D --> E[Gemini rewrite<br/>optional]
```
Each frame becomes 134 numbers (25 body points + 21 points per hand, x and y), centred on the shoulders and scaled by shoulder width. The Transformer encoder summarises the motion sequence with attention,
and the decoder writes the English sentence one word piece at a time. Optional features: hand shape, motion, and 60 face points.

## Results
Test set: 10,983 clips, split by source video so that no video appears in both training and test.

| Run | Features | Test BLEU (95% interval) | BLEU with shuffled signing |
|---|---|---|---|
| R1 baseline, 20 epochs | 134 | 1.59 (1.45-1.72) | 0.16 |
| R2 richer features, 20 epochs | 352 | 1.66 (1.54-1.79) | 0.19 |
| R3 R2 + face points, 20 epochs | 592 | 1.58 (1.43-1.71) | 0.09 |
| **Final: R2, 40 epochs** | 352 | **1.90 (1.76-2.05)** | 0.16 |

- The model **uses the signing**: the score falls about ten times with shuffled signing, and the loss gap (shuffled minus real) grew every epoch to +0.74.
- Richer features and face points gave **no clear improvement** (R2 minus R1 = +0.08 BLEU, interval -0.02 to +0.19); face points cost about 60% more time per epoch.
- **What it learned:** frequent classroom phrases are reproduced exactly ("page number 29", "let me tell you about it."), 19 of 10,983 test outputs match exactly, and about 31% of outputs share a meaningful word with the reference.
  On open sentences the output is fluent but usually unrelated.
- Published pose-to-text baselines on iSign are also very low (BLEU-4 between 0.09 and 1.47 on the authors' split), so low scores are expected for this task; the test splits differ, so the numbers are not directly comparable.

## Repository structure
```
src/        all Python code (preprocessing, model and training, evaluation, live demo)
docs/       final report (PDF and LaTeX source) and presentation slides
models/     where the trained model files go (see models/README.md)
results/    small result files (metrics only)
run_demo.bat, setup_demo.bat    one-click live demo on Windows
```

| File | Purpose |
|---|---|
| `src/preprocess.py` | pose files to normalised arrays, filtering, split by video (`--face` adds face points) |
| `src/train.py` | Transformer model, training, per-epoch checks, resume (`--rel --vel --down --face --thoughts --amp --resume`) |
| `src/check_gap.py`, `src/analyze_predictions.py`, `src/compare_runs.py`, `src/decode_test.py` | loss gap, output statistics, bootstrap intervals, repeat-blocking test |
| `src/llm_polish.py` | Gemini rewriting and its evaluation script |
| `src/live_cam.py`, `src/live_translator.py` (+ `live_segmenter`, `live_exchange`, `live_overlay`, `webcam_features`) | live webcam demo |
| `src/inspect_pose.py`, `src/check_match.py`, `src/extract_poses.py` | data inspection tools |
| `src/phrase_stats.py`, `src/build_phrase_data.py`, `src/train_phrases.py`, `src/demo_clips.py` | side experiments and an offline demo |

## Quick start: live demo (Windows)
1. Install Python 3.12 and run `setup_demo.bat` once.
2. Put the trained model in `models/final/` (`best.pt`, `sp.model`, `config.json`).
3. Run `run_demo.bat`. Raise your hands to sign and lower them to finish; the English text appears on the video after about a second.

The demo runs as two programs (camera and translator) that exchange utterances through a folder, because the legacy MediaPipe solution needs Python 3.12 and some Windows policies block PyTorch there.
Manual start: `python src/live_translator.py --run models/final` in one window and `python src/live_cam.py --coords pixel --mirror_preview` in another.
The translations are only as good as the model; the demo shows the system working end to end and is not an accuracy test.

## Reproducing the experiments
```bash
pip install -r requirements.txt
# 1. get the iSign data (gated, non-commercial): https://huggingface.co/datasets/Exploration-Lab/iSign
# 2. preprocess (about 25 minutes for 97k clips)
python src/preprocess.py --csv iSign_v1.1.csv --pose_dir <folder with .pose files> --out processed_face --face basic --max_words 20 --max_samples 200000
# 3. train the final configuration (a GPU is recommended, e.g. Google Colab)
python src/train.py --data processed_face --face none --rel --vel --down 2 --out runs/feat --epochs 40 --bs 64 --val_n 2000 --amp --workers 2
# 4. evaluate
python src/check_gap.py --data processed_face --run runs/feat
python src/analyze_predictions.py --pred runs/feat/predictions.csv
python src/compare_runs.py --runs a=<predictions.csv> b=<predictions.csv>
```
For the Gemini rewrite, set the `GEMINI_API_KEY` environment variable (never commit a key) and add `--gemini` to `live_translator.py`.

## Dataset and licence
The code is released under the MIT licence. The **iSign** dataset is gated and for non-commercial research only; it is not included here, so please obtain it from its authors and respect its licence.

## Limitations
- BLEU is very low (1.90): the model reproduces frequent phrases and does not translate open sentences.
- iSign labels are semi-automatic, there are few signers, and the content is mostly textbook and news.
- Each configuration was trained once, so differences smaller than the intervals may be noise.
- Not evaluated: the Gemini rewriting step, latent thoughts at full scale, live-demo timing, and judgement of the outputs by Deaf ISL signers.

## Team
Diya, Gunjan Gupta, Nilesh Kumar Gupta, Tanishq Agarwal, Tanmay Agrawal. Supervisor: Ankita Chand.

## References
- A. Joshi et al., *iSign: A Benchmark for Indian Sign Language Processing*, arXiv:2407.05404, 2024.
- Y. Jiang et al., *Think in Latent Thoughts: A New Paradigm for Gloss-Free Sign Language Translation*, ACL 2026.
- N. C. Camgoz et al., *Neural Sign Language Translation*, CVPR 2018; *Sign Language Transformers*, CVPR 2020.
- C. Lugaresi et al., *MediaPipe: A Framework for Building Perception Pipelines*, 2019.
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.

The full reference list is in [`docs/report_latex/references.bib`](docs/report_latex/references.bib).
