# Video-Based Sign Language Translator (ASL, 250 words)

Recognises one isolated American Sign Language word from a video, for signers the model has never seen.
A group project for Artificial Neural Networks (COMSATS University Islamabad).

**Result: 70.4% top-1 / 84.1% top-3 accuracy over 250 words on 4 unseen test signers** (ensemble of 3 models).

Group: Zuriyat Fatima, Maryam Yaqoob, Dur Muhammad Khan.

![Dashboard screenshot](assets/dashboard.png)

*The dashboard replays a test video as a moving skeleton (lips, arms, both hands) and shows the model's top-3 guesses.*

## Quick start (demo and dashboard)
Needs the 3 trained models `model_final_s10.keras`, `model_final_s11.keras`, `model_final_s12.keras` and `demo_samples.npz` in the same folder as the scripts.
```
python -m venv asl_env
asl_env\Scripts\activate          # Windows
pip install -r requirements.txt
python demo.py
python -m streamlit run dashboard.py
```

Task: recognise one isolated American Sign Language word from a short video, for a signer the model has never seen.
Data: Google "Isolated Sign Language Recognition" (Kaggle competition asl-signs): 94,477 videos, 250 words, 21 signers.
The landmarks (lips, arms, both hands) were already extracted by MediaPipe, so the code works on numbers, not on pictures.

## Files in running order
| File | What it does | Where it runs |
|---|---|---|
| 01_extract_50words.py | Builds a small 50-word dataset (30 frames, 225 numbers per frame) for the first comparison | Kaggle |
| 02_compare_gru_lstm_cnn_50words.py | Trains GRU, LSTM and 1D-CNN on 50 words, picks the winner on validation | Kaggle |
| 03_build_dataset_250words.py | Builds the full 250-word dataset (32 frames, 224 numbers per frame) | Kaggle |
| 04_transformer_and_augmentation.py | Conv1D + Transformer model, then the same with "new signer" augmentation | Kaggle GPU |
| 05_experiments_4_variants.py | Tests 4 ideas (hand dropout, motion features, more regularisation); none helped beyond noise | Kaggle GPU |
| 06_ensemble_check.py | Checks what averaging several models gives | Kaggle GPU |
| 07_train_final_models.py | Trains the 3 final models on 17 signers and reports the ensemble | Kaggle GPU |
| 08_export_demo_samples.py | Saves 400 videos of the 4 unseen signers for the demo | Kaggle |
| demo.py | Local demo: loads the 3 saved models and shows predictions and a skeleton picture | Your PC |

The 50-word files are named X50.npy etc., so they never overwrite the 250-word files.

## Method in short
- Each video is resampled to 32 frames and normalised (centre = middle of the shoulders, scale = shoulder width), so camera distance and position do not matter.
- Split by SIGNER, not by video: 4 test signers are never seen in training (14 train / 3 validation, later 17 for the final models).
- Model: Conv1D layers, 3 Transformer blocks, average pooling, softmax over 250 words (about 1.28 million parameters).
- Training: AdamW, cosine learning-rate decay with warm-up, label smoothing, 40 epochs.
- Augmentation: random time crop, mirror (left/right swap), rotation, stretch, scale, noise.
- Final answer = average of 3 models trained with different random seeds.

## Results (test = 4 signers never seen in training)
| Experiment | Test top-1 |
|---|---|
| 50 words: GRU / LSTM / 1D-CNN | 49.2% / 57.9% / 62.3% |
| 250 words: Conv1D + Transformer | 63.4-64.0% (top-3 about 79%) |
| + augmentation | 66.4% (top-3 81.3%) |
| 17 training signers, single model | 68.3-69.1% |
| Ensemble of 3 models (final) | 70.4% (top-3 84.1%) |

## Honest limits
- Only 4 test signers, so say "about 70%", not an exact number. One test signer (4718) is much worse (about 43%) and the reason is unknown.
- The test set also guided two decisions (keeping augmentation, final scores).
- Isolated words only, not sentences. A live webcam will probably score lower because its landmark extraction differs from the dataset's.
- On 250 words the Transformer was not compared directly with GRU/LSTM; that comparison was done on 50 words only.

## Verification status
- Verified by running in a test environment on fake data: 01, 02, 03, 04, 05, 06, 07, 08 and demo.py all ran (accuracy there is meaningless).
- The accuracy numbers above are from your real Kaggle runs, not from the test environment.
- This final folder layout, with the renamed files, was syntax-checked for all files and run for 01, 02 and 04.
