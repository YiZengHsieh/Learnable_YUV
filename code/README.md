# FCE-LED + GS-CA: bus route number recognition (code for the new experiments)

Everything here runs on a CPU. `bash run_all.sh` regenerates the dataset, trains all
models, evaluates them and redraws the figures.

| File | Purpose |
|---|---|
| `synled.py` | SynLED-Bus generator: dot-matrix LED destination signs + 7 degradations |
| `make_data.py` | Builds all splits with fixed seeds (train 24k, val 2k, 8 test conditions x 1k, severity sweeps, 800 approach sequences) |
| `enhance_classic.py` | Hand-crafted enhancement of the original prototype (3 colour-space views + CLAHE + sharpening, automatic selection) |
| `models.py` | FCE-LED enhancement, GS-CA recogniser, CRNN baseline, all ablation configurations, CTC decoding |
| `train.py` | CTC training of one configuration: `python train.py <config> <seed> <epochs> <lr> <batch>` |
| `evaluate.py` | Stores predictions and confidences of every trained model on every split |
| `baselines_tesseract.py` | Off-the-shelf Tesseract reference (first 200 images per condition) |
| `baselines_ocr_extra.py` | EasyOCR (recogniser on the whole crop) on SynLED-Bus; EasyOCR and Tesseract on the real crops |
| `baselines_easyocr_detect.py` | EasyOCR with its text detector on SynLED-Bus (first 50 images per condition) and on the real crops |
| `eval_e18.py` | Convergence check: 18-epoch models (`python train.py <config> 0 18 1e-3 32 train _e18`) against the 6-epoch models |
| `calibration.py` | Confidence analysis: ECE, AUROC, temperature scaling and selective prediction on synthetic and real crops |
| `real_extract.py`, `real_segments.py`, `real_eval.py` | Real-footage case study: display localisation, curated crops, zero-shot and leave-one-display-out evaluation (`real_eval.py _v2` for the layout-randomised models) |
| `real_ablation_ca.py` | Coordinate-attention ablation on the real crops |
| `revision_numbers.py` | Writes the numbers and table rows of the revision experiments into the paper folder |
| `latency.py` | Parameters, MACs and batch-1 CPU latency of each component |
| `analyse.py` | Computes all metrics -> `results/metrics.json`, `paper/numbers.tex`, LaTeX tables |
| `figures.py` | Draws the ten result figures from `results/metrics.json` |

`runs/` holds the trained weights (`*.pt`), training histories (`*.json`), the training log,
`tesseract.json` and `latency.json`. `results/metrics.json` holds every number reported in
the paper for Experiments 1-3.

Notes
* The new experiments use synthetic data only. The detection stages (SSDLite320-MobileNetV3-Large)
  are not retrained here; `latency.py` times the architecture with random weights.
* CJK destination characters need a Noto Sans CJK font; digits use DejaVu/Liberation fonts
  (paths at the top of `synled.py`). Other fonts give a slightly different dataset.
* Training schedule: AdamW, lr 1e-3 (one-cycle), batch 32, 6 epochs, CTC loss.
* Revision results are in `results/convergence.json`, `results/calibration.json`, `results/real_case_v2.json`,
  `results/real_ablation_ca.json`, `runs/ocr_extra.json` and `runs/easyocr_detect.json`.
* EasyOCR needs `pip install easyocr` (models are downloaded on first use). PaddleOCR and CnOCR model files
  could not be downloaded in the environment of these experiments and are not included as SynLED-Bus baselines.
* The real footage itself is not part of this archive.
