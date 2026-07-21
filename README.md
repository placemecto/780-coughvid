# COVID-19 cough classification with HeAR and Wav2Vec2

This repository evaluates whether learned audio embeddings can distinguish healthy coughs from
COVID-19-labeled coughs in the CoughVID dataset. It compares two representations—HeAR and
Wav2Vec2—using the same three classifiers:

- regularized logistic regression;
- radial-basis-function support vector machine (RBF-SVM);
- TensorFlow/Keras multilayer perceptron (MLP).

The final deliverable is a static Angular research-results application. It presents the study design,
paired embedding results, interactive charts, and limitations. It does not accept audio, run live
inference, or provide a medical diagnosis.

## Research question

The project asks whether cough recordings contain acoustic information that separates healthy
participants from participants labeled COVID-19, and whether a health-acoustic representation
(HeAR) is more useful for this task than a speech-oriented representation (Wav2Vec2).

The midway analysis established simple logistic-regression, k-nearest-neighbor, and linear-SVM
baselines. The final experiment retains the embedding comparison while evaluating regularized
logistic regression, a nonlinear RBF-SVM, and an MLP under one shared pipeline.

## Experimental design

| Item | Final experiment |
|---|---|
| Dataset | CoughVID WAV recordings |
| Labels retained | `healthy`, `COVID-19` |
| Full known-label cohort | 13,634 recordings |
| Cough-quality filter | `cough_detected >= 0.95` |
| Filtered cohort | 6,583 recordings: 5,884 healthy, 699 COVID-19 |
| HeAR representation | 512 dimensions |
| Wav2Vec2 representation | 768 dimensions |
| Split | Stratified 70% train, 15% validation, 15% test |
| Threshold selection | Maximum validation macro-F1 |
| Final evaluation | One held-out test split shared by every model and representation |

Both embedding caches contain the same recordings in the same order. The paired exporter verifies
that their labels and train/validation/test indices match before it writes web data. Classifier
settings are held constant across representations; only the validation-selected decision threshold
is allowed to differ.

## Final results

Balanced accuracy, macro-F1, and ROC-AUC are more informative than raw accuracy because only
10.6% of the held-out recordings are labeled COVID-19.

| Classifier | Embedding | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | COVID-19 recall |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | HeAR | 0.818 | 0.613 | 0.593 | 0.661 | 0.352 |
| Logistic regression | Wav2Vec2 | 0.834 | 0.551 | 0.552 | 0.633 | 0.190 |
| RBF-SVM | HeAR | 0.839 | 0.608 | 0.601 | 0.676 | 0.314 |
| RBF-SVM | Wav2Vec2 | 0.839 | 0.532 | 0.535 | 0.632 | 0.143 |
| Keras MLP | HeAR | 0.802 | 0.587 | 0.569 | 0.656 | 0.314 |
| Keras MLP | Wav2Vec2 | 0.827 | 0.542 | 0.543 | 0.632 | 0.181 |

HeAR performs better for every classifier on balanced accuracy, macro-F1, ROC-AUC, average
precision, and COVID-19 recall. The strongest combination is HeAR with the RBF-SVM. Performance
is still exploratory: score distributions overlap substantially and every classifier misses most
COVID-19-labeled test recordings.

## Launch the web application

From the repository root, run:

```bash
bash scripts/start_webapp.sh
```

This is the only project-specific setup command required to view the application. The launcher:

1. installs `nvm` for the current user if it is unavailable;
2. installs and activates the Node version pinned in `.nvmrc`;
3. installs the Angular dependencies;
4. starts the Angular development server;
5. opens the application in the default browser.

The script uses nvm's download-based installation method. On macOS it does not require Homebrew,
GNU Make, Git, or Xcode Command Line Tools. Bash and `curl`, which are included with macOS, are the
only shell requirements. Linux and Windows through WSL are also supported.

The server runs in the foreground. Press `Ctrl+C` to stop it. Subsequent launches use the already
installed Node version and npm packages, although `npm install` still checks that dependencies are
current.

GNU Make remains an optional developer convenience. If it is installed, `make web` invokes the same
Bash launcher. Other optional targets are:

```bash
make web-node     # install/activate the required Node release
make web-install  # install npm dependencies
make web-test     # run Angular tests once
make web-build    # create the production build
```

### Manual web setup

Angular 22 requires Node.js 22.22.3 or newer. This repository pins 22.22.3. If `nvm` is already
installed:

```bash
source ~/.nvm/nvm.sh
nvm install
nvm use
cd webapp
npm install
npm start -- --open
```

The production build is written to `webapp/dist/webapp/browser/`. A production host must serve
`index.html` as the fallback for Angular client-side routes.

## Repository layout

```text
.
├── 780_proj.ipynb                 # executed research notebook
├── data_pipeline/                 # CoughVID download and audio embedding pipeline
├── experiments/                   # exploratory and benchmark experiments
├── models/                        # logistic, RBF-SVM, and Keras MLP trainers
├── outputs/                       # generated metrics and model artifacts (gitignored)
├── scripts/
│   ├── configure_tensorflow_gpu.sh
│   ├── export_web_results.py      # paired artifact-to-JSON exporter
│   └── train_wav2vec_finalists.py
├── tests/                         # Python export and consistency tests
├── utils/evaluation.py            # split, metrics, thresholds, plots, JSON export
└── webapp/                         # Angular 22 static results application
```

The original midway report is not required at runtime. Its research question, motivation, embedding
comparison, preliminary findings, and planned static presentation are reflected on the About page.


## Python environment

Requirements:

- Python 3.13;
- [`uv`](https://docs.astral.sh/uv/);
- sufficient disk space for the approximately 22 GB source dataset and embedding caches;
- an NVIDIA GPU is recommended for embedding generation and MLP training.

Install the environment:

```bash
uv sync
./scripts/configure_tensorflow_gpu.sh
```

Optional Jupyter kernel:

```bash
uv run python -m ipykernel install --user \
  --name proj-tf \
  --display-name "Python 3.13 (proj-tf)"
```

The GPU configuration script creates TensorFlow CUDA-library symlinks inside `.venv`. Run it again
after recreating the environment.

## Dataset access and credentials

The notebook downloads the WAV-converted CoughVID dataset from
`nasrulhakim86/coughvid-wav` on Kaggle.

Place a Kaggle API credential at `./kaggle.json`:

```json
{
  "username": "YOUR_USERNAME",
  "key": "YOUR_KEY"
}
```

The file is gitignored. Do not commit it.

HeAR is gated on Hugging Face. Accept the model terms at
<https://huggingface.co/google/hear>, then authenticate locally:

```bash
uv run hf auth login
```

## Data and model pipeline

The notebook downloads audio into `data/raw/coughvid_wav/` and writes aligned caches:

```text
data/embeddings/
├── hear.npy
├── hear_metadata.csv
├── wav2vec2.npy
└── wav2vec2_metadata.csv
```

These directories are gitignored because they are large. With `RECOMPUTE_EMBEDDINGS = False`, the
notebook reuses existing caches. Changing the cohort, filter, source recordings, or embedding model
requires regenerating both representations.

Final artifacts are written under `outputs/final_models/`. To retrain the three Wav2Vec2 finalists
after changing embeddings or shared hyperparameters:

```bash
make train-wav2vec
```

The HeAR finalists are trained and saved by the final notebook sections. The Wav2Vec2 script uses
the identical split, configurations, threshold-selection method, and metric implementation.

## Refresh the web results

The Angular application reads `webapp/public/data/results.json`. Values are generated from saved
scores and models; they are not duplicated manually in TypeScript.

After changing final artifacts:

```bash
make results
```

The exporter writes:

- cohort and split counts;
- both model configurations and validation-selected thresholds;
- final metrics and confusion matrices;
- ROC and precision–recall points;
- normalized score histograms;
- validation threshold curves;
- HeAR and Wav2Vec2 MLP training histories.

It also writes `outputs/embedding_model_comparison.csv` for a compact machine-readable comparison.

## Testing

Run all test suites:

```bash
make test
```

Or run them separately:

```bash
make python-test
make web-test
make web-build
```

The Python tests validate the JSON schema on synthetic results and confirm that exported metrics
match the generated comparison CSVs. Angular tests cover routing, data loading and errors, formatting,
paired chart context, and conditional MLP learning curves.

## Limitations

- CoughVID is crowdsourced; recording conditions and participant metadata are not clinically
  controlled.
- The label distribution is highly imbalanced.
- Decision thresholds were selected on one validation split and evaluated on one held-out split.
- No external dataset was used for validation.
- Wav2Vec2 was developed for speech, while HeAR was developed for health-acoustic inputs.
- These results are a model and representation comparison, not evidence of clinical diagnostic
  reliability.
