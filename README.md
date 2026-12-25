# Efficient Machine Unlearning Framework

A final-year B.E. Computer Science project exploring facial recognition, personal-information lookup and selective forgetting. The Flask interface uses the Aqua Bubbles theme and presents four stages: recognize, retrieve, unlearn and verify.

## What this repository includes

- `appp.py` — main Flask application.
- `templates/` and `static/` — web interface and fictional decorative portraits.
- `predict_backend.py`, `bert_backend.py` and `unlearn_backend.py` — supporting modules.
- Dataset preparation, training, evaluation and experimental unlearning scripts.
- `requirements.txt` — Python package dependencies.

The current web app uses a ResNet-50 classifier and a local CSV record lookup. Separate BERT and experimental weight-level unlearning scripts are included for research. The app's "unlearn" action sets persistent suppression flags; it does **not** by itself delete data from files or change the trained model weights.

## Local setup

Use Python 3.10 or newer and an environment with a compatible PyTorch/torchvision installation. From the project directory:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies (Windows PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`).

The current application requires a local trained checkpoint at:

```text
final_model_20261224_170938/candidate.pth
```

The checkpoint must contain the model state under `state` and an ordered list of 100 class labels under `labels`. The older `resnet_lfw.pth` is not a drop-in replacement. If using a different checkpoint path, update the application and prediction backend consistently.

Optional local demo records may be stored in `dataset/bert_data/personal_details.csv` (use synthetic records only). The application creates `models/unlearning_status.json` to store suppression flags. These files, training datasets, model weights, and local evaluation lists are intentionally excluded from this public source repository. Use authorized data only and consult the original dataset's terms before downloading or training.

Start the application:

```bash
python appp.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) on the same computer.

## Evaluation and privacy

Recognition accuracy and confidence coverage are different from evidence of machine unlearning. The current interface demonstrates filtering of model outputs and record access. Verify any weight-level forgetting experiment separately on held-out data, including an unaffected control. The default app's confidence threshold is zero; a top prediction is not proof of identity. Confirm an identity before recording a removal request.

This is a local academic prototype, not a production identity-verification service. Do not upload photos or records without authorization. For a hosted showcase, use fictional/demo records and isolated state; never expose the local personal-data CSV or a shared mutable unlearning state. Some training-preparation scripts recreate a dataset subset; use a separate working copy and check their paths before running.

## Team and attribution

Developed as a final-year Computer Science engineering capstone. The public repository contains source code and documentation, not the datasets or trained models.
