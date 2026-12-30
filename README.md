# Student Exam Performance Indicator

An end-to-end recreation of the student mathematics-score prediction project in
[krishnaik06/mlproject](https://github.com/krishnaik06/mlproject). It keeps the
reference project's deployable architecture: data ingestion, preprocessing,
regressor selection, serialized artifacts, a prediction pipeline, and a Flask
form.

## Architecture

```text
notebook/data/stud.csv
        │
        ▼
DataIngestion ──► artifacts/data.csv, train.csv, test.csv
        │
        ▼
DataTransformation ──► artifacts/preprocessor.pkl
        │
        ▼
ModelTrainer ──► artifacts/model.pkl
        │
        ▼
PredictPipeline ──► Flask form at http://127.0.0.1:5000/
```

The target is `math_score`. Inputs are the original seven fields:
`gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`,
`test_preparation_course`, `reading_score`, and `writing_score`.
The source dataset has 1,000 rows and is stored at `notebook/data/stud.csv`.
No synthetic data or placeholder predictions are used.

The trainer evaluates the reference implementation's seven regressors:
Random Forest, Decision Tree, Gradient Boosting, Linear Regression,
XGBoost, CatBoost, and AdaBoost. It chooses the best test-set R² score and
requires a score of at least 0.6 before saving the model.

## Project structure

```text
.
├── .ebextensions/
│   └── python.config
├── .github/workflows/
│   └── main_studentssperformance3.yml
├── artifacts/                 # Generated CSVs and pickle artifacts (gitignored)
├── logs/                      # Timestamped logs (gitignored)
├── notebook/
│   └── data/
│       └── stud.csv
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/
│   ├── home.html
│   └── index.html
├── app.py
├── requirements.txt
└── setup.py
```

The original EDA and model-training notebooks were inspected as references;
they are linked here rather than copied into this recreation:
[EDA notebook](https://github.com/krishnaik06/mlproject/blob/main/notebook/1%20.%20EDA%20STUDENT%20PERFORMANCE%20.ipynb) and
[model-training notebook](https://github.com/krishnaik06/mlproject/blob/main/notebook/2.%20MODEL%20TRAINING.ipynb).

## Technologies

- Python 3.10
- pandas, NumPy, scikit-learn
- CatBoost and XGBoost
- Flask
- seaborn and matplotlib for the original notebook workflow

Direct dependencies are pinned in `requirements.txt` to versions with
Python 3.10 Windows wheels.

## Python version note

Python 3.10.22 is a source-only Windows release and has no official Windows
installer. The installed 3.10.11 interpreter was selected for this workspace;
it is the last Python 3.10 version with official binary installers. The
project's `.venv` uses Python 3.10.11, not Python 3.14. See the
[Python 3.10.22 release page](https://www.python.org/downloads/release/python-31022/)
for the release details.

## Windows setup

Run these commands from the repository root in PowerShell. This workspace's
Python 3.10.11 is managed by `uv`, so use its interpreter path:

```powershell
& "$env:APPDATA\uv\python\cpython-3.10.11-windows-x86_64-none\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Expected in this workspace: `Python 3.10.11`. If Python 3.10 was installed
with the standard Windows installer and is visible to the Python Launcher,
`py -3.10 -m venv .venv` can be used instead.

If PowerShell activation is unavailable, activate from CMD:

```cmd
.venv\Scripts\activate.bat
```

Install the pinned dependencies and the local package into the active
environment:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e .
```

Do not install the project dependencies globally. `.venv/` is ignored by Git.

## Train the model

From the repository root with `.venv` active:

```powershell
python -m src.pipeline.train_pipeline
```

The pipeline reads `notebook/data/stud.csv`, saves the raw/train/test CSVs
under `artifacts/`, fits and saves `preprocessor.pkl`, evaluates the models,
and saves the selected `model.pkl`. Logs are written to timestamped files in
`logs/`. Generated files are ignored by Git and can be recreated by training.

## Run checks

```powershell
python -m unittest discover -s tests
```

## Run predictions

Start Flask after training has generated both model artifacts:

```powershell
python app.py
```

Open [http://127.0.0.1:5000/](http://127.0.0.1:5000/) and choose **Start
prediction**. Enter gender, ethnicity group, parental education, lunch type,
test-preparation status, and reading/writing scores from 0 to 100. Submit the
form to receive a model prediction for `math_score`. The form posts to
`/predictdata`; `GET` displays the form and `POST` returns the rendered
prediction.

## GitHub and attribution

- Recreation repository: [karthikcompute/ML-Project-1](https://github.com/karthikcompute/ML-Project-1)
- Reference project: [krishnaik06/mlproject](https://github.com/krishnaik06/mlproject)
- Dataset source cited by the reference notebook:
  [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

The reference repository root did not contain a `LICENSE` file. This
recreation credits the reference project and links its notebooks; confirm the
upstream dataset terms before redistributing the data. The Azure workflow
has been replaced with a build, test, and training workflow so a push does not
attempt deployment using the reference project's Azure app or credentials.
The `.ebextensions` WSGI configuration is retained from the reference layout;
deploying to a cloud host must be configured separately for an account and
application that you control.
