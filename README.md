# Sonar Rock vs Mine Prediction

Classification of sonar returns as Mine (M) or Rock (R) with six models (Logistic Regression, SVM linear and RBF, KNN, Decision Tree, ANN), a Streamlit app, a technical report and a presentation.

## Folder structure
| Folder | Content |
|---|---|
| `data/` | `sonar.csv` (original, no header) and `sonar_signal_flow_timeseries.csv` (long format, synthetic timestamps; verified identical) |
| `notebooks/` | `00` EDA, `01` SVM linear, `02` SVM RBF, `03` KNN, `04` Decision Tree, `05` Logistic Regression, `06` ANN, `07` model comparison (run in this order; 07 reads the results of 01-06) |
| `app/` | `app.py` (Streamlit), `requirements.txt`, `test_app.py` (headless test) |
| `results/` | JSON metrics written by the notebooks and `model_comparison.csv` |
| `report/` | `Sonar_Project_Report.pdf` / `.docx` and `figures/` |
| `presentation/` | `Sonar_Rock_vs_Mine_Final_Presentation.pptx` |
| `original/` | untouched copies of the original notebooks and `app.py` |

## Run
```
pip install -r app/requirements.txt jupyter matplotlib
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb   # or open them one by one
cd .. && streamlit run app/app.py
```
In the app choose *Train All Models*. The default *Notebook protocol* reproduces the notebook results.
Tested with Python 3.12, scikit-learn 1.9, TensorFlow 2.22, Streamlit 1.68.
