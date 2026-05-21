# Predictive Modeling Using Machine Learning

Binary and multi-class classification using Decision Tree and Random Forest.

## Dataset
Wine Recognition Dataset (scikit-learn built-in) — 178 samples, 13 features, 3 classes.

## Models Used
- Decision Tree (max_depth=6)
- Random Forest (150 estimators)

## Results
| Model         | Accuracy | F1-Macro | CV F1  |
|---------------|----------|----------|--------|
| Decision Tree | 0.9444   | 0.9457   | 0.8711 |
| Random Forest | 1.0000   | 1.0000   | 0.9677 |

## How to Run
```bash
pip install -r requirements.txt
python predictive_modeling_wine.py
```

## Visualizations
- Confusion Matrix
- ROC Curves (per class, One-vs-Rest)
- Feature Importances
- Performance Metrics Comparison
