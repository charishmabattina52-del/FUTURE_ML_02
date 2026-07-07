# Support Ticket Classification and Priority Prediction

This project builds an end-to-end machine learning pipeline for automatically classifying customer support tickets by type and predicting their priority. It combines data preprocessing, feature engineering, model training, evaluation, and artifact generation in a reproducible workflow.

## Overview

The solution uses customer support ticket text to:
- classify the ticket type,
- predict the ticket priority,
- save trained models and evaluation outputs for reuse.

The workflow is implemented in the notebook [notebooks/Support_Ticket_Classification.ipynb](notebooks/Support_Ticket_Classification.ipynb) and includes a simple application entry point in [app.py](app.py).

## Project Structure

- [data/](data/) — source dataset used for training and evaluation
- [notebooks/Support_Ticket_Classification.ipynb](notebooks/Support_Ticket_Classification.ipynb) — main analysis and training notebook
- [app.py](app.py) — lightweight script for loading trained artifacts and making predictions
- [outputs/models/](outputs/models/) — trained models and preprocessing objects
- [outputs/plots/](outputs/plots/) — generated visualizations
- [outputs/reports/](outputs/reports/) — evaluation reports and comparison metrics
- [outputs/predictions/](outputs/predictions/) — prediction outputs and related artifacts

## Features

- Data loading and exploratory data analysis
- Text cleaning and normalization
- TF-IDF feature extraction
- Training and comparison of multiple classifiers
- Confusion matrices and classification reports
- Saving of best-performing models for deployment or reuse

## Requirements

Install the required packages with:

```bash
pip install -r requirements.txt
```

## Getting Started

1. Open [notebooks/Support_Ticket_Classification.ipynb](notebooks/Support_Ticket_Classification.ipynb) in Jupyter Notebook or JupyterLab.
2. Run all cells sequentially to:
   - load the dataset,
   - preprocess the text,
   - train the models,
   - generate reports and plots,
   - save the final artifacts under [outputs/](outputs/).

3. To test the saved model, run:

```bash
python app.py
```

## Output Artifacts

After running the notebook, the following artifacts are generated:
- trained ticket-type and priority models,
- TF-IDF vectorizer,
- label encoders,
- evaluation CSV files,
- visualization plots.

## Notes

This project is intended as a practical machine learning workflow for support ticket automation. It can serve as a foundation for further improvements such as advanced NLP models, deployment as an API, or integration with a helpdesk platform.
