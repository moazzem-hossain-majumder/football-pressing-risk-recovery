# Predicting Ball Recovery and Shot Risk After Pressure in Football

CSE490D · BRAC University

Open the numbered notebooks in Jupyter with Python 3.12. Install the dependencies in that kernel using `%pip install -r ../requirements.txt` from the notebooks directory. Run the notebooks in order. Allow several GB for the local data. Notebook 1 calls the two preparation scripts on first use. Notebook 3 saves fitted models locally for Notebook 4.

1. [Episode definitions and label checks](notebooks/01_understand_events_and_labels.ipynb)
2. [Chronological splits and football maps](notebooks/02_match_splits_and_training_eda.ipynb)
3. [Training and validation](notebooks/03_features_and_model_training.ipynb)
4. [Test results and uncertainty](notebooks/04_final_evaluation.ipynb)

Data courtesy of [Hudl StatsBomb Open Data](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb). The 2015/16 sample comprises 1,517 fixtures from the Premier League, La Liga, Serie A and Ligue 1. Follow the provider's attribution and use terms. Source files and fitted models are generated locally.
