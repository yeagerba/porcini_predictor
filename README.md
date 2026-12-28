# porcini_predictor

A XGBoost forecast model for porcini emergence in Point Reyes National Seashore. Predictions update daily using Github Actions.

**Streamlit app URL:** [`https://ptreyesporcini.streamlit.app/`](https://ptreyesporcini.streamlit.app/)

**Key files**
- **Model training notebook:** [`EDA_and_model_training/model_training.ipynb`](EDA_and_model_training/model_training.ipynb)
- **Daily prediction:** [`Predict/predict.py`](Predict/predict.py)
- **Streamlit app:** [`webapp_streamlit/app.py`](webapp_streamlit/app.py)

**Data**
- **Land Cover:** [`Marin County Fine Scale Vegetation Map`](https://vegmap.marincounty.gov/)
- **Weather:**
	- **Historical:** [`OpenMeteo historical weather API`](https://open-meteo.com/en/docs/historical-weather-api)
	- **Forecast:** [`OpenMeteo forecast API`](https://open-meteo.com/en/docs)