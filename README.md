# Bangladesh Electricity Demand Forecasting

Dataset: Bangladesh Electricity Dataset 2019–2026 (place it in the `data/` folder)

## Run
    pip install -r requirements.txt
    python model.py
    python app.py
    streamlit run streamlit_app.py

## Method
Date features + previous demand (lag 1, lag 7), 80/20 time-based split, models compared using R2 and MAE.
