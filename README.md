# Ankobra River water quality dashboard

A Streamlit app for exploring Sentinel-2 indices and evaluating one-month-ahead forecasts of the turbidity index. The sample is the original monthly Ankobra CSV from January 2015 through February 2025. All results are historical. The indices cannot establish drinking water safety.

## Launch locally

Use Python 3.12. From this folder on Windows, run the following in PowerShell.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux or macOS, run the following.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The sample opens automatically. Use the sidebar to change models or select **Upload CSV**. For a different dataset, select **Run** for each model to include it in the comparison. Training a neural network takes more time and memory than displaying the saved results.

## Publish on Streamlit Community Cloud

1. Place this folder's contents in the root of the GitHub repository. Keep the sample CSV beside app.py. The .streamlit directory contains the optional light theme and upload limit. Do not upload a virtual environment.
2. If the existing app already tracks this branch and entry point, check its rebuild in the Streamlit workspace. Otherwise sign into [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app** and use the existing repository.
3. Choose EWNAN/WaterQualityMonitoring-RiverAnkobra, branch main, file app.py. Select Python 3.12 in Advanced settings. Deploy and check the app and logs. No API keys are required.
4. Check that the SARIMAX screen shows six months and MAE 0.1654 for the bundled sample, then try the three other models.

[Deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## CSV format

Use UTF-8, one row per month, at most 3 MB and 600 calendar months. Month_Start must be YYYY-MM-01. Turbidity_Index and Mining_Pollution_Index are numeric. SSC is optional. Empty cells denote missing readings. Leave the final six months complete for turbidity. The sample has 122 calendar months, 99 observed turbidity values and 23 gaps. Its SSC column exactly duplicates the turbidity index and is displayed only for transparency.

## Reproduce the evaluation

With the environment activated, run `python forecast.py` to regenerate ankobra_results.json. Run `python -m unittest -v` to check chronological inputs, missing data, leakage, all four fits, scores and Streamlit controls. The saved output is used only when the bundled calculation code and CSV match its fingerprint. Uploaded observations stay in the session and are never written into the bundled results. Random seeds are fixed. Numerical results can vary slightly between systems.

The app refits the models. It does not load the legacy pickle or HDF5 files. The old notebooks and saved models represent earlier experiments. They are unnecessary for deployment. The revised scores are separate from the original thesis metrics.

- Hold out September 2024 through February 2025 for the sample. Train on calendar months through August 2024. The last observed training turbidity reading is July. Predict one month at a time using previous observations, without refitting on the test period.
- Preserve missing months on the grid. Fill missing lag inputs only from earlier readings. Omit unobserved training targets for the tree models and LSTM. SARIMAX handles missing target observations in the filter.
- SARIMAX uses the previous available mining index, avoiding dependence on the target month's satellite reading. Compare orders (3,3,3), (2,1,2) and (1,0,1) with no seasonal terms, using the final 12 months of training for validation. Choose the converged fit with lowest validation MAE that also converges on the full training window. The bundled run selects (2,1,2).
- The LSTM uses the notebook's 200 units, dropout 0.1, Adam at 0.001, MAE loss and 100 epochs. Fit min-max scaling to the training series, provide 12 months oldest first and inverse-transform the output. Both tree models retain the notebook's tuned settings and most recent lag first.
- The notebook hyperparameters originated in prior experiments with these data. Treat this as a historical comparison, not independent confirmation on previously unseen field measurements.

| Model | MAE | RMSE |
|---|---:|---:|
| SARIMAX | 0.1654 | 0.2087 |
| LSTM | 0.1141 | 0.1895 |
| Random Forest | 0.1645 | 0.1995 |
| XGBoost | 0.1699 | 0.1941 |

All errors use original index units. Six months alone cannot establish superiority over other periods.
