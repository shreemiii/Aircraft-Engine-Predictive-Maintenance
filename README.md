# Aircraft Engine Predictive Maintenance

This project compares Linear Regression, Random Forest and XGBoost for estimating the remaining useful life (RUL) of simulated turbofan engines using NASA C-MAPSS FD001.

The experiment compares raw sensor inputs with trailing rolling averages and sensor changes. Engine IDs are used to group cross-validation folds, not as predictors. The official test set is evaluated at the last observed cycle of each engine. Model selection uses training cross-validation rather than test scores.

## Run

Use Python 3.11 from the repository root.

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The script downloads FD001 automatically. If the download is unavailable, follow [the data instructions](data/README.md). Tables and figures are written to results/.

## Evaluation

MAE and RMSE measure error in cycles; R² measures explained variance. The asymmetric NASA score penalizes overestimation of remaining life more heavily. The experiment also records fitting time, selected hyperparameters, feature importance and errors by remaining-life range.

## Source

Saxena, Abhinav, et al. "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation." *2008 International Conference on Prognostics and Health Management*, IEEE, 2008.

[NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Acknowledgement

ChatGPT assisted with experiment design, code generation and documentation. Results must be obtained by executing the experiment; the models are for academic analysis, not operational aircraft maintenance.
