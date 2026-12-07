# BigBasket Inventory Analysis — Streamlit Deployment

## Project structure
- `app.py`: Streamlit application with three navigation pages:
  - Classification — Random Forest
  - Association Rules — Apriori
  - Business Insights
- `train_model.py`: training and saving the Random Forest pipeline.
- `data/enhanced_smart_waste_dataset_v4.csv`: original project dataset.
- `data/association_rules.csv`: five selected association rules from the project's Apriori notebook.
- `models/is_spoiled_random_forest.joblib`: saved Random Forest model.

## Run locally (Anaconda Prompt)
```bash
conda create -n bigbasket-app python=3.11 -y
conda activate bigbasket-app
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

If the Random Forest model file is not available, the Classification page trains the model once and saves it for later use.

## Random Forest configuration
Training follows the project's `IsSpoiled` classification:
- Target: `IsSpoiled` (True/False converted to 1/0)
- Features: `StockQty`, `DailySaleAvg`, `DaysUntilExpiry`, `TemperatureSensitive`, `TemperatureSupport`, `OnPromotion`
- Train-test split: 80% / 20%, `random_state=42`, stratified
- Preprocessing: median imputation + StandardScaler for numeric features; most-frequent imputation + OneHotEncoder for categorical features
- Random Forest: 100 estimators, gini, `max_depth=None`, `random_state=42`, `class_weight="balanced"`

## Association Rules
The Association Rules page presents the five selected Apriori rules from the project notebook. The selected output uses minimum support 5%, minimum confidence 60%, maximum itemset length 3, and filters rules with consequent `IsSpoiled=Yes` and lift greater than 1.

The displayed values are stored in `data/association_rules.csv` so the deployed app presents the exact selected notebook results without recalculating or silently changing the rule set.

## Business Insights
The Business Insights page translates those five selected rules into operational recommendations. These are associations in the observed dataset, not causal claims or guarantees about future spoilage.

## Streamlit Community Cloud
Connect this repository to Streamlit Community Cloud and select the deployment entry point `BigBasket_Deployment/app.py` (if deploying from the repository root).
