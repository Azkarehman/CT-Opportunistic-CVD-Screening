import numpy as np
import pandas as pd
import math
import itertools
from lifelines import CoxPHFitter
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# path = "<PROJECT_ROOT>/CT/fastai/deepsurv/auto-eval-for-retrain/for_train_predicted_cneg_withbcwithmixup_beta0.5.csv"
# test_path = "<PROJECT_ROOT>/CT/fastai/deepsurv/auto-eval-for-retrain/for_cox_predicted_cneg_withbcwithmixup_beta0.5.csv"

path = "<PROJECT_ROOT>/CT/fastai/deepsurv/auto-eval/for_train_predicted_cneg_withoutmixup.csv"
test_path = "<PROJECT_ROOT>/CT/fastai/deepsurv/auto-eval/for_cox_predicted_cneg_withoutmixup.csv"

def preprocess_data(path):
    data = pd.read_csv(path)
    new_columns = {col: col.replace('Mean', '').replace(' (cm^2)', '').replace(' ', '') for col in data.columns}
    data.rename(columns=new_columns, inplace=True)
    return data

train_data = preprocess_data(path)
test_data = preprocess_data(test_path)

# Define feature columns and mandatory columns
mandatory_columns = ['STDY_AGE_pred', 'SEX_pred', 'logh']
feature_columns = [
    'glucose_updated_pred',
    'hba1c_updated_pred',
    'tg_updated_pred',
    'cholesterol_updated_pred',
    'Hb_updated_pred',
    'ldl_updated_pred', 'hdl_updated_pred',
    'gfr_updated_pred',
    'bmi_pred',
    'MuscleHU_pred',
    'MuscleCSA_pred',
    'SATHU_pred', 'SATCSA_pred',
    'VATHU_pred', 'VATCSA_pred'
]

# Function to run CoxPH model and return results
def run_coxph(combination, train_data, test_data):
    cox_data = train_data[list(combination) + ['event', 'time_years']]
    cph = CoxPHFitter()
    cph.fit(cox_data, duration_col='time_years', event_col='event')

    partial_hazard = cph.predict_partial_hazard(test_data[list(combination)])
    test_data['linear_predictor'] = partial_hazard.apply(np.log)

    # Calculating quartiles for test data
    test_data['quartiles'] = pd.qcut(test_data['linear_predictor'], 4, labels=["Low", "Medium", "MediumHigh", "High"], duplicates='drop')
    quartile_mapping = {"Low": 1, "Medium": 2, "MediumHigh": 3, "High": 4}
    test_data['ordinal2'] = test_data['quartiles'].map(quartile_mapping)

    cox_model_1 = CoxPHFitter()
    cox_model_1.fit(test_data, duration_col='time_years', event_col='event', formula="quartiles")

    cox_model_2 = CoxPHFitter()
    cox_model_2.fit(test_data, duration_col='time_years', event_col='event', formula="quartiles + STDY_AGE_pred + SEX_pred")

    try:
        lower_bounds_1 = [
            1.0,
            cox_model_1.summary.loc['quartiles[T.Medium]', 'exp(coef) lower 95%'],
            cox_model_1.summary.loc['quartiles[T.MediumHigh]', 'exp(coef) lower 95%'],
            cox_model_1.summary.loc['quartiles[T.High]', 'exp(coef) lower 95%']
        ]
        upper_bounds_1 = [
            1.0,
            cox_model_1.summary.loc['quartiles[T.Medium]', 'exp(coef) upper 95%'],
            cox_model_1.summary.loc['quartiles[T.MediumHigh]', 'exp(coef) upper 95%'],
            cox_model_1.summary.loc['quartiles[T.High]', 'exp(coef) upper 95%']
        ]
    except KeyError:
        lower_bounds_1 = [1.0, None, None, None]
        upper_bounds_1 = [1.0, None, None, None]

    try:
        lower_bounds_2 = [
            1.0,
            cox_model_2.summary.loc['quartiles[T.Medium]', 'exp(coef) lower 95%'],
            cox_model_2.summary.loc['quartiles[T.MediumHigh]', 'exp(coef) lower 95%'],
            cox_model_2.summary.loc['quartiles[T.High]', 'exp(coef) lower 95%']
        ]
        upper_bounds_2 = [
            1.0,
            cox_model_2.summary.loc['quartiles[T.Medium]', 'exp(coef) upper 95%'],
            cox_model_2.summary.loc['quartiles[T.MediumHigh]', 'exp(coef) upper 95%'],
            cox_model_2.summary.loc['quartiles[T.High]', 'exp(coef) upper 95%']
        ]
    except KeyError:
        lower_bounds_2 = [1.0, None, None, None]
        upper_bounds_2 = [1.0, None, None, None]

    c_index = cph.score(test_data, scoring_method="concordance_index")

    count_greater_than_1 = sum(1 for bound in lower_bounds_1 + lower_bounds_2 if bound is not None and bound > 1)

    diff_medium_unadjusted = (upper_bounds_1[1] - lower_bounds_1[1]) if lower_bounds_1[1] and upper_bounds_1[1] else None
    diff_mediumhigh_unadjusted = (upper_bounds_1[2] - lower_bounds_1[2]) if lower_bounds_1[2] and upper_bounds_1[2] else None
    diff_high_unadjusted = (upper_bounds_1[3] - lower_bounds_1[3]) if lower_bounds_1[3] and upper_bounds_1[3] else None

    diff_medium_adjusted = (upper_bounds_2[1] - lower_bounds_2[1]) if lower_bounds_2[1] and upper_bounds_2[1] else None
    diff_mediumhigh_adjusted = (upper_bounds_2[2] - lower_bounds_2[2]) if lower_bounds_2[2] and upper_bounds_2[2] else None
    diff_high_adjusted = (upper_bounds_2[3] - lower_bounds_2[3]) if lower_bounds_2[3] and upper_bounds_2[3] else None

    return (combination, lower_bounds_1, upper_bounds_1, lower_bounds_2, upper_bounds_2, c_index, count_greater_than_1,
            diff_medium_unadjusted, diff_mediumhigh_unadjusted, diff_high_unadjusted,
            diff_medium_adjusted, diff_mediumhigh_adjusted, diff_high_adjusted)

all_combinations = []
for r in range(1, len(feature_columns) + 1):
    combinations = list(itertools.combinations(feature_columns, r))
    for comb in combinations:
        all_combinations.append(mandatory_columns + list(comb))

results = []
with ProcessPoolExecutor(max_workers=10) as executor:
    futures = [executor.submit(run_coxph, comb, train_data, test_data) for comb in all_combinations]
    for future in tqdm(futures, desc="Processing combinations"):
        try:
            results.append(future.result())
        except Exception as e:
            print(f"Error processing combination: {e}")

results_df = pd.DataFrame([
    {
        'feature_combination': '+'.join(result[0]),
        'lower_exp_95%_Low_unadjusted': result[1][0],
        'lower_exp_95%_Medium_unadjusted': result[1][1],
        'lower_exp_95%_MediumHigh_unadjusted': result[1][2],
        'lower_exp_95%_High_unadjusted': result[1][3],
        'upper_exp_95%_Low_unadjusted': result[2][0],
        'upper_exp_95%_Medium_unadjusted': result[2][1],
        'upper_exp_95%_MediumHigh_unadjusted': result[2][2],
        'upper_exp_95%_High_unadjusted': result[2][3],
        'lower_exp_95%_Low_adjusted': result[3][0],
        'lower_exp_95%_Medium_adjusted': result[3][1],
        'lower_exp_95%_MediumHigh_adjusted': result[3][2],
        'lower_exp_95%_High_adjusted': result[3][3],
        'upper_exp_95%_Low_adjusted': result[4][0],
        'upper_exp_95%_Medium_adjusted': result[4][1],
        'upper_exp_95%_MediumHigh_adjusted': result[4][2],
        'upper_exp_95%_High_adjusted': result[4][3],
        'test_c_index': result[5],
        'count_greater_than_1': result[6],
        'diff_Medium_unadjusted': result[7],
        'diff_MediumHigh_unadjusted': result[8],
        'diff_High_unadjusted': result[9],
        'diff_Medium_adjusted': result[10],
        'diff_MediumHigh_adjusted': result[11],
        'diff_High_adjusted': result[12]
    }
    for result in results
])

results_df.to_csv('cox_model_results_withoutmixup_new.csv', index=False)
