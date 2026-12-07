import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from fastai.vision.all import create_timm_model, Learner, MSELossFlat
from sklearn.preprocessing import StandardScaler
import nibabel as nib
from lifelines.utils import concordance_index
from sklearn.metrics import mean_absolute_error, roc_auc_score
import gc

class CustomDataset(Dataset):
    def __init__(self, df, label_columns, size):
        self.df = df
        self.label_columns = label_columns
        self.size = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = self.get_x(row)
        y = self.get_y(row)
        return x, y

    def get_x(self, r):
        return self.nifti_to_6channel(r, self.size)

    def get_y(self, r):
        y_reg = torch.tensor(r[self.label_columns].astype(float).values, dtype=torch.float)
        time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
        event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
        return torch.cat((y_reg, time, event))

    def nifti_to_6channel(self, row, size):
        path, seg_path = row['nii_converted_path'], row['nii_seg_path']
        nifti_data = nib.load(str(path)).get_fdata()
        window_min, window_max = -200, 200
        nifti_data = np.clip(nifti_data, window_min, window_max)
        nifti_data = (nifti_data - window_min) / (window_max - window_min)
        array_data = np.transpose(nifti_data, (2, 0, 1))
        tensor = torch.tensor(array_data.astype('float32'))
        return tensor

def prepare_data(file_path, label_columns, size, bs=8):
    df = pd.read_csv(file_path)
    for column in label_columns:
        df[column] = df[column].fillna(df[column].mean())
    dataset = CustomDataset(df, label_columns, size)
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=False)
    return df, dataloader

def load_model(model_name, weight_path, n_out, dls):
    model, _ = create_timm_model(model_name, n_out=n_out, n_in=6)
    learn = Learner(dls, model, loss_func=MSELossFlat())
    learn.load(weight_path)
    return learn.model, learn

def evaluate_model(model, valid_dl):
    model.eval()
    all_preds, all_targs = [], []
    with torch.no_grad():
        for xb, yb in valid_dl:
            xb, yb = xb.cuda(), yb.cuda()
            preds = model(xb)
            all_preds.append(preds.cpu())
            all_targs.append(yb.cpu())
    all_preds = torch.cat(all_preds, dim=0)
    all_targs = torch.cat(all_targs, dim=0)
    return all_targs.numpy(), all_preds.numpy()

def reverse_normalize(scaler, data):
    return scaler.inverse_transform(data)

def process_model(weight_path, num_targets, train_file, test_file, size=512):
    LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated",
                     "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated",
                     "gfr_updated", "bmi"]

    if num_targets == 18:
        LABEL_COLUMNS.extend(["Muscle HU Mean", "Muscle CSA (cm^2) Mean", "SAT HU Mean",
                              "SAT CSA (cm^2) Mean", "VAT HU Mean", "VAT CSA (cm^2) Mean"])

    results = []

    # Process training data first
    df_train, dataloader_train = prepare_data(train_file, LABEL_COLUMNS, size, bs=1)
    
    # Train the scaler on the training data
    scaler = StandardScaler()
    scaler.fit(df_train[LABEL_COLUMNS])

    model, learn = load_model('efficientnet_b3', weight_path, len(LABEL_COLUMNS) + 2, dataloader_train)
    # a_train, p_train = evaluate_model(model.cuda(), dataloader_train)

#     print(f"Actual (train): {a_train[:5]}")
#     print(f"Predicted (train): {p_train[:5]}")

#     time_train = a_train[:, -2]
#     event_train = a_train[:, -1]
#     df_train.loc[:, "logh"] = p_train[:, 0]
#     c_index_train = concordance_index(time_train, df_train["logh"], event_train)
#     print(f"Concordance Index (C-index) for train:", c_index_train)
#     c_index_neg_train = concordance_index(time_train, -df_train["logh"], event_train)
#     print(f"Concordance Index Negative (C-index) for train:", c_index_neg_train)

    # acts_train = a_train[:, :-2]
    # preds_train = reverse_normalize(scaler, p_train[:, 1:num_targets])

    # for i, col in enumerate(LABEL_COLUMNS):
    #     pred_col_name = f"{col}_pred"
    #     df_train.loc[:, pred_col_name] = preds_train[:, i]
    #     df_train[pred_col_name].round(2)

    # Calculate AUC for SEX
    # auc_train = roc_auc_score(df_train["SEX"], df_train["SEX_pred"])

    model_last_path = os.path.basename(weight_path)
    # train_output_file = f"for_train_predicted_{model_last_path}.csv"
    # df_train.to_csv(train_output_file, index=False)
    # print(f"Saved training predictions to {train_output_file}")

    # Calculate MAE for training data
    # mae_results_train = {}
    # for col in LABEL_COLUMNS:
    #     pred_col_name = f"{col}_pred"
    #     mae_results_train[col] = mean_absolute_error(df_train[col], df_train[pred_col_name])

    df_test, dataloader_test = prepare_data(test_file, LABEL_COLUMNS, size, bs=1)
    a_test, p_test = evaluate_model(model.cuda(), dataloader_test)

    print(f"Actual (test): {a_test[:5]}")
    print(f"Predicted (test): {p_test[:5]}")

    time_test = a_test[:, -2]
    event_test = a_test[:, -1]
    df_test.loc[:, "logh"] = p_test[:, 0]
    c_index_test = concordance_index(time_test, df_test["logh"], event_test)
    print(f"Concordance Index (C-index) for test:", c_index_test)
    c_index_neg_test = concordance_index(time_test, -df_test["logh"], event_test)
    print(f"Concordance Index Negative (C-index) for test:", c_index_neg_test)

    acts_test = a_test[:, :-2]
    preds_test = reverse_normalize(scaler, p_test[:, 1:num_targets])

    for i, col in enumerate(LABEL_COLUMNS):
        pred_col_name = f"{col}_pred"
        df_test.loc[:, pred_col_name] = preds_test[:, i]
        df_test[pred_col_name].round(2)

    auc_test = roc_auc_score(df_test["SEX"], df_test["SEX_pred"])

    test_output_file = f"for_cox_predicted_{model_last_path}.csv"
    df_test.to_csv(test_output_file, index=False)
    print(f"Saved test predictions to {test_output_file}")

    # Calculate MAE for test data
    mae_results_test = {}
    for col in LABEL_COLUMNS:
        pred_col_name = f"{col}_pred"
        mae_results_test[col] = mean_absolute_error(df_test[col], df_test[pred_col_name])

    # Save results
    # results.append({
    #     "model": model_last_path,
    #     "dataset": "train",
    #     "c_index": c_index_train,
    #     "c_index_neg": c_index_neg_train,
    #     "auc_sex": auc_train,
    #     **mae_results_train
    # })

    results.append({
        "model": model_last_path,
        "dataset": "test",
        "c_index": c_index_test,
        "c_index_neg": c_index_neg_test,
        "auc_sex": auc_test,
        **mae_results_test
    })

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"evaluation_results_{model_last_path}.csv", index=False)
    print(f"Saved evaluation results to evaluation_results_{model_last_path}.csv")

    # Reset GPU
    del model
    del learn
    torch.cuda.empty_cache()
    gc.collect()

def main():
    weight_paths = [
        "<PROJECT_ROOT>/CT/fastai/deepsurv/models/cneg_efficientnet_4event_mixuplw",
        # "<PROJECT_ROOT>/CT/fastai/deepsurv/models/cneg_efficientnet_4event_mixuplw28"
        # '<PROJECT_ROOT>/CT/fastai/deepsurv/models/cneg_efficientnet_4event_mixuplw37Adamw'
        
        
    ]
    num_targets = 18  # or 12
    train_file = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_train.csv"
    test_file = "<PROJECT_ROOT>/CT/fastai/deepsurv/2010.6/for_cox.csv"

    for weight_path in weight_paths:
        process_model(weight_path, num_targets, train_file, test_file)

if __name__ == "__main__":
    main()
