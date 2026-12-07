import os
os.environ["CUDA_VISIBLE_DEVICES"]="1"

from callbacks import *
from data import *
LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
label_columns = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi"]
DATASET_PATH = '<PROJECT_ROOT>/CT/fastai/deepsurv/for_cox.csv'
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED, reproducible=True)
def train(model_name, size):
    df = pd.read_csv(DATASET_PATH)
    for column in LABEL_COLUMNS:
        df[column] = df[column].fillna(df[column].mean())
    train_df, valid_df = train_test_split(df, test_size=0.1, random_state=SEED)
    valid_idx = set(valid_df.index)
    scaler = StandardScaler()
    train_df[LABEL_COLUMNS] = scaler.fit_transform(train_df[LABEL_COLUMNS])
    valid_df[LABEL_COLUMNS] = scaler.transform(valid_df[LABEL_COLUMNS])
    # joblib.dump(scaler, 'scaler_new.gz')
    df.loc[train_df.index, LABEL_COLUMNS] = train_df[LABEL_COLUMNS]
    df.loc[valid_df.index, LABEL_COLUMNS] = valid_df[LABEL_COLUMNS]
    def get_y(r):
        y_reg = torch.tensor(r[label_columns].astype(float).values, dtype=torch.float)
        time = torch.tensor([r['time_years'].astype(float)], dtype=torch.float)
        event = torch.tensor([r['event'].astype(float)], dtype=torch.float)
        return torch.cat((y_reg, time, event))
    
    datablock = DataBlock(
        blocks=(TransformBlock(type_tfms=lambda row: custom_transform(row, size, valid_idx)), 
                RegressionBlock(n_out=len(LABEL_COLUMNS) + 2)),  # +2 for time and event
        get_x=lambda r: r,
        get_y=get_y,
        splitter=IndexSplitter(valid_idx),
        batch_tfms=aug_transforms(flip_vert=True, mode='bicubic')
    )

    dls = datablock.dataloaders(df, bs=20,num_workers=24)
    current_time = dt.datetime.now().strftime("%Y%m%d-%H%M")
    weights=f"{model_name}_deepsurv_{current_time}"
    wandb.init(name=f"{model_name}_{current_time }",project="deepsurv")
    callbacks = [
        WandbCallback(log='all', log_preds=False, log_model=True),
        SaveModelCallback(monitor='valid_loss', fname=weights),
        EarlyStoppingCallback(monitor='valid_loss', min_delta=0.1, patience=10),
        SkipNoEventBatchCallback(),
        CorrectAverageLossCallback()
    ]

    model, meta = create_timm_model(model_name, n_out=len(LABEL_COLUMNS)+2, n_in=6)
    device = 'cuda' 
    custom_loss_func = CombinedLoss(device)
    c_score=ConcordanceIndex()
    learn = Learner(dls, model, loss_func=custom_loss_func, metrics=[c_score,rmse], cbs=callbacks)
    learn.to_channelslast()
    learn.cuda()
    # learn.lr_find(start_lr=1e-7, end_lr=1e-2)
    learn.fine_tune(60, base_lr=1e-4,freeze_epochs=5)
    
    
def main():
    train("efficientnet_b3", 512)

if __name__ == '__main__':
    main()
