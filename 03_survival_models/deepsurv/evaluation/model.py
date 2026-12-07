from fastai.vision.all import create_timm_model, Learner, MSELossFlat
# LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
#                  "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
#                  "gfr_updated", "bmi"]
LABEL_COLUMNS = ["STDY_AGE", "SEX", "glucose_updated", "hba1c_updated", "tg_updated", 
                 "cholesterol_updated", "Hb_updated", "ldl_updated", "hdl_updated", 
                 "gfr_updated", "bmi","Muscle HU Mean","Muscle CSA (cm^2) Mean",	"SAT HU Mean",	"SAT CSA (cm^2) Mean",	"VAT HU Mean",	"VAT CSA (cm^2) Mean"]


def load_model(model_name, weight_path, size,dls):
    model, _ = create_timm_model(model_name, n_out=len(LABEL_COLUMNS)+2, n_in=6)
    learn = Learner(dls,model)
    learn.load(weight_path)
    return learn.model,learn

