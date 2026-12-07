import torch

def evaluate_model(model, valid_dl):
    model.eval()
    all_preds, all_targs = [], []
    
    with torch.no_grad():
        for xb, yb in valid_dl:
            preds = model(xb)
            all_preds.append(preds.cpu())
            all_targs.append(yb.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_targs = torch.cat(all_targs, dim=0)
    

    return  all_targs.numpy(),  all_preds.numpy()

            
def reverse_normalize(scaler, data):
    return scaler.inverse_transform(data)