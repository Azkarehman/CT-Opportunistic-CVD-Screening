import torch

def evaluate_model(model, valid_dl, scaler):
    model.eval()
    all_preds, all_targs = [], []
    
    with torch.no_grad():
        for xb, yb in valid_dl:
            preds = model(xb)
            all_preds.append(preds.cpu())
            all_targs.append(yb.cpu())

    # Convert lists to tensors
    all_preds = torch.cat(all_preds, dim=0)
    all_targs = torch.cat(all_targs, dim=0)

    # Return unnormalized values
    return reverse_normalize(scaler, all_targs.numpy()), reverse_normalize(scaler, all_preds.numpy())

            
def reverse_normalize(scaler, data):
    return scaler.inverse_transform(data)