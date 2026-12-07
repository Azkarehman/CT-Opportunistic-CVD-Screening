import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.metrics import confusion_matrix


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_enhanced_residuals(actual, predicted, labels, save_path=None):
    num_labels = len(labels) - 1 if 'SEX' in labels else len(labels)
    fig, axes = plt.subplots(num_labels, 1, figsize=(6, num_labels * 4), squeeze=False)

    label_index = 0
    for i, label in enumerate(labels):
        if label == 'SEX':
            continue  # Skip 'SEX' label

        residuals = predicted[:, i]-actual[:, i]
        mean_residual = np.mean(residuals)
        std_residual = np.std(residuals)
        lower_bound = mean_residual - std_residual
        upper_bound = mean_residual + std_residual

        # Residual plot with mean line and standard deviation shading
        ax = axes[label_index, 0]
        ax.scatter(actual[:, i], residuals, alpha=0.5)
        ax.axhline(mean_residual, color='red', linestyle='--')
        ax.fill_between(actual[:, i], lower_bound, upper_bound, color='green', alpha=0.2)
        
        # Adding quantile bands (e.g., interquartile range)
        lower_quantile, upper_quantile = np.percentile(residuals, [25, 75])
        ax.fill_between(actual[:, i], lower_quantile, upper_quantile, color='blue', alpha=0.1)

        ax.set_xlabel('Actual')
        ax.set_ylabel('Residuals')
        ax.set_title(f'Residual Plot for {label}')

        label_index += 1

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

# Example usage:
# plot_enhanced_residuals(actual_data, predicted_data, list_of_labels)

def plot_density_and_residuals(actual, predicted, labels, save_path=None, include_residuals=False):
    if include_residuals:
        num_cols = 2
    else:
        num_cols = 1

    # Adjust the number of rows in the subplot to exclude 'SEX' label
    num_labels = len(labels) - 1
    fig, axes = plt.subplots(num_labels, num_cols, figsize=(6 * num_cols, num_labels * 4))

    label_index = 0
    for i, label in enumerate(labels):
        if label == 'SEX':
            continue  # Skip 'SEX' label

        # Density plot
        ax = axes[label_index, 0] if include_residuals else axes[label_index]
        sns.kdeplot(x=actual[:, i], y=predicted[:, i], ax=ax, cmap="Blues", shade=True)
        ax.plot([actual[:, i].min(), actual[:, i].max()], [actual[:, i].min(), actual[:, i].max()], 'k--', lw=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'Density Plot for {label}')

        if include_residuals:
            # Residual plot
            residuals = actual[:, i] - predicted[:, i]
            axes[label_index, 1].scatter(predicted[:, i], residuals, alpha=0.5)
            axes[label_index, 1].hlines(0, predicted[:, i].min(), predicted[:, i].max(), colors='k', linestyles='dashed')
            axes[label_index, 1].set_xlabel('Predicted')
            axes[label_index, 1].set_ylabel('Residuals')
            axes[label_index, 1].set_title(f'Residual Plot for {label}')

        label_index += 1  # Increment label_index only if it's not 'SEX'

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_auc_curve(actual, predicted, threshold=0.5):
    # Assuming actual values are binary (0 or 1) and predicted values are continuous
    # Convert actual values to binary if they are not
    actual_binary = (actual > threshold).astype(int)

    # Convert predicted values to binary
    predicted_binary = (predicted > threshold).astype(int)

    # Calculate False Positive Rate and True Positive Rate
    fpr, tpr, thresholds = roc_curve(actual_binary, predicted_binary)
    roc_auc = auc(fpr, tpr)

    # Plotting ROC Curve
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")

    # Plotting Confusion Matrix
    plt.subplot(1, 2, 2)
    cm = confusion_matrix(actual_binary, predicted_binary)
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')

    plt.tight_layout()
    plt.savefig("roc_confusion_matrix.png")
    plt.show()

    return roc_auc



def plot_hexbin_and_residuals(actual, predicted, labels, save_path=None, include_residuals=False, gridsize=50):
    if include_residuals:
        num_cols = 2
    else:
        num_cols = 1

    num_labels = len(labels) - 1
    fig, axes = plt.subplots(num_labels, num_cols, figsize=(6 * num_cols, num_labels * 4))

    label_index = 0
    for i, label in enumerate(labels):
        if label == 'SEX':
            continue

        ax = axes[label_index, 0] if include_residuals else axes[label_index]
        ax.hexbin(actual[:, i], predicted[:, i], gridsize=gridsize, cmap='Blues', mincnt=1)
        ax.plot([actual[:, i].min(), actual[:, i].max()], [actual[:, i].min(), actual[:, i].max()], 'k--', lw=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'Hexbin Plot for {label}')

        if include_residuals:
            residuals = actual[:, i] - predicted[:, i]
            axes[label_index, 1].scatter(predicted[:, i], residuals, alpha=0.5)
            axes[label_index, 1].hlines(0, predicted[:, i].min(), predicted[:, i].max(), colors='k', linestyles='dashed')
            axes[label_index, 1].set_xlabel('Predicted')
            axes[label_index, 1].set_ylabel('Residuals')
            axes[label_index, 1].set_title(f'Residual Plot for {label}')

        label_index += 1

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
    
def bland_altman_plot(actual, predicted, labels,save):
    num_labels = len(labels) - 1 if 'SEX' in labels else len(labels)
    fig, axes = plt.subplots(num_labels, 1, figsize=(6, num_labels * 4), squeeze=False)

    label_index = 0
    for i, label in enumerate(labels):
        if label == 'SEX':
            continue  # Skip 'SEX' label

        data2 = actual[:, i]
        data1 = predicted[:, i]
        mean = np.mean([data1, data2], axis=0)
        # print(mean)
        diff = data1 - data2
        md = np.mean(diff)
        sd = np.std(diff, axis=0)

        ax = axes[label_index, 0]
        ax.scatter(mean, diff, alpha=0.5)
        ax.axhline(md, color='gray', linestyle='--')
        ax.axhline(md + 1.96 * sd, color='gray', linestyle='--')
        ax.axhline(md - 1.96 * sd, color='gray', linestyle='--')
        ax.set_xlabel('Mean of Actual and Predicted')
        ax.set_ylabel('Difference between Actual and Predicted')
        ax.set_title(f'Bland-Altman Plot for {label}')

        label_index += 1

    plt.tight_layout()
    plt.savefig(save)
    plt.show()
    
def plot_scatter_and_residuals(actual, predicted, labels, save_path=None, include_residuals=False, ci=90):
    if include_residuals:
        num_cols = 2
    else:
        num_cols = 1

    num_labels = len(labels) - 1 if 'SEX' in labels else len(labels)
    fig, axes = plt.subplots(num_labels, num_cols, figsize=(6 * num_cols, num_labels * 4), squeeze=False)

    label_index = 0
    for i, label in enumerate(labels):
        if label == 'SEX':
            continue  # Skip 'SEX' label

        # Scatter plot with regression line and confidence interval
        ax = axes[label_index, 0]
        ax.scatter(actual[:, i], predicted[:, i], alpha=0.5)
        # sns.regplot(x=actual[:, i], y=predicted[:, i], ax=ax, line_kws={'color': 'red', 'lw': 1},ci=ci, scatter_kws={'alpha': 0.5})
        # sns.regplot(x=actual[:100, i], y=predicted[:100, i], ax=ax, ci=ci)
        ax.plot([actual[:, i].min(), actual[:, i].max()], [actual[:, i].min(), actual[:, i].max()], 'k--', lw=2)

        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'Scatter Plot for {label}' )

        if include_residuals:
            data2 = actual[:, i]
            data1 = predicted[:, i]
            mean = np.mean([data1, data2], axis=0)
            # print(mean)
            diff = data1 - data2
            md = np.mean(diff)
            sd = np.std(diff, axis=0)

            ax = axes[label_index, 1]
            ax.scatter(mean, diff, alpha=0.5)
            ax.axhline(md, color='gray', linestyle='--')
            ax.axhline(md + 1.96 * sd, color='gray', linestyle='--')
            ax.axhline(md - 1.96 * sd, color='gray', linestyle='--')
            ax.set_xlabel('Mean of Actual and Predicted')
            ax.set_ylabel('Difference between Actual and Predicted')
            ax.set_title(f'Bland-Altman Plot for {label}')
            
        label_index += 1

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
def plot_zoomed_scatter_and_residuals(actual, predicted, labels, iqr_scale=1.5, include_residuals=False, save_path=None):
    sex_index = labels.index('SEX') if 'SEX' in labels else None
    if sex_index is not None:
        labels = labels[:sex_index] + labels[sex_index+1:]
        actual = np.delete(actual, sex_index, axis=1)
        predicted = np.delete(predicted, sex_index, axis=1)

    num_labels = len(labels)
    num_cols = 2 if include_residuals else 1
    fig, axes = plt.subplots(num_labels, num_cols, figsize=(6 * num_cols, num_labels * 4), squeeze=False)

    for i, label in enumerate(labels):
        ax = axes[i, 0]
        
        actual_label_values = actual[:, i]
        q1 = np.percentile(actual_label_values, 25)
        q3 = np.percentile(actual_label_values, 75)
        iqr = q3 - q1
        
        lower_bound = max(actual_label_values.min(), q1 - iqr_scale * iqr*iqr)
        upper_bound = min(actual_label_values.max(), q3 + iqr_scale * iqr*iqr)
        
        # Zoom in on the dense area
        ax.set_xlim(lower_bound, upper_bound)
        ax.set_ylim(lower_bound, upper_bound)
        
        # Scatter plot
        ax.scatter(actual_label_values, predicted[:, i], alpha=0.5)
        ax.plot([lower_bound, upper_bound], [lower_bound, upper_bound], 'k--', lw=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'Scatter Plot for {label} (Zoomed In)')

        if include_residuals:
            # Residual plot axis
            ax_res = axes[i, 1]
            residuals = actual_label_values - predicted[:, i]
            ax_res.scatter(actual[:, i], residuals, alpha=0.5)
            ax_res.hlines(0, lower_bound, upper_bound, colors='k', linestyles='dashed')
            ax_res.set_xlabel('actual')
            ax_res.set_ylabel('Residuals')
            ax_res.set_title(f'Residual Plot for {label}')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
