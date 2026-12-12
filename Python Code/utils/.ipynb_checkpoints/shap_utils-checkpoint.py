from utils.data_loaders import load_dataset
import shap
import numpy as np
import torch 
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory, ScaledTranslation
import math
import os

def plot_shap_all(shap_values, X, feature_names, model_name="Model",
                  top_n=None, row_height=0.28, save_path=None, show = False):
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]          # most important first
    if top_n is not None:
        order = order[:top_n]
    n = len(order)

    labels = [f"{index + 1}) {feature_names[i]}  {mean_abs[i]:.2f}" for index, i in enumerate(order)]

    plt.figure(figsize=(10, 10))
    shap.summary_plot(shap_values[:, order],X.iloc[:, order].values,feature_names=labels,max_display=n,       
        sort=False, show=False,plot_size=None)
    plt.title(model_name)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
    if show == True:
        plt.show()
    else:
        plt.close()

def calculate_shap(model, train_dataloader, test_dataloader, feature_names, device):
    """
    Helper function to calculate SHAP values for DFNN and DCNN.
    """
    background_data = []
    for inputs, labels in train_dataloader:
        inputs = inputs.to(device)
        background_data.append(inputs)

    background_tensor = torch.cat(background_data)    

    test_inputs  = []
    for inputs, labels in test_dataloader:
        inputs = inputs.to(device)
        test_inputs.append(inputs)
        
    test_inputs = torch.cat(test_inputs) 
    
    model.eval()
    explainer = shap.GradientExplainer(model, background_tensor)
    shap_values = explainer(test_inputs)

    return shap_values, test_inputs, explainer

def find_contribution(shap_values, feature_names, dcnn=False):
    """
    Mean |SHAP| per feature, averaged within each category.
    feature_names must be in the same order as the columns of shap_values.
    With dcnn=True, columns named with digits ("0"..."767") are the DCNN embedding dimensions.
    """
    categories = {
        "color": ["Mean Hue", "Mean Saturation", "Mean Brightness", "SD Saturation", "SD Brightness", "SD Hue"],
        "edge": ["Edge Density", "1st order edge density"],
        "complexity": ["Entropy"],
        "spatial_frequency": ["Fourier Slope", "Fourier Sigma"],
        "symmetry": ["Symmetry up-down", "Symmetry left-right"],
        "objects": ["Bed", "Cabinet", "Chair", "Computer", "Cushion", "Desk", "Lamp", "Light",
                    "Painting", "Sink", "Sofa", "Stove", "Swivel Chair", "Table", "Window"],
        "contour": ["Contour Curvature", "Contour Length", "Contour Orientation"],
        "spatial_layout": ["Semi-enclosed area", "Enclosed area", "Far-away horizon", "Open area"],
        "functions": ["Cleaning", "Exercise", "Gaming", "Playing", "Reading", "Shopping",
                      "Socializing", "Using tools", "Working"],
    }
    low_level = ["color", "edge", "complexity", "spatial_frequency"]
    mid_level = ["symmetry", "objects", "contour", "spatial_layout"]
    high_level = ["functions"]

    feature_names = [str(f) for f in feature_names]
    mean_abs_shap = np.abs(shap_values).mean(axis=0).squeeze()
    if len(feature_names) != len(mean_abs_shap):
        raise ValueError(f"{len(feature_names)} feature names but {len(mean_abs_shap)} SHAP columns")
    shap_by_name = dict(zip(feature_names, mean_abs_shap))

    # Stop if a data column has no category, or a listed name is not in the data
    listed = {name for names in categories.values() for name in names}
    hand_crafted = {name for name in feature_names if not name.isdigit()}
    if hand_crafted != listed:
        raise ValueError(f"Not in any category: {sorted(hand_crafted - listed)}; "
                         f"listed but not in data: {sorted(listed - hand_crafted)}")

    contributions = {cat: np.mean([shap_by_name[n] for n in names]) for cat, names in categories.items()}
    if dcnn:
        contributions["DCNN Features"] = np.mean([shap_by_name[n] for n in feature_names if n.isdigit()])

    hierarchical = {
        "low_level": sum(contributions[c] for c in low_level),
        "mid_level": sum(contributions[c] for c in mid_level),
        "high_level": sum(contributions[c] for c in high_level),
    }
    return contributions, hierarchical

def plot_contributions(ax, contributions, contributions_group, extra_label=None, ymax=None):
    low_level = ["color", "edge", "complexity", "spatial_frequency"]
    mid_level = ["symmetry", "objects", "contour", "spatial_layout"]
    high_level = ["functions"]

    text_size = 7
    df = pd.DataFrame(list(contributions.items()), columns=["Category", "Contribution"])
    colors = []
    for cat in df["Category"]:
        if cat.lower() in low_level:
            colors.append(sns.color_palette("Greys", 9)[3])
        elif cat.lower() in mid_level:
            colors.append(sns.color_palette("Greys", 9)[5])
        elif cat.lower() in high_level:
            colors.append(sns.color_palette("Greys", 9)[7])
        elif extra_label and cat == extra_label:
            colors.append("black")
        else:
            colors.append(sns.color_palette("Greys", 9)[1])
    sns.barplot(data=df, x="Category", y="Contribution", palette=colors, ax=ax)
    ax.set_xticklabels(df["Category"], rotation=45, ha="right")
    max_contrib = df["Contribution"].max() if ymax is None else ymax
    ax.set_ylim(0, max_contrib * 1.18)
    for p, h in zip(ax.patches, df["Contribution"]):
        ax.text(p.get_x() + p.get_width()/2, h + max_contrib*0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9, color="black")

    group_counts = [
        len(low_level),
        len(mid_level),
        len(high_level)
    ]
    if extra_label:
        group_counts.append(1)

    cum_counts = [0] + [sum(group_counts[:i+1]) for i in range(len(group_counts))]
    positions = [(cum_counts[i] + cum_counts[i+1]-1)/2 for i in range(len(group_counts))]

    # ax.text(positions[0], max_contrib*1.1, f"Low: {round(contributions_group['low_level'].item(),2)}", ha="center", va="bottom", fontsize=text_size, color="black", fontweight='bold')
    # ax.text(positions[1], max_contrib*1.1, f"Mid: {round(contributions_group['mid_level'].item(),2)}", ha="center", va="bottom", fontsize=text_size, color="black", fontweight='bold')
    # ax.text(positions[2], max_contrib*1.1, f"High: {round(contributions_group['high_level'].item(),2)}", ha="center", va="bottom", fontsize=text_size, color="black", fontweight='bold')
    # if extra_label:
    #     ax.text(positions[3], max_contrib*1.1, f"DCNN: {round(contributions[extra_label].item(),2)}", ha="center", va="bottom", fontsize=text_size, color="black", fontweight='bold')

    for i in range(1, len(cum_counts)):
        ax.axvline(cum_counts[i]-0.5, color='black', linestyle='dotted', linewidth=1)

    low_end = len(low_level) - 0.5
    mid_end = low_end + len(mid_level)
    high_end = mid_end + len(high_level)
    ax.axvline(low_end, color='black', linestyle='dotted', linewidth=1)
    ax.axvline(mid_end, color='black', linestyle='dotted', linewidth=1)
    ax.axvline(high_end, color='black', linestyle='dotted', linewidth=1)
    if extra_label:
        extra_idx = df.index[df['Category'] == extra_label][0]
        ax.axvline(extra_idx + 0.5, color='black', linestyle='dotted', linewidth=1)


def _draw_model_circles(ax, features, model_presence, model_order, show_header,
                        tick_len=20, gap=4, spacing=11, marker_size=7, header_fontsize=9):
    """
    Draw one column of circles per model between the y-axis and the tick labels.
    `features` is ordered most important first (as plotted top to bottom with sort=False).
    A circle is filled when the feature is in that model's top 10.
    If show_header, the model names are written at 45° above their circle column.
    """
    n_models = len(model_order)
    fig = ax.figure
    base = blended_transform_factory(ax.transAxes, ax.transData)

    # Push the tick labels left to make room for the circle columns
    ax.tick_params(axis="y", length=tick_len, pad=gap + n_models * spacing + gap)

    def x_offset(m):  # points left of the axis; m=0 (LR) is the left-most column
        return -(tick_len + gap + (n_models - 1 - m) * spacing + spacing / 2)

    n = len(features)
    for k, feat in enumerate(features):
        y = n - 1 - k  # summary_plot(sort=False) puts the first feature on top
        present = model_presence.get(str(feat), set())
        for m in range(n_models):
            trans = base + ScaledTranslation(x_offset(m) / 72, 0, fig.dpi_scale_trans)
            ax.plot([0], [y], marker="o", markersize=marker_size, linestyle="none",
                    markerfacecolor="black" if m in present else "white",
                    markeredgecolor="black", markeredgewidth=0.8,
                    transform=trans, clip_on=False)

    if show_header and n > 0:
        dy = (marker_size / 2 + 3) / 72
        for m, name in enumerate(model_order):
            trans = base + ScaledTranslation(x_offset(m) / 72, dy, fig.dpi_scale_trans)
            ax.text(0, n - 1, name, rotation=45, rotation_mode="anchor", ha="left", va="bottom",
                    fontsize=header_fontsize, fontweight="bold", transform=trans, clip_on=False)


def plot_shap_summary_with_values(shap_values, X, feature_names=None, model_name="Model", model_presence=None,
                                  model_order=("LR", "RF", "DFNN", "C-DCNN"), show_model_header=False):
    """
    model_presence: dict mapping feature name -> set of model indices (positions in model_order)
    whose top 10 contains that feature. Circles are drawn left to right in model_order.
    show_model_header: write the model names above the circle columns.
    """
    # Compute mean absolute SHAP values
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Sort features by importance
    sorted_idx = np.argsort(mean_abs_shap)[::-1][:10]
    sorted_features = X.columns[sorted_idx] if feature_names is None else [feature_names[i] for i in sorted_idx]
    sorted_means = mean_abs_shap[sorted_idx]

    labels_with_values = [f"{feat} {val:.2f}" for feat, val in zip(sorted_features, sorted_means)]

    # Plot (sort=False keeps our order: most important on top)
    plt.title(model_name)
    shap.summary_plot(shap_values[:, sorted_idx], X.iloc[:, sorted_idx], feature_names=labels_with_values,
                      sort=False, show=False, plot_size=None)

    if model_presence is not None:
        _draw_model_circles(plt.gca(), sorted_features, model_presence, model_order, show_model_header)

def shap_summary_plot_all_models(shap_values_reg, X_test_reg,
                                 shap_values_forest, X_test_forest,
                                 shap_values_dfnn, X_test_dfnn,
                                 shap_values_dcnn, X_test_dcnn,
                                 feature_names, feature_names_dcnn,
                                save, save_loc):
    all_shap_vals = np.concatenate([
        shap_values_reg.flatten(),
        shap_values_forest.flatten(),
        shap_values_dfnn.flatten(),
        shap_values_dcnn.flatten()
    ])
    max_abs_val = np.max(np.abs(all_shap_vals))
    ylim = [-max_abs_val, max_abs_val]

    # Which models (0=LR, 1=RF, 2=DFNN, 3=C-DCNN) have each feature in their top 10
    model_order = ["LR", "RF", "DFNN", "C-DCNN"]
    presence = {}
    for m, (sv, X) in enumerate([(shap_values_reg, X_test_reg), (shap_values_forest, X_test_forest),
                                 (shap_values_dfnn, X_test_dfnn), (shap_values_dcnn, X_test_dcnn)]):
        for f in X.columns[np.argsort(np.abs(sv).mean(axis=0))[::-1][:10]]:
            presence.setdefault(str(f), set()).add(m)

    plt.figure(figsize=(15, 12))

    plt.subplot(4, 1, 1)
    plot_shap_summary_with_values(shap_values_reg, X_test_reg, model_name="Linear Regression", feature_names = X_test_reg.columns, model_presence=presence,
                                  model_order=model_order, show_model_header=True) #X_test_reg
    plt.xlim(ylim)

    plt.subplot(4, 1, 2)
    plot_shap_summary_with_values(shap_values_forest, X_test_forest, model_name="Random Forest", feature_names = X_test_forest.columns, model_presence=presence)
    plt.xlim(ylim)

    plt.subplot(4, 1, 3)
    plot_shap_summary_with_values(shap_values_dfnn, X_test_dfnn,feature_names=X_test_dfnn.columns,model_name="DFNN", model_presence=presence)
    plt.xlim(ylim)
    plt.subplot(4, 1, 4)
    plot_shap_summary_with_values(shap_values_dcnn, X_test_dcnn,feature_names=X_test_dcnn.columns,model_name="C-DCNN", model_presence=presence)

    plt.xlim(ylim)
    plt.tight_layout()

    if save == True:
        plt.savefig(save_loc, format = "svg")
    plt.show()

def get_top_shap_names(X_test, shap_values,n):

    return list(X_test.columns[np.argsort(np.abs(shap_values).mean(0))[::-1]][:n])

def dependence_with_interaction(X_test, shap_values, save, save_loc,
                                n_features=10, per_fig=5, n_interactions=2,
                                fig_width=12, row_height=3):
    top_shap = list(get_top_shap_names(X_test, shap_values, n_features))
    base, ext = os.path.splitext(save_loc)
    n_figs = math.ceil(len(top_shap) / per_fig)

    for f in range(n_figs):
        chunk = top_shap[f * per_fig:(f + 1) * per_fig]
        fig, axes = plt.subplots(len(chunk), n_interactions,
                                 figsize=(fig_width, row_height * len(chunk)),
                                 squeeze=False)

        for r, feat in enumerate(chunk):
            feat_idx = X_test.columns.get_loc(feat)
            inter = shap.utils.approximate_interactions(feat_idx, shap_values, X_test)[:n_interactions]
            for c, inter_idx in enumerate(inter):
                ax = axes[r, c]
                shap.dependence_plot(feat_idx, shap_values, X_test,
                                     interaction_index=X_test.columns[inter_idx],
                                     ax=ax, show=False)
                ax.set_title(feat)

        fig.tight_layout()
        if save:
            fig.savefig(f"{base}_part{f + 1}{ext}", format="svg", bbox_inches="tight")
        plt.show()
        plt.close(fig)


