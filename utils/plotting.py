"""Plotly forensic visualization helpers for CANINEX."""
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from simulator.profiles import SENSOR_NAMES

from .constants import ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN, ACCENT_EMERALD, TEXT_LIGHT, WARNING_RED


def _base_layout(fig, title=None, height=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10, 22, 48, 0.45)",
        font=dict(color=TEXT_LIGHT),
        title=title,
        margin=dict(l=35, r=20, t=50, b=35),
    )
    if height is not None:
        fig.update_layout(height=height)
    return fig


def plot_timeseries(t, readings, title: str = "Simulated 8-Channel Sensor Array Response (SYNTHETIC)"):
    fig = go.Figure()
    for i, name in enumerate(SENSOR_NAMES):
        fig.add_trace(go.Scatter(x=t, y=readings[:, i], mode="lines", name=name))
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Simulated Response (a.u.)")
    return _base_layout(fig, title)


def plot_individual_channels(t, readings):
    """Render a 2x4 grid of all 8 simulated sensor channels individually."""
    fig = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=SENSOR_NAMES,
        shared_xaxes=True,
        vertical_spacing=0.14,
        horizontal_spacing=0.06,
    )
    for i, name in enumerate(SENSOR_NAMES):
        r = (i // 4) + 1
        c = (i % 4) + 1
        fig.add_trace(
            go.Scatter(
                x=t,
                y=readings[:, i],
                mode="lines",
                name=name,
                line=dict(color=ACCENT_CYAN if i % 2 == 0 else ACCENT_BLUE, width=2),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
    return _base_layout(fig, "Individual Virtual Channel Waveforms (SYNTHETIC)", height=460)


def plot_repeat_envelope(t, mean_curve, std_curve):
    """Plot mean +/- std envelope across repeat simulated acquisitions."""
    fig = go.Figure()
    for i, name in enumerate(SENSOR_NAMES):
        fig.add_trace(
            go.Scatter(
                x=t,
                y=mean_curve[:, i],
                mode="lines",
                name=f"{name} (mean)",
                error_y=dict(
                    type="data",
                    array=std_curve[:, i],
                    visible=False,
                ),
            )
        )
    fig.update_xaxes(title="Time (s)")
    fig.update_yaxes(title="Mean Repeat Response (a.u.)")
    return _base_layout(fig, "Repeat Measurement Mean Channels (SYNTHETIC)")


def plot_radar(feature_values, label=""):
    fig = go.Figure()
    clean_vals = [0.0 if np.isnan(v) else float(v) for v in feature_values]
    values = clean_vals + [clean_vals[0]]
    categories = SENSOR_NAMES + [SENSOR_NAMES[0]]
    fig.add_trace(
        go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            name=label,
            line_color=ACCENT_CYAN,
        )
    )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True)))
    return _base_layout(fig, f"8-Channel Peak Fingerprint — {label} (SYNTHETIC)")


def plot_probability_bar(class_probabilities: dict, confidence_threshold: float = 0.55):
    labels = list(class_probabilities.keys())
    values = [class_probabilities[k] for k in labels]
    colors = [
        ACCENT_CYAN if v >= confidence_threshold else ACCENT_BLUE
        for v in values
    ]
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors))
    fig.add_hline(
        y=confidence_threshold,
        line_dash="dash",
        line_color=ACCENT_AMBER,
        annotation_text=f"Uncertainty Gate ({confidence_threshold:.2f})",
    )
    fig.update_yaxes(range=[0, 1], title="Illustrative Model Score")
    fig.update_xaxes(tickangle=20)
    return _base_layout(fig, "Reference Class Similarity Scores (Illustrative Output Only)")


def plot_confusion_matrix(cm, class_names, title: str = "Confusion Matrix (Untouched Holdout Test)"):
    fig = px.imshow(
        np.array(cm),
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Blues",
    )
    fig.update_xaxes(title="Predicted Class", tickangle=25)
    fig.update_yaxes(title="True Class")
    return _base_layout(fig, title, height=520)


def plot_model_comparison(metrics_by_model: dict, title: str = "Model Comparison (Untouched Test Set)"):
    names = list(metrics_by_model.keys())
    acc = [metrics_by_model[n]["accuracy"] for n in names]
    bal = [metrics_by_model[n].get("balanced_accuracy", metrics_by_model[n]["accuracy"]) for n in names]
    f1 = [metrics_by_model[n]["f1_macro"] for n in names]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Accuracy", x=names, y=acc, marker_color=ACCENT_BLUE))
    fig.add_trace(go.Bar(name="Balanced Acc", x=names, y=bal, marker_color=ACCENT_EMERALD))
    fig.add_trace(go.Bar(name="F1 (macro)", x=names, y=f1, marker_color=ACCENT_CYAN))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return _base_layout(fig, title)


def plot_val_vs_test_comparison(val_metrics: dict, test_metrics: dict):
    names = list(val_metrics.keys())
    val_f1 = [val_metrics[n]["cv_f1_macro_mean"] for n in names]
    val_err = [val_metrics[n]["cv_f1_macro_std"] for n in names]
    test_f1 = [test_metrics[n]["f1_macro"] for n in names]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation CV F1 (macro ± std)",
            x=names,
            y=val_f1,
            error_y=dict(type="data", array=val_err),
            marker_color=ACCENT_BLUE,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Untouched Test F1 (macro)",
            x=names,
            y=test_f1,
            marker_color=ACCENT_CYAN,
        )
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return _base_layout(fig, "Grouped Validation vs. Untouched Test Macro-F1")


def plot_roc_curves(roc_curves: Dict[str, Dict[str, Any]], title: str = "One-vs-Rest ROC Curves"):
    fig = go.Figure()
    for cls, data in roc_curves.items():
        fig.add_trace(
            go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=f"{cls} (AUC={data['auc']:.3f})",
            )
        )
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#64748b"))
    fig.update_xaxes(title="False Positive Rate")
    fig.update_yaxes(title="True Positive Rate (Sensitivity)")
    return _base_layout(fig, title, height=450)


def plot_pr_curves(pr_curves: Dict[str, Dict[str, Any]], title: str = "One-vs-Rest Precision-Recall Curves"):
    fig = go.Figure()
    for cls, data in pr_curves.items():
        fig.add_trace(
            go.Scatter(
                x=data["recall"],
                y=data["precision"],
                mode="lines",
                name=f"{cls} (AP={data['ap']:.3f})",
            )
        )
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision")
    return _base_layout(fig, title, height=450)


def plot_fpr_fnr_bars(per_class: Dict[str, Dict[str, Any]]):
    classes = list(per_class.keys())
    fprs = [per_class[c]["fpr"] * 100.0 for c in classes]
    fnrs = [per_class[c]["fnr"] * 100.0 for c in classes]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="False Positive Rate (%)", x=classes, y=fprs, marker_color=WARNING_RED))
    fig.add_trace(go.Bar(name="False Negative Rate (%)", x=classes, y=fnrs, marker_color=ACCENT_AMBER))
    fig.update_layout(barmode="group")
    fig.update_xaxes(tickangle=20)
    fig.update_yaxes(title="Error Rate (%)")
    return _base_layout(fig, "Per-Class False Positive vs. False Negative Rates")


def plot_feature_importance(feature_names: List[str], importances: np.ndarray, top_n: int = 15):
    order = np.argsort(importances)[::-1][:top_n]
    names = [feature_names[i] for i in order][::-1]
    vals = [float(importances[i]) for i in order][::-1]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=ACCENT_CYAN))
    fig.update_xaxes(title="Importance")
    return _base_layout(fig, f"Top {len(names)} Feature Contributions", height=440)


def plot_pca(X: np.ndarray, labels, title="PCA — Feature Space Projection"):
    X_clean = np.nan_to_num(X, nan=0.0)
    X_scaled = StandardScaler().fit_transform(X_clean)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_ * 100.0
    df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "label": labels})
    fig = px.scatter(df, x="PC1", y="PC2", color="label", opacity=0.8)
    fig.update_xaxes(title=f"PC1 ({var[0]:.1f}% var)")
    fig.update_yaxes(title=f"PC2 ({var[1]:.1f}% var)")
    return _base_layout(fig, title)


def plot_environment_variation(df: pd.DataFrame, sensor_col="sensor_1"):
    x_col = "scenario" if "scenario" in df.columns else "environment"
    fig = px.box(df, x=x_col, y=sensor_col, color="label")
    fig.update_xaxes(tickangle=20)
    return _base_layout(fig, f"Scenario / Environmental Variation — {sensor_col}")
