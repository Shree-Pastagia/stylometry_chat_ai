import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Set a clean aesthetic
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams.update({
    'figure.facecolor': '#0e1117',
    'axes.facecolor': '#1a1d23',
    'text.color': '#fafafa',
    'axes.labelcolor': '#fafafa',
    'xtick.color': '#cccccc',
    'ytick.color': '#cccccc',
    'axes.edgecolor': '#333333',
    'grid.color': '#2a2d35',
})


def plot_message_length_comparison(features_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("magma", n_colors=features_df['Author'].nunique())
    sns.violinplot(x='Author', y='msg_length', data=features_df, ax=ax, palette=palette, inner='box')
    ax.set_title("Message Length Distribution", fontsize=14, fontweight='bold', color='#fafafa')
    ax.set_ylabel("Message Length (chars)", fontsize=11)
    ax.set_xlabel("Author", fontsize=11)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    return fig


def plot_emoji_usage(features_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    emoji_sums = features_df.groupby('Author')['emoji_count'].sum().reset_index()
    palette = sns.color_palette("viridis", n_colors=len(emoji_sums))
    bars = sns.barplot(x='Author', y='emoji_count', data=emoji_sums, ax=ax, palette=palette)
    for bar in bars.patches:
        bars.annotate(f'{int(bar.get_height())}',
                      (bar.get_x() + bar.get_width() / 2., bar.get_height()),
                      ha='center', va='bottom', fontsize=10, color='#fafafa')
    ax.set_title("Total Emoji Usage", fontsize=14, fontweight='bold', color='#fafafa')
    ax.set_ylabel("Total Emojis", fontsize=11)
    ax.set_xlabel("Author", fontsize=11)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    return fig


def plot_punctuation_usage(features_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    punct_cols = ['exclamation_count', 'question_count', 'period_count']
    available = [c for c in punct_cols if c in features_df.columns]
    if not available:
        return fig
    puncts = features_df.groupby('Author')[available].sum().reset_index()
    puncts_melted = puncts.melt(id_vars='Author', var_name='Punctuation', value_name='Count')
    puncts_melted['Punctuation'] = puncts_melted['Punctuation'].str.replace('_count', '').str.title()
    sns.barplot(x='Author', y='Count', hue='Punctuation', data=puncts_melted, ax=ax, palette='Set2')
    ax.set_title("Punctuation Usage", fontsize=14, fontweight='bold', color='#fafafa')
    ax.set_ylabel("Count", fontsize=11)
    ax.set_xlabel("Author", fontsize=11)
    ax.legend(title='Type', facecolor='#1a1d23', edgecolor='#333', labelcolor='#fafafa')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    return fig


def plot_confusion_matrix(cm, classes):
    fig, ax = plt.subplots(figsize=(max(6, len(classes)*1.5), max(5, len(classes)*1.2)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax,
                linewidths=0.5, linecolor='#333')
    ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold', color='#fafafa')
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    plt.tight_layout()
    return fig


def plot_feature_importance(feature_names, importances, top_n=12):
    n = min(top_n, len(feature_names))
    indices = np.argsort(importances)[::-1][:n]
    names = [feature_names[i] for i in indices]
    values = [importances[i] for i in indices]

    fig, ax = plt.subplots(figsize=(10, 5))
    palette = sns.color_palette("rocket_r", n_colors=n)
    bars = ax.barh(range(n), values[::-1], color=palette)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names[::-1], fontsize=10)
    ax.set_title("Top Feature Importances", fontsize=14, fontweight='bold', color='#fafafa')
    ax.set_xlabel("Importance", fontsize=11)
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9, color='#fafafa')
    plt.tight_layout()
    return fig


def plot_style_radar(profiles_df, authors=None):
    """Spider/radar chart comparing author style profiles."""
    if authors is None:
        authors = profiles_df['Author'].tolist()

    radar_cols = [c for c in ['avg_word_length', 'vocab_richness', 'punct_ratio',
                              'caps_ratio', 'emoji_ratio', 'slang_ratio', 'fw_ratio']
                  if c in profiles_df.columns]
    if not radar_cols or len(authors) < 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "Need ≥2 authors & style features\nfor radar chart",
                ha='center', va='center', fontsize=12, color='#fafafa')
        ax.set_facecolor('#1a1d23')
        return fig

    N = len(radar_cols)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor('#1a1d23')
    fig.patch.set_facecolor('#0e1117')

    colors = sns.color_palette("husl", n_colors=len(authors))
    for i, author in enumerate(authors):
        row = profiles_df[profiles_df['Author'] == author]
        if row.empty:
            continue
        values = row[radar_cols].values.flatten().tolist()
        # Normalize to 0-1 for each column
        col_maxes = profiles_df[radar_cols].max().values
        col_maxes[col_maxes == 0] = 1
        values = [v/m for v, m in zip(values, col_maxes)]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=author, color=colors[i])
        ax.fill(angles, values, alpha=0.15, color=colors[i])

    ax.set_xticks(angles[:-1])
    labels = [c.replace('_', ' ').title() for c in radar_cols]
    ax.set_xticklabels(labels, fontsize=9, color='#fafafa')
    ax.set_title("Author Style Profiles", fontsize=14, fontweight='bold', color='#fafafa', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), facecolor='#1a1d23', edgecolor='#333', labelcolor='#fafafa')
    ax.tick_params(colors='#999')
    ax.spines['polar'].set_color('#444')
    ax.grid(color='#333')
    plt.tight_layout()
    return fig


def plot_vocabulary_richness(features_df):
    """Compare vocabulary richness metrics across authors."""
    rich_cols = [c for c in ['vocab_richness', 'hapax_ratio', 'simpson_diversity']
                 if c in features_df.columns]
    if not rich_cols:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No vocabulary richness features available",
                ha='center', va='center', fontsize=12, color='#fafafa')
        return fig

    fig, axes = plt.subplots(1, len(rich_cols), figsize=(5*len(rich_cols), 5))
    if len(rich_cols) == 1:
        axes = [axes]
    palette = sns.color_palette("coolwarm", n_colors=features_df['Author'].nunique())
    for ax, col in zip(axes, rich_cols):
        sns.boxplot(x='Author', y=col, data=features_df, ax=ax, palette=palette)
        ax.set_title(col.replace('_', ' ').title(), fontsize=12, fontweight='bold', color='#fafafa')
        ax.set_xlabel(''); ax.set_ylabel('')
        plt.sca(ax)
        plt.xticks(rotation=30, ha='right')
    fig.suptitle("Vocabulary Richness Metrics", fontsize=14, fontweight='bold', color='#fafafa', y=1.02)
    plt.tight_layout()
    return fig
