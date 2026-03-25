import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

def plot_message_length_comparison(features_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x='Author', y='msg_length', data=features_df, ax=ax)
    ax.set_title("Message Length Comparison")
    ax.set_ylabel("Message Length (characters)")
    plt.xticks(rotation=45)
    return fig
    
def plot_emoji_usage(features_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    emoji_sums = features_df.groupby('Author')['emoji_count'].sum().reset_index()
    sns.barplot(x='Author', y='emoji_count', data=emoji_sums, ax=ax)
    ax.set_title("Total Emoji Usage per User")
    ax.set_ylabel("Total Emojis")
    plt.xticks(rotation=45)
    return fig
    
def plot_punctuation_usage(features_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    puncts = features_df.groupby('Author')[['exclamation_count', 'question_count', 'period_count']].sum().reset_index()
    puncts_melted = puncts.melt(id_vars='Author', var_name='Punctuation Type', value_name='Count')
    sns.barplot(x='Author', y='Count', hue='Punctuation Type', data=puncts_melted, ax=ax)
    ax.set_title("Punctuation Usage Comparison")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45)
    return fig
