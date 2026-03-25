import string
import pandas as pd
from collections import Counter
import emoji
from app.preprocessing import tokenize_message

SLANG_WORDS = {'lol', 'lmao', 'omg', 'idk', 'btw', 'tbh', 'imo', 'imho', 'rn', 'fr', 'af', 'u', 'ur', 'yall', 'gonna', 'wanna'}

def extract_features(df):
    """
    Given a DataFrame with an 'Author' and 'Message' column, 
    calculates stylometric features for each message.
    Returns a new DataFrame with the features.
    """
    features_list = []
    
    for idx, row in df.iterrows():
        if pd.isna(row['Message']):
            continue
        msg = str(row['Message'])
        author = row['Author']
        
        # Basic length features
        msg_length = len(msg)
        words = [w for w in tokenize_message(msg) if w.isalnum()]
        word_count = len(words)
        
        if word_count > 0:
            avg_word_length = sum(len(w) for w in words) / word_count
            vocab_richness = len(set(word.lower() for word in words)) / word_count
        else:
            avg_word_length = 0
            vocab_richness = 0
            
        # Punctuation and Caps
        punctuation_count = sum(1 for char in msg if char in string.punctuation)
        caps_count = sum(1 for char in msg if char.isupper())
        
        # Emojis
        emoji_count = emoji.emoji_count(msg)
        
        # Slang usage
        slang_count = sum(1 for word in words if word.lower() in SLANG_WORDS)
        
        # Specific punctuations
        exclamation_count = msg.count('!')
        question_count = msg.count('?')
        period_count = msg.count('.') 
        
        features_list.append({
            'Author': author,
            'Message': msg,
            'msg_length': msg_length,
            'word_count': word_count,
            'avg_word_length': avg_word_length,
            'vocab_richness': vocab_richness,
            'punctuation_count': punctuation_count,
            'caps_count': caps_count,
            'emoji_count': emoji_count,
            'slang_count': slang_count,
            'exclamation_count': exclamation_count,
            'question_count': question_count,
            'period_count': period_count
        })
        
    return pd.DataFrame(features_list)

def get_author_style_profiles(features_df):
    """
    Aggregates the features to create a style profile per author.
    """
    numeric_cols = features_df.select_dtypes(include='number').columns
    profile_df = features_df.groupby('Author')[numeric_cols].mean().reset_index()
    return profile_df

def extract_author_vocabulary(df, author, top_n=20):
    """
    Extracts the most frequently used words by an author.
    """
    author_msgs = df[df['Author'] == author]['Message'].tolist()
    all_words = []
    for msg in author_msgs:
        words = [w.lower() for w in tokenize_message(str(msg)) if w.isalnum()]
        all_words.extend(words)
    return [word for word, count in Counter(all_words).most_common(top_n)]

def extract_author_emojis(df, author, top_n=5):
    """
    Finds the most used emojis by an author.
    """
    author_msgs = df[df['Author'] == author]['Message'].tolist()
    all_emojis = []
    for msg in author_msgs:
        emojis_in_msg = [c for c in msg if c in emoji.EMOJI_DATA]
        all_emojis.extend(emojis_in_msg)
    return [e for e, count in Counter(all_emojis).most_common(top_n)]
