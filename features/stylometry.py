import string
import re
import math
import pandas as pd
import numpy as np
from collections import Counter
import emoji
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────────────────────
# Word lists for feature extraction
# ─────────────────────────────────────────────────────────
FUNCTION_WORDS = set([
    'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'but',
    'in', 'to', 'of', 'for', 'with', 'as', 'by', 'that', 'this', 'it',
    'not', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'shall', 'should', 'may',
    'might', 'can', 'could', 'i', 'you', 'he', 'she', 'we', 'they',
    'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'our',
    'their', 'mine', 'yours', 'if', 'then', 'so', 'because', 'when',
    'while', 'although', 'also', 'just', 'about', 'very', 'really',
    'no', 'yes', 'ok', 'like', 'know', 'think', 'want', 'need',
])

SLANG_WORDS = {
    'lol', 'lmao', 'omg', 'idk', 'btw', 'tbh', 'imo', 'imho', 'rn',
    'fr', 'af', 'u', 'ur', 'yall', 'gonna', 'wanna', 'bruh', 'bro',
    'ngl', 'smh', 'fomo', 'yolo', 'dm', 'gg', 'wp', 'ez', 'noob',
    'haha', 'hehe', 'hihi', 'xd', 'rofl', 'stfu', 'gtfo',
    'ily', 'ilysm', 'tysm', 'ty', 'np', 'nvm', 'ofc', 'ikr', 'ik',
}

HINGLISH_WORDS = {
    'hai', 'hain', 'nahi', 'kya', 'kab', 'kaise', 'kyu', 'kyun',
    'acha', 'accha', 'thik', 'sahi', 'naa', 'haa', 'toh', 'bhi',
    'bas', 'abhi', 'matlab', 'padh', 'kar', 'chal', 'bol', 'de',
    'le', 'ja', 'aa', 'ab', 'ye', 'vo', 'wo', 'yeh', 'woh',
    'phir', 'fir', 'bohot', 'bahut', 'zyada', 'kam', 'kuch',
    'mast', 'badhiya', 'zabardast', 'pagal', 'bakwas', 'yaar',
}

_WORD_RE = re.compile(r'[a-zA-Z]+')
_ELONGATION_RE = re.compile(r'(.)\1{2,}')
_MULTI_PUNCT_RE = re.compile(r'[!?\.]{2,}')
_URL_RE = re.compile(r'https?://')
_SENTENCE_SPLIT_RE = re.compile(r'[.!?\n]+')


def _fast_tokenize(msg):
    """Fast regex-based tokenizer — 10x faster than NLTK word_tokenize."""
    return _WORD_RE.findall(msg)


# ─────────────────────────────────────────────────────────
# Vectorized Feature Extraction (FAST)
# ─────────────────────────────────────────────────────────
def extract_features(df):
    """
    Extracts stylometric features using vectorized pandas ops where possible.
    Falls back to a fast loop for complex features.
    ~10x faster than the row-by-row NLTK version.
    """
    df = df.copy()
    msgs = df['Message'].fillna('').astype(str)

    # ── Vectorized basic features (instant) ───────────
    df['msg_length'] = msgs.str.len()
    df['punctuation_count'] = msgs.apply(lambda m: sum(1 for c in m if c in string.punctuation))
    df['exclamation_count'] = msgs.str.count('!')
    df['question_count'] = msgs.str.count(r'\?')
    df['period_count'] = msgs.str.count(r'\.')
    df['comma_count'] = msgs.str.count(',')
    df['ellipsis_count'] = msgs.str.count(r'\.\.\.')
    df['consecutive_punct'] = msgs.apply(lambda m: len(_MULTI_PUNCT_RE.findall(m)))
    df['caps_count'] = msgs.apply(lambda m: sum(1 for c in m if c.isupper()))
    df['emoji_count'] = msgs.apply(lambda m: emoji.emoji_count(m))
    df['has_url'] = msgs.apply(lambda m: int(bool(_URL_RE.search(m)))).astype(int)
    df['word_elongation'] = msgs.apply(lambda m: len(_ELONGATION_RE.findall(m)))
    df['num_digits'] = msgs.apply(lambda m: sum(1 for c in m if c.isdigit()))
    df['starts_with_caps'] = msgs.apply(lambda m: int(m[0].isupper()) if m else 0).astype(int)

    # ── Fast loop for word-level features ─────────────
    word_counts = []
    avg_word_lens = []
    vocab_richnesses = []
    hapax_ratios = []
    slang_counts = []
    hinglish_counts = []
    fw_ratios = []
    all_caps_words_list = []

    for msg in msgs:
        words = _fast_tokenize(msg)
        words_lower = [w.lower() for w in words]
        wc = len(words)

        word_counts.append(wc)

        if wc > 0:
            avg_word_lens.append(sum(len(w) for w in words) / wc)
            unique = set(words_lower)
            vocab_richnesses.append(len(unique) / wc)
            # Hapax: words appearing exactly once
            freq = Counter(words_lower)
            hapax_ratios.append(sum(1 for c in freq.values() if c == 1) / wc)
            # Word-set features
            slang_counts.append(sum(1 for w in words_lower if w in SLANG_WORDS))
            hinglish_counts.append(sum(1 for w in words_lower if w in HINGLISH_WORDS))
            fw_ratios.append(sum(1 for w in words_lower if w in FUNCTION_WORDS) / wc)
            all_caps_words_list.append(sum(1 for w in words if w.isupper() and len(w) > 1))
        else:
            avg_word_lens.append(0)
            vocab_richnesses.append(0)
            hapax_ratios.append(0)
            slang_counts.append(0)
            hinglish_counts.append(0)
            fw_ratios.append(0)
            all_caps_words_list.append(0)

    df['word_count'] = word_counts
    df['avg_word_length'] = avg_word_lens
    df['vocab_richness'] = vocab_richnesses
    df['hapax_ratio'] = hapax_ratios
    df['slang_count'] = slang_counts
    df['hinglish_count'] = hinglish_counts
    df['fw_ratio'] = fw_ratios
    df['all_caps_words'] = all_caps_words_list

    # ── Derived ratios (vectorized) ───────────────────
    char_count = df['msg_length'].clip(lower=1)
    word_count = df['word_count'].clip(lower=1)

    df['punct_ratio'] = df['punctuation_count'] / char_count
    df['caps_ratio'] = df['caps_count'] / char_count
    df['emoji_ratio'] = df['emoji_count'] / word_count
    df['slang_ratio'] = df['slang_count'] / word_count
    df['hinglish_ratio'] = df['hinglish_count'] / word_count
    df['digit_ratio'] = df['num_digits'] / char_count
    df['has_question'] = (df['question_count'] > 0).astype(int)
    df['char_diversity'] = msgs.apply(lambda m: len(set(m.lower())) / max(len(m), 1))

    # Drop intermediate columns, keep only features
    drop_cols = ['num_digits']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df


# ─────────────────────────────────────────────────────────
# TF-IDF Feature Extraction
# ─────────────────────────────────────────────────────────
def extract_tfidf_features(messages, char_ngram_range=(2, 3), word_ngram_range=(1, 2),
                           max_char_features=100, max_word_features=60):
    """
    Extracts TF-IDF features. Tuned for speed on large datasets.
    """
    # Character n-grams
    char_vec = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=char_ngram_range,
        max_features=max_char_features,
        sublinear_tf=True,
    )
    char_matrix = char_vec.fit_transform(messages)

    # Word n-grams
    word_vec = TfidfVectorizer(
        analyzer='word',
        ngram_range=word_ngram_range,
        max_features=max_word_features,
        sublinear_tf=True,
    )
    word_matrix = word_vec.fit_transform(messages)

    return char_matrix, word_matrix, char_vec, word_vec


# ─────────────────────────────────────────────────────────
# Aggregation helpers
# ─────────────────────────────────────────────────────────
def get_author_style_profiles(features_df):
    numeric_cols = features_df.select_dtypes(include='number').columns
    profile_df = features_df.groupby('Author')[numeric_cols].mean().reset_index()
    return profile_df


def extract_author_vocabulary(df, author, top_n=20):
    author_msgs = df[df['Author'] == author]['Message'].tolist()
    all_words = []
    for msg in author_msgs:
        all_words.extend(w.lower() for w in _fast_tokenize(str(msg)))
    return [word for word, count in Counter(all_words).most_common(top_n)]


def extract_author_emojis(df, author, top_n=5):
    author_msgs = df[df['Author'] == author]['Message'].tolist()
    all_emojis = []
    for msg in author_msgs:
        all_emojis.extend(c for c in msg if c in emoji.EMOJI_DATA)
    return [e for e, count in Counter(all_emojis).most_common(top_n)]
