from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import random
import re

import nltk
nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ─────────────────────────────────────────────────────────
# 1. SENTIMENT / MOOD DETECTION (VADER + Hinglish keywords)
# ─────────────────────────────────────────────────────────

_sia = SentimentIntensityAnalyzer()

HINGLISH_MOOD = {
    'angry':    ['idiot','stupid','dumb','pagal','gadha','shutup','chup','hate',
                 'wtf','bakwas','bevkoof','fool','mad','gandu','saale','kameena','bkl'],
    'happy':    ['nice','great','awesome','amazing','love','haha','lol','lmao',
                 '😂','🤣','mast','badhiya','sahi','cool','best','badiya','zabardast','mazza'],
    'sad':      ['sad','bad','worst','cry','miss','alone','bura','dukh','😢','😭','sorry','galti'],
    'confused': ['confused','samajh','pata nahi','idk','dunno','kya matlab','what do you mean'],
}

def detect_mood(text):
    """
    Two-stage mood detection:
      Stage 1 – NLTK VADER sentiment scores
      Stage 2 – Hinglish keyword boost
    Returns one of: happy, angry, sad, confused, neutral
    """
    scores = _sia.polarity_scores(text)
    text_lower = text.lower()
    words = set(re.findall(r'\w+', text_lower))

    # Keyword scoring
    kw_scores = {}
    for mood, keywords in HINGLISH_MOOD.items():
        hits = sum(1 for kw in keywords if kw in words or kw in text_lower)
        if hits:
            kw_scores[mood] = hits

    # If strong keyword signal, trust it first
    if kw_scores:
        best_kw = max(kw_scores, key=kw_scores.get)
        if kw_scores[best_kw] >= 1:
            return best_kw

    # Otherwise fall back to VADER compound score
    compound = scores['compound']
    if compound >= 0.3:
        return 'happy'
    elif compound <= -0.3:
        return 'angry'
    elif scores['neu'] > 0.85:
        return 'neutral'
    else:
        return 'neutral'


# ─────────────────────────────────────────────────────────
# 2. MESSAGE TYPE CLASSIFIER
# ─────────────────────────────────────────────────────────

def classify_message_type(text):
    """
    Rule-based message-type classifier.
    Returns: greeting / farewell / question / statement
    """
    text_lower = text.lower().strip()
    words = set(re.findall(r'\w+', text_lower))

    greetings = {'hi','hello','hey','yo','oye','sup','namaste','kem','kemcho'}
    farewells = {'bye','goodnight','night','later','cya','tata','alvida'}
    q_words   = {'what','why','how','when','where','who','which',
                 'kya','kyu','kab','kaise','kidhar','kaun','konsa'}

    if words & greetings:
        return 'greeting'
    if words & farewells:
        return 'farewell'
    if '?' in text or (words & q_words):
        return 'question'
    return 'statement'


# ─────────────────────────────────────────────────────────
# 3. MARKOV CHAIN (style mimicry ONLY — not meaning)
# ─────────────────────────────────────────────────────────

class MarkovStyler:
    """Builds per-author Markov chain for *style transfer* only."""

    def __init__(self, df):
        self.chains = {}
        for author in df['Author'].unique():
            msgs = df[df['Author'] == author]['Message'].dropna().tolist()
            chain = defaultdict(list)
            for msg in msgs:
                tokens = msg.split()
                for i in range(len(tokens) - 1):
                    chain[tokens[i]].append(tokens[i + 1])
            self.chains[author] = chain

    def stylize(self, base_reply, author, max_extra=6):
        """
        Take a meaningful base_reply and extend / tweak it
        using the author's Markov chain so it *sounds* like them.
        """
        chain = self.chains.get(author, {})
        if not chain:
            return base_reply

        tokens = base_reply.split()
        if not tokens:
            return base_reply

        # Try to continue from the last word using author's chain
        last = tokens[-1]
        added = 0
        while last in chain and added < max_extra:
            nxt = random.choice(chain[last])
            # Avoid loops
            if nxt in tokens[-3:]:
                break
            tokens.append(nxt)
            last = nxt
            added += 1
            # Natural stop at sentence-ending punctuation
            if nxt[-1] in '.!?':
                break

        return ' '.join(tokens)


# ─────────────────────────────────────────────────────────
# 4. MAIN STYLE GENERATOR
# ─────────────────────────────────────────────────────────

class StyleGenerator:
    def __init__(self, author_profiles, df):
        self.author_profiles = author_profiles
        self.df = df.reset_index(drop=True)
        self.markov = MarkovStyler(df)

        # ---- build TF-IDF retrieval index per author ----
        self.author_memory = {}
        for author in author_profiles['Author'].unique():
            indices = self.df[self.df['Author'] == author].index
            contexts, responses, ctx_moods, ctx_types = [], [], [], []

            for idx in indices:
                if idx > 0:
                    prev_author = self.df.loc[idx - 1, 'Author']
                    prev_msg = str(self.df.loc[idx - 1, 'Message']).strip()
                    resp = str(self.df.loc[idx, 'Message']).strip()
                    if prev_author != author and len(prev_msg) > 1:
                        contexts.append(prev_msg)
                        responses.append(resp)
                        ctx_moods.append(detect_mood(prev_msg))
                        ctx_types.append(classify_message_type(prev_msg))

            if contexts:
                try:
                    vec = TfidfVectorizer()
                    mat = vec.fit_transform(contexts)
                    self.author_memory[author] = {
                        'vec': vec, 'mat': mat,
                        'contexts': contexts,
                        'responses': responses,
                        'moods': ctx_moods,
                        'types': ctx_types,
                    }
                except ValueError:
                    pass

    # ─── helpers ──────────────────────────────────────────
    @staticmethod
    def _is_valid(r):
        r = r.strip()
        if len(r) < 2:
            return False
        if all(c in '.…·-_ ' for c in r):
            return False
        if r.startswith('http'):
            return False
        return True

    # ─── main entry point ────────────────────────────────
    def generate_reply(self, user_input, target_author, chat_history=None):
        """
        Full pipeline:
          user_input → mood + type → context enrichment
          → TF-IDF retrieval (mood-boosted + type-boosted)
          → pick best *meaning* reply
          → Markov style pass
          → return
        """
        if target_author not in self.author_memory:
            return "Not enough chat data for this person yet."

        mem = self.author_memory[target_author]

        # ── Step 1: Detect mood & message type ───────────
        mood = detect_mood(user_input)
        msg_type = classify_message_type(user_input)

        # ── Step 2: Build context-enriched query ─────────
        parts = [user_input]
        if chat_history:
            recent = [m['content'] for m in chat_history[-4:]]
            parts = recent[-3:] + parts           # last 3 turns + current
        enriched = ' '.join(parts)

        # ── Step 3: TF-IDF similarity ────────────────────
        try:
            inp_vec = mem['vec'].transform([enriched])
            sims = cosine_similarity(inp_vec, mem['mat']).flatten()
        except Exception:
            sims = [0.0] * len(mem['responses'])

        # ── Step 4: Score = TF-IDF + mood bonus + type bonus ──
        scores = []
        for i, sim in enumerate(sims):
            if not self._is_valid(mem['responses'][i]):
                scores.append(-1.0)
                continue

            bonus = 0.0
            # Mood alignment
            if mem['moods'][i] == mood and mood != 'neutral':
                bonus += 0.35
            # Message-type alignment
            if mem['types'][i] == msg_type:
                bonus += 0.20

            scores.append(sim + bonus)

        # ── Step 5: Pick the best scoring reply ──────────
        best_idx = max(range(len(scores)), key=lambda i: scores[i])

        if scores[best_idx] > 0.05:
            base_reply = mem['responses'][best_idx]
        else:
            # Fallback – pick a valid short reply matching mood if possible
            mood_pool = [
                mem['responses'][i]
                for i in range(len(mem['responses']))
                if self._is_valid(mem['responses'][i])
                   and mem['moods'][i] == mood
                   and len(mem['responses'][i].split()) <= 10
            ]
            if mood_pool:
                base_reply = random.choice(mood_pool)
            else:
                valid = [r for r in mem['responses'] if self._is_valid(r)]
                base_reply = random.choice(valid) if valid else "Hmm"

        # ── Step 6: Markov style pass ────────────────────
        styled = self.markov.stylize(base_reply, target_author, max_extra=4)

        return styled, mood, msg_type
