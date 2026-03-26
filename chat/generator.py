"""
Style-Mimicking Chat Generator — v8
LLM (Groq/Grok/Gemini) + ML Fingerprint

Flow:
  1. Detect mood/type
  2. Use LLM (Groq, Grok, or Gemini) to generate a plain CONTEXTUAL reply.
  3. Apply ML Fingerprint (style transfer) to sound like the author.
"""

import re
import random
import string
from collections import Counter, defaultdict

import nltk
nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import emoji as emoji_lib

_sia = SentimentIntensityAnalyzer()

# ── Mood & Type Detection ──────────────────────────────────────────────────────
HINGLISH_MOOD = {
    'angry':   ['idiot','stupid','pagal','shutup','hate','wtf','bakwas','fool','mad'],
    'happy':   ['nice','great','awesome','amazing','love','haha','lol','lmao','mast',
                'badhiya','sahi','cool','best','zabardast','thanks','thank','wow'],
    'sad':     ['sad','bad','worst','cry','miss','alone','bura','sorry','hurt'],
    'confused':['confused','idk','dunno','kya matlab','huh','samjha nahi','hein'],
    'excited': ['yay','omg','woah','lit','fire','party','finally','excited'],
}

def detect_mood(text):
    text_lower = text.lower()
    words = set(re.findall(r'\w+', text_lower))
    kw_scores = {}
    for mood, keywords in HINGLISH_MOOD.items():
        hits = sum(1 for kw in keywords if kw in words or kw in text_lower)
        if hits: kw_scores[mood] = hits
    if kw_scores:
        best = max(kw_scores, key=kw_scores.get)
        if kw_scores[best] >= 1: return best
    compound = _sia.polarity_scores(text)['compound']
    if compound >= 0.3: return 'happy'
    elif compound <= -0.3: return 'angry'
    return 'neutral'

_GREETING_WORDS = {'hi','hello','hey','yo','sup','namaste','hola','hii','hiii','heyyy','heyy'}
_FAREWELL_WORDS = {'bye','goodnight','night','cya','tata','tc','gn','byee','byeee'}
_QWORDS = {'what','why','how','when','where','who','which','kya','kyu','kab','kaise','kaun'}

def classify_message_type(text):
    words = set(re.findall(r'\w+', text.lower().strip()))
    if words & _GREETING_WORDS: return 'greeting'
    if words & _FAREWELL_WORDS: return 'farewell'
    if '?' in text or (words & _QWORDS and len(words) > 1): return 'question'
    if words & {'please','plz','pls','bhej','send','share','de','dena','help'}: return 'request'
    return 'statement'

# ── Markov Fallback ────────────────────────────────────────────────────────────
class MarkovGenerator:
    def __init__(self, messages, order=2):
        self.order = order
        self.chain = defaultdict(list)
        self.starters = []
        for msg in messages:
            tokens = re.findall(r'\S+', msg)
            if len(tokens) < 2: continue
            self.starters.append(tokens[0])
            for i in range(len(tokens) - order):
                key = tuple(tokens[i:i + order])
                self.chain[key].append(tokens[i + order])

    def generate(self, seed_words=None, min_words=2, max_words=10):
        if not self.chain: return None
        all_keys = list(self.chain.keys())
        start_key = None
        if seed_words:
            for word in seed_words:
                for key in all_keys:
                    if word.lower() in [k.lower() for k in key]:
                        start_key = key; break
                if start_key: break
        if start_key is None:
            if self.starters:
                starter = random.choice(self.starters)
                matching = [k for k in all_keys if k[0].lower() == starter.lower()]
                start_key = random.choice(matching) if matching else random.choice(all_keys)
            else:
                start_key = random.choice(all_keys)
        tokens = list(start_key)
        for _ in range(max_words - self.order):
            key = tuple(tokens[-self.order:])
            if key not in self.chain: break
            next_tok = random.choice(self.chain[key])
            tokens.append(next_tok)
            if len(tokens) >= min_words and tokens[-1][-1] in '.!?': break
        return ' '.join(tokens) if len(tokens) >= min_words else None

# ── ML Style Profile ───────────────────────────────────────────────────────────
class AuthorProfile:
    def __init__(self, author, df):
        msgs = df[df['Author'] == author]['Message'].dropna().tolist()
        msgs = [m for m in msgs if not m.startswith('http') and '<Media omitted>' not in m and len(m.strip()) > 1]
        self.author = author
        self.messages = msgs
        self.total = len(msgs)

        if not msgs:
            self._defaults(); return

        convo_msgs = [m for m in msgs if len(m.split()) <= 12]
        self.markov = MarkovGenerator(convo_msgs if convo_msgs else msgs, order=2)

        all_emojis = []
        for m in msgs: all_emojis.extend(c for c in m if c in emoji_lib.EMOJI_DATA)
        self.fav_emojis = [e for e, _ in Counter(all_emojis).most_common(5)]
        self.emoji_rate = len(all_emojis) / max(len(msgs), 1)

        endings = [m.strip()[-1] for m in msgs if m.strip() and m.strip()[-1] in string.punctuation]
        self.fav_punctuation = Counter(endings).most_common(1)[0][0] if endings else ''
        multi = []
        for m in msgs: multi.extend(re.findall(r'[!?\.]{2,}', m))
        self.multi_punct = [p for p, _ in Counter(multi).most_common(3)]

        all_chars = ''.join(msgs)
        upper = sum(1 for c in all_chars if c.isupper())
        alpha = sum(1 for c in all_chars if c.isalpha()) or 1
        cr = upper / alpha
        self.caps_style = 'upper' if cr > 0.4 else ('mixed' if cr > 0.15 else 'lower')

        all_words = []
        for m in msgs: all_words.extend(w.lower() for w in re.findall(r'\w+', m))
        self.vocab = Counter(all_words)
        fillers = {'like','basically','bro','yaar','matlab','toh','na','bhai','dude','hmm','acha','arey','ok','bas'}
        self.filler_words = [w for w in fillers if self.vocab.get(w, 0) >= 2]

        hinglish_words = {'hai','hain','nahi','kya','toh','bhi','acha','yaar','matlab','phir','abhi','bas','haan','bhai'}
        self.hinglish_ratio = sum(self.vocab.get(w, 0) for w in hinglish_words) / max(sum(self.vocab.values()), 1)
        self.avg_len = sum(len(m.split()) for m in msgs) / len(msgs)

        self.greeting_responses = [m for m in msgs if len(m.split()) <= 4 and set(re.findall(r'\w+', m.lower())) & _GREETING_WORDS][:15]
        self.frequent_phrases = [m for m, c in Counter(msgs).most_common(50) if 1 <= len(m.split()) <= 4 and c >= 2]

    def _defaults(self):
        self.markov = None; self.fav_emojis = []; self.emoji_rate = 0
        self.fav_punctuation = ''; self.multi_punct = []; self.caps_style = 'lower'
        self.vocab = Counter(); self.filler_words = []; self.avg_len = 5
        self.hinglish_ratio = 0; self.frequent_phrases = []; self.greeting_responses = []

    def style_guide(self):
        parts = []
        if self.hinglish_ratio > 0.12: parts.append(f"Hinglish mix ({self.hinglish_ratio:.0%})")
        else: parts.append("English")
        if self.caps_style == 'lower': parts.append("NO CAPITALS (all lowercase)")
        parts.append(f"Short replies ({int(self.avg_len)} words avg)")
        if self.multi_punct: parts.append(f"uses '{self.multi_punct[0]}'")
        if self.filler_words: parts.append(f"uses {', '.join(self.filler_words[:4])}")
        return ', '.join(parts)

    def apply_fingerprint(self, text):
        s = text.strip()
        if not s: return s
        if self.caps_style == 'lower': s = s.lower()
        if s and s[-1] not in string.punctuation:
            if self.multi_punct: s += random.choice(self.multi_punct)
            elif self.fav_punctuation: s += self.fav_punctuation
        if self.filler_words and random.random() < 0.12:
            filler = random.choice(self.filler_words)
            s = s.rstrip(string.punctuation) + ' ' + filler
        if self.fav_emojis and random.random() < min(self.emoji_rate, 0.35):
            s += ' ' + random.choice(self.fav_emojis)
        return s

# ── Generator with GROQ + GROK + GEMINI support ───────────────────────────────
class StyleGenerator:
    def __init__(self, profiles, df):
        self.profiles = {a: AuthorProfile(a, df) for a in df['Author'].unique()}
        self.llm_client = None
        self.provider = None # 'groq', 'grok', 'gemini'
        self.model_name = None

    def set_api_key(self, api_key, provider='groq'):
        """Configure LLM provider."""
        self.provider = provider
        if provider == 'groq':
            try:
                from openai import OpenAI
                self.llm_client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
                # Try Groq models from user's list
                for mname in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]:
                    try:
                        self.llm_client.chat.completions.create(model=mname, messages=[{"role":"user","content":"hi"}], max_tokens=2)
                        self.model_name = mname
                        return True, mname
                    except: continue
                return False, "No common Groq models found."
            except Exception as e: return False, str(e)
            
        elif provider == 'grok':
            try:
                from openai import OpenAI
                self.llm_client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
                for mname in ["grok-2", "grok-beta", "grok-latest"]:
                    try:
                        self.llm_client.chat.completions.create(model=mname, messages=[{"role":"user","content":"hi"}], max_tokens=2)
                        self.model_name = mname; return True, mname
                    except: continue
                return False, "No Grok models found."
            except Exception as e: return False, str(e)
            
        else: # Gemini
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                for mname in ['gemini-1.5-flash', 'gemini-1.5-pro']:
                    try:
                        m = genai.GenerativeModel(mname)
                        m.generate_content('hi')
                        self.llm_client = m; self.model_name = mname; return True, mname
                    except: continue
                return False, "No Gemini models found."
            except Exception as e: return False, str(e)

    def _llm_generate(self, user_input, author, profile, chat_history=None):
        if not self.llm_client: return None
        guide = profile.style_guide()
        context = ""
        if chat_history:
            context = "\nRecent chat history:\n" + "\n".join([f"{'User' if m['role']=='user' else author}: {m['content']}" for m in chat_history[-4:]])

        prompt = f"Imagine you are {author} on WhatsApp. Writing style: {guide}. {context}\nUser: {user_input}\nReply naturally as {author}:"

        if self.provider in ('groq', 'grok'):
            try:
                res = self.llm_client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role":"system","content":"You are a casual friend on WhatsApp. Short, realistic replies only. No formal talk."},
                              {"role":"user","content":prompt}],
                    temperature=0.85, max_tokens=80
                )
                return res.choices[0].message.content.strip()
            except: return None
        else: # Gemini
            try:
                res = self.llm_client.generate_content(prompt)
                return res.text.strip()
            except: return None

    def generate_reply(self, user_input, target_author, chat_history=None):
        profile = self.profiles.get(target_author)
        if not profile: return "Unknown author", "neutral", "statement"
        
        msg_type = classify_message_type(user_input)
        if msg_type == 'greeting' and profile.greeting_responses:
            return profile.apply_fingerprint(random.choice(profile.greeting_responses)), "neutral", "greeting"

        reply = self._llm_generate(user_input, target_author, profile, chat_history)
        if reply:
            if ":" in reply[:20]: reply = reply.split(":", 1)[1].strip()
            return profile.apply_fingerprint(reply), detect_mood(user_input), msg_type

        if profile.markov:
            gen = profile.markov.generate(min_words=2)
            if gen: return profile.apply_fingerprint(gen), "neutral", msg_type
            
        return "Hmm", "neutral", msg_type
