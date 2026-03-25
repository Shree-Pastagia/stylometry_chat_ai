import re
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize

# Avoid downloading if already exists to keep it fast
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

def parse_whatsapp_chat(file_content):
    """
    Parses WhatsApp exported txt content and extracts Date, Time, Author, and Message.
    Supports formats like:
    [14/03/24, 10:15:30] Author: Message
    14/03/24, 10:15 AM - Author: Message
    28/11/2024, 5:36 pm - Author: Message
    """
    lines = file_content.split('\n')
    
    # We will try a few common patterns.
    # Pattern to match the start of a new message line (date and time)
    pattern_date_start = r'^\[?\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}[, ]+'
    # Pattern to extract Date, Time, Author, Message
    pattern_author_msg = r'^\[?(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})[, ]+([^\]\-]+)\]?[ \-]+([^:]+): (.+)'
    
    data = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        if re.match(pattern_date_start, line):
            # It's a new line starting with a date timestamp
            match = re.search(pattern_author_msg, line)
            if match:
                # We found a new message line
                author = match.group(3).strip()
                msg = match.group(4).strip()
                # Ignore Android system messages that don't represent real users
                if author and msg and not 'Messages to this group are now secured' in line and not 'created group' in line:
                    data.append({'Author': author, 'Message': msg})
            else:
                # It's a system message without an author (e.g. end-to-end encrypted notice)
                pass
        else:
            # Check if it's a multiline message continuing from the previous
            if len(data) > 0 and ' \u200e' not in line:
                data[-1]['Message'] += " " + line

    df = pd.DataFrame(data)
    
    if not df.empty:
        # Remove "<This message was edited>" suffix
        df['Message'] = df['Message'].str.replace('<This message was edited>', '', regex=False).str.strip()
        # Remove system messages like "omitted"
        df = df[~df['Message'].str.contains('<Media omitted>', na=False)]
        df = df[df['Message'] != '']
        
    return df

def clean_text(text):
    """
    Cleans the given text but keeps stylistic choices like emojis and punctuations.
    """
    return str(text).strip()

def tokenize_message(text):
    """
    Tokenizes text into words.
    """
    # Simple word tokenization
    return word_tokenize(text)
