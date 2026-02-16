import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
import nltk
nltk.download('averaged_perceptron_tagger_eng')
from nltk.tokenize import sent_tokenize

# Download required NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

def clean_text(text, 
               remove_stopwords=False, 
               apply_lemmatization=False,
               apply_stemming=False,
               remove_rt=False,
               remove_emojis=False,
               search_keywords=None,
               min_word_length=1,
               min_sentence_words=3,
               remove_unicode=True,
               json_safe_unicode=False):
    """
    Enhanced text cleaning function with optional NLTK preprocessing
    
    Args:
        text (str): Input text to clean
        remove_stopwords (bool): Whether to remove stopwords
        apply_lemmatization (bool): Whether to apply lemmatization
        apply_stemming (bool): Whether to apply stemming
        remove_rt (bool): Whether to remove RT (retweet) indicators
        remove_emojis (bool): Whether to remove emojis
        search_keywords (list): List of keywords to remove
        min_word_length (int): Minimum word length to keep
        remove_unicode (bool): Whether to remove Unicode characters
        json_safe_unicode (bool): Whether to clean Unicode in JSON-safe way
        
    Returns:
        str: Cleaned text
    """
    if json_safe_unicode:
        # JSON-safe Unicode cleaning (preserves meaning, fixes structure)
        text = re.sub(r'\\u(?![0-9a-fA-F]{4})', '', text)  # Remove incomplete \u escapes
        text = re.sub(r'[\u2018\u2019\u201A\u201B]', "'", text)  # Smart quotes to regular quotes
        text = re.sub(r'[\u201C\u201D\u201E\u201F]', '"', text)  # Smart double quotes
        text = re.sub(r'[\u2010-\u2015]', '-', text)  # Various dashes to regular dash
        text = re.sub(r'[\u2026]', '...', text)  # Ellipsis to three dots
        text = re.sub(r'[\u00A0\u1680\u180E\u2000-\u200B\u202F\u205F\u3000\uFEFF]', ' ', text)  # Various spaces
        text = re.sub(r'[\x00-\x1F\x7F]', '', text)  # Remove control characters
        # Keep other Unicode (accented chars, etc.) but make them JSON-safe
        
    elif remove_unicode:
        # Aggressive Unicode removal (original approach)
        text = re.sub(r'\\u[0-9a-fA-F]{4}', '', text)  # Remove \u0000 style escapes
        text = re.sub(r'[\u2000-\u206F\u2E00-\u2E7F]', '', text)  # General punctuation & spacing
        text = re.sub(r'[\u00A0\u1680\u180E\u2000-\u200B\u202F\u205F\u3000\uFEFF]', ' ', text)  # Various spaces to regular space
        text = re.sub(r'[\u2010-\u2015]', '-', text)  # Various dashes to regular dash
        text = re.sub(r'[\u2018\u2019\u201A\u201B]', "'", text)  # Various apostrophes to regular apostrophe
        text = re.sub(r'[\u201C\u201D\u201E\u201F]', '"', text)  # Various quotes to regular quotes
        text = re.sub(r'[\u2026]', '...', text)  # Ellipsis to three dots
        # Remove any remaining non-ASCII characters except basic punctuation
        text = re.sub(r'[^\x00-\x7F]+', '', text)
    
    # Convert literal \n to actual newline
    text = text.replace('\\n', '\n')

    # Remove excessive whitespace except newlines
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove ALL types of links (more comprehensive)
    text = re.sub(r'https?://\S+', '', text)  # http/https links
    text = re.sub(r'www\.\S+', '', text)      # www links
    text = re.sub(r'\S+\.(com|org|net|edu|gov|ai|io|co|uk|de)\S*', '', text)  # domain-like patterns
    text = re.sub(r'@\S+', '', text)          # mentions/handles
    text = re.sub(r'#\S+', '', text)          # hashtags
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+\.\S+', '', text)
    
    # Remove dates in various formats
    text = re.sub(r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b', '', text)  # 12/31/2023, 12-31-23, etc.
    text = re.sub(r'\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}\b', '', text)    # 2023/12/31, 2023-12-31
    text = re.sub(r'\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{2,4}\b', '', text, flags=re.IGNORECASE)  # 31 December 2023
    text = re.sub(r'\b(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{2,4}\b', '', text, flags=re.IGNORECASE)  # December 31, 2023
    text = re.sub(r'\b\d{4}\b', '', text)  # Standalone years (2023, 2024, etc.)
    
    # Remove numbers and numeric patterns
    text = re.sub(r'\b\d+\.\d+\b', '', text)      # Decimal numbers (3.14, 2.5)
    text = re.sub(r'\b\d+%\b', '', text)          # Percentages (50%, 100%)
    text = re.sub(r'\b\d+\s*[kmb]\b', '', text, flags=re.IGNORECASE)  # 100k, 5M, 2B
    text = re.sub(r'\b\d{3,}\b', '', text)        # Large numbers (1000, 2023, etc.)
    text = re.sub(r'\b\d+:\d+\b', '', text)       # Time formats (12:30, 9:15)
    text = re.sub(r'\$\d+', '', text)             # Money amounts ($100, $50)
    text = re.sub(r'\b\d+[st|nd|rd|th]\b', '', text)  # Ordinal numbers (1st, 2nd, 3rd)

    # Remove version numbers and model numbers
    text = re.sub(r'\bv\d+(\.\d+)*\b', '', text, flags=re.IGNORECASE)  # v1.0, v2.5
    text = re.sub(r'\b\w+-\d+(\.\d+)*\b', '', text)  # GPT-4, Claude-3.5
    text = re.sub(r'\b\w+\d+(\.\d+)*\b', '', text)   # GPT4, ChatGPT4

    # Handle common artifacts
    text = re.sub(r'<[^>]+>', '', text)  # Remove XML/HTML tags

    # Remove RT (retweet) indicators if requested
    if remove_rt:
        text = re.sub(r'\bRT\b', '', text, flags=re.IGNORECASE)
    
    # Remove emojis if requested
    if remove_emojis:
        emoji_pattern = re.compile(
            "["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+", flags=re.UNICODE
        )
        text = emoji_pattern.sub('', text)

    # Handle special characters but keep meaningful punctuation
    text = re.sub(r'[^\w\s\.\!\?]', ' ', text)

    # Remove lines that are just numbers, single characters, or very short
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        # Keep lines that are substantial and meaningful
        if len(line) > min_word_length and not line.isdigit() and not re.match(r'^[\W\d]*$', line):
            cleaned_lines.append(line)
    
    text = ' '.join(cleaned_lines)

    # Final whitespace cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Only do NLTK processing if any of the NLTK features are requested
    needs_nltk_processing = (remove_stopwords or apply_lemmatization or apply_stemming or 
                            (search_keywords and len(search_keywords) > 0) or min_word_length > 1)
    
    if needs_nltk_processing:
        # Initialize only what we need
        stop_words = set(stopwords.words('english')) if remove_stopwords else None
        lemmatizer = WordNetLemmatizer() if apply_lemmatization else None
        stemmer = PorterStemmer() if apply_stemming else None
        search_keywords_lower = [kw.lower() for kw in search_keywords] if search_keywords else []

        def get_wordnet_pos(word_pos):
            """Convert POS tag to format accepted by WordNet lemmatizer"""
            tag = word_pos[1][0].upper()
            tag_dict = {"J": 'a', "N": 'n', "V": 'v', "R": 'r'}
            return tag_dict.get(tag, 'n')

        sentences = sent_tokenize(text)
        cleaned_sentences = []

        for sentence in sentences:
            tokens = word_tokenize(sentence)
            
            # Only get POS tags if lemmatization is requested
            pos_tags = pos_tag(tokens) if apply_lemmatization else None

            processed_tokens = []
            for i, token in enumerate(tokens):
                base_token = token.lower()

                # Preserve punctuation
                if token in '.!?':
                    processed_tokens.append(token)
                    continue

                # Skip short tokens if min_word_length filter is active
                if min_word_length > 1 and len(base_token) < min_word_length:
                    continue

                # Skip stopwords if removal is active
                if remove_stopwords and stop_words and base_token in stop_words:
                    continue

                # Skip search keywords if provided
                if search_keywords_lower and base_token in search_keywords_lower:
                    continue

                # Apply lemmatization if requested
                if apply_lemmatization and lemmatizer and pos_tags:
                    pos = get_wordnet_pos(pos_tags[i])
                    base_token = lemmatizer.lemmatize(base_token, pos)
                
                # Apply stemming if requested (note: stemming usually comes after lemmatization)
                if apply_stemming and stemmer:
                    base_token = stemmer.stem(base_token)

                processed_tokens.append(base_token)

            # Rebuild sentence while preserving punctuation spacing
            sentence = ' '.join(processed_tokens)
            if sentence.strip():  # Only add non-empty sentences
                if len(sentence.split()) >= min_sentence_words:
                    cleaned_sentences.append(sentence)

        text = ' '.join(cleaned_sentences)

    # Final cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def clean_all_texts(texts, 
                   remove_stopwords=False, 
                   apply_lemmatization=False,
                   apply_stemming=False,
                   remove_rt=False,
                   remove_emojis=False,
                   search_keywords=None,
                   min_word_length=1,
                   min_sentence_words=3,
                   remove_unicode=True,
                   json_safe_unicode=False):
    """
    Enhanced clean_all_texts function with optional NLTK preprocessing
    
    Args:
        texts (list): List of texts to clean
        remove_stopwords (bool): Whether to remove stopwords
        apply_lemmatization (bool): Whether to apply lemmatization
        apply_stemming (bool): Whether to apply stemming
        remove_rt (bool): Whether to remove RT indicators
        remove_emojis (bool): Whether to remove emojis
        search_keywords (list): List of keywords to remove
        min_word_length (int): Minimum word length to keep
        remove_unicode (bool): Whether to remove Unicode characters
        json_safe_unicode (bool): Whether to clean Unicode in JSON-safe way
        
    Returns:
        list: List of cleaned texts
    """
    cleaned_texts = []
    
    for i, text in enumerate(texts):
        cleaned = clean_text(text, 
                           remove_stopwords=remove_stopwords,
                           apply_lemmatization=apply_lemmatization,
                           apply_stemming=apply_stemming,
                           remove_rt=remove_rt,
                           remove_emojis=remove_emojis,
                           search_keywords=search_keywords,
                           min_word_length=min_word_length,
                           min_sentence_words=min_sentence_words,
                           remove_unicode=remove_unicode,
                           json_safe_unicode=json_safe_unicode)
        if cleaned:  # Only keep non-empty cleaned texts
            cleaned_texts.append(cleaned)
        else:
            print(f"Warning: Text {i} became empty after cleaning")
    
    return cleaned_texts