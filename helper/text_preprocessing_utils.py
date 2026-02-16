"""
Enhanced text preprocessing utilities for structure-aware processing
"""

import re
import string
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.tag import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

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

# %%
def fix_whitespace_issues(text):
    """Fix whitespace and structural issues that commonly occur in system prompts"""
    if not text or not text.strip():
        return ""
    
    # First, handle literal \n sequences
    text = text.replace('\\n', '\n')
    
    # Fix missing space after periods before capital letters
    text = re.sub(r'\.([A-Z])', r'. \1', text)
    
    # Fix missing spaces between words (general pattern)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    
    # Fix common contractions that lost apostrophes
    contractions = {
        'dont': "don't", 'doesnt': "doesn't", 'cant': "can't", 'wont': "won't",
        'isnt': "isn't", 'arent': "aren't", 'wasnt': "wasn't", 'werent': "weren't",
        'hasnt': "hasn't", 'havent': "haven't", 'hadnt': "hadn't",
        'shouldnt': "shouldn't", 'wouldnt': "wouldn't", 'couldnt': "couldn't"
    }
    
    for wrong, right in contractions.items():
        text = re.sub(f'\\b{wrong}\\b', right, text, flags=re.IGNORECASE)
    
    # Fix possessive issues where apostrophes became spaces
    text = re.sub(r'([a-zA-Z])\s+s\s+', r"\1's ", text)
    text = re.sub(r'([a-zA-Z])\s+s\b', r"\1's", text)
    
    # Normalize whitespace but preserve line breaks
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
    text = re.sub(r'\n+', '\n', text)    # Multiple newlines to single newline
    
    return text.strip()

def clean_formatting_artifacts(text):
    """Remove formatting artifacts and noise that interfere with sentence detection"""
    # Fix smart quotes and apostrophes first
    text = re.sub(r'[""''`´]', '"', text)   # Smart quotes to regular quotes
    text = re.sub(r'[''`´]', "'", text)     # Smart apostrophes to regular apostrophes
    text = re.sub(r'"{2,}', '"', text)      # Remove multiple quotes
    
    # Remove code-like artifacts and formatting
    text = re.sub(r'[{}[\]<>]', ' ', text)  # Remove brackets and braces
    text = re.sub(r'[/\\|]', ' ', text)     # Remove slashes and pipes
    text = re.sub(r'[#$%&*+=~^`]', ' ', text)  # Remove special symbols
    text = re.sub(r'[@_]', ' ', text)       # Remove @ and underscore
    
    # Keep basic sentence punctuation and list markers
    text = re.sub(r'[^\w\s.!?:;,\-()\'"\n]', ' ', text)
    
    # Clean up multiple spaces and normalize
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    
    return text.strip()

def prepare_text_for_sentence_tokenizer(text):
    """Minimal preprocessing to help NLTK's sent_tokenize work correctly"""
    # First, clean up formatting noise
    text = clean_formatting_artifacts(text)
    
    # Apply whitespace fixes
    text = fix_whitespace_issues(text)
    
    # Handle line breaks - convert to sentences or spaces appropriately
    lines = text.split('\n')
    processed_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Handle bullet points/numbered lists - remove markers
        if re.match(r'^[-•]\s*', line):
            line = re.sub(r'^[-•]\s*', '', line)
        elif re.match(r'^\d+[.)]\s*', line):
            line = re.sub(r'^\d+[.)]\s*', '', line)
        
        processed_lines.append(line)
    
    # Join with spaces
    text = ' '.join(processed_lines)
    
    # Ensure there's a space after ALL sentence-ending punctuation before capital letters
    text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)
    
    # Clean up any artifacts from processing
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\.{2,}', '.', text)
    
    return text.strip()

# %%
def clean_text(text, 
               preserve_instruction_structure=True,
               min_sentence_words=3,
               json_safe_unicode=False,
               remove_unicode=False,
               **kwargs):
    """Structure-focused text cleaning that preserves whitespace and sentence boundaries"""
    if not text or not text.strip():
        return ""
    
    # Handle Unicode issues if requested
    if json_safe_unicode:
        # JSON-safe Unicode cleaning (preserves meaning, fixes structure)
        text = re.sub(r'\\u(?![0-9a-fA-F]{4})', '', text)
        text = re.sub(r'[\u2018\u2019\u201A\u201B]', "'", text)
        text = re.sub(r'[\u201C\u201D\u201E\u201F]', '"', text)
        text = re.sub(r'[\u2010-\u2015]', '-', text)
        text = re.sub(r'[\u2026]', '...', text)
        text = re.sub(r'[\u00A0\u1680\u180E\u2000-\u200B\u202F\u205F\u3000\uFEFF]', ' ', text)
        text = re.sub(r'[\x00-\x1F\x7F]', '', text)
        
    elif remove_unicode:
        # Aggressive Unicode removal
        text = re.sub(r'\\u[0-9a-fA-F]{4}', '', text)
        text = re.sub(r'[\u2000-\u206F\u2E00-\u2E7F]', '', text)
        text = re.sub(r'[\u00A0\u1680\u180E\u2000-\u200B\u202F\u205F\u3000\uFEFF]', ' ', text)
        text = re.sub(r'[\u2010-\u2015]', '-', text)
        text = re.sub(r'[\u2018\u2019\u201A\u201B]', "'", text)
        text = re.sub(r'[\u201C\u201D\u201E\u201F]', '"', text)
        text = re.sub(r'[\u2026]', '...', text)
        text = re.sub(r'[^\x00-\x7F]+', '', text)
    
    # Apply minimal cleaning to preserve structure
    text = prepare_text_for_sentence_tokenizer(text)
    
    # Only apply very conservative cleaning
    text = re.sub(r'[^\w\s\.\!\?\-\:\;\,\(\)\'\"\/]', ' ', text)
    
    # Final whitespace normalization
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# %%
def create_chunks(texts, filenames, gpt_labels, **cleaning_kwargs):
    """Create chunks that preserve text structure and fix whitespace issues"""
    chunks = []
    doc_ids = []
    chunk_id = 0
    mapping_ids = []
    chunk_labels = []
    
    for idx, doc in enumerate(texts):
        # Basic cleanup
        doc = doc.replace('\\n', '\n')
        
        # Apply structure-focused cleaning to the whole document first
        doc = clean_text(doc, **cleaning_kwargs)
        
        # Let NLTK do the sentence splitting
        sentences = sent_tokenize(doc)
        
        # Minimal cleanup per sentence
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence.split()) >= cleaning_kwargs.get('min_sentence_words', 3):
                # Ensure proper ending punctuation
                if sentence[-1] not in '.!?':
                    sentence += '.'
                chunks.append(sentence)
                doc_ids.append(chunk_id)
                mapping_ids.append({'chunk_id': chunk_id, 'original_doc_id': idx})
                chunk_labels.append(gpt_labels[idx])
                chunk_id += 1
    
    return chunks, doc_ids, mapping_ids, chunk_labels

def clean_all_texts(texts, **kwargs):
    """Structure-focused cleaning for multiple texts"""
    cleaned_texts = []
    
    for i, text in enumerate(texts):
        cleaned = clean_text(text, **kwargs)
        if cleaned:
            cleaned_texts.append(cleaned)
        else:
            print(f"Warning: Text {i} became empty after cleaning")
    
    return cleaned_texts
