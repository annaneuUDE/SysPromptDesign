from googletrans import Translator
import asyncio
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException 
import pandas as pd
import os
from deep_translator import GoogleTranslator, MicrosoftTranslator
import deepl

import deepl
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException 
import pandas as pd
import os

def translate_non_english_texts(texts, filenames, save_originals_path=None, data_path=None, deepl_api_key=None):
    """
    Translate non-English texts using DeepL API
    """
    
    if not deepl_api_key:
        raise ValueError("DeepL API key is required. Get one from https://www.deepl.com/pro-api")
    
    # Initialize DeepL translator
    translator = deepl.Translator(deepl_api_key)
    
    translated_texts = []
    final_filenames = []
    translation_log = []
    
    # Create folder for non-English originals if specified
    if save_originals_path:
        os.makedirs(save_originals_path, exist_ok=True)
    
    # Map language codes to DeepL supported codes
    lang_mapping = {
        'zh': 'ZH',      # Chinese (simplified)
        'zh-cn': 'ZH',   # Chinese (simplified)  
        'zh-tw': 'ZH',   # Chinese (traditional) - DeepL handles both
        'ko': 'KO',      # Korean
        'ja': 'JA',      # Japanese
        'de': 'DE',      # German
        'fr': 'FR',      # French
        'es': 'ES',      # Spanish
        'it': 'IT',      # Italian
        'pt': 'PT',      # Portuguese
        'ru': 'RU',      # Russian
        'pl': 'PL',      # Polish
        'nl': 'NL',      # Dutch
    }
    
    for text, filename in zip(texts, filenames):
        # Skip files already in 'originals' folder
        if 'originals' in filename.lower():
            print(f"Skipping file from originals folder: {filename}")
            continue

        try:
            # Detect language
            detected_lang = detect(text)
            
            if detected_lang == 'en':
                # Keep English texts as-is
                translated_texts.append(text)
                final_filenames.append(filename)
                
            else:
                print(f"Translating {filename} from {detected_lang} to English...")
                
                # Save original if path provided
                if save_originals_path:
                    original_path = os.path.join(save_originals_path, f"original_{detected_lang}_{os.path.basename(filename)}")
                    os.makedirs(os.path.dirname(original_path), exist_ok=True)
                    with open(original_path, 'w', encoding='utf-8') as f:
                        f.write(text)
                
                # Map to DeepL language code
                deepl_source_lang = lang_mapping.get(detected_lang)
                
                if deepl_source_lang:
                    try:
                        # Translate using DeepL
                        if len(text) > 50000:  # DeepL has character limits
                            # Split into chunks for very long texts
                            chunks = [text[i:i+40000] for i in range(0, len(text), 40000)]
                            translated_chunks = []
                            
                            for chunk in chunks:
                                result = translator.translate_text(
                                    chunk, 
                                    source_lang=deepl_source_lang,
                                    target_lang='EN-US'  # DeepL uses EN-US for English
                                )
                                translated_chunks.append(result.text)
                            
                            translated_text = ' '.join(translated_chunks)
                        else:
                            result = translator.translate_text(
                                text, 
                                source_lang=deepl_source_lang,
                                target_lang='EN-US'
                            )
                            translated_text = result.text
                        
                        translation_service = 'deepl'
                        translation_successful = True
                        
                    except deepl.DeepLException as e:
                        print(f"  DeepL translation failed: {e}")
                        translated_text = text
                        translation_service = 'failed'
                        translation_successful = False
                        
                else:
                    print(f"  Language {detected_lang} not supported by DeepL, keeping original")
                    translated_text = text
                    translation_service = 'unsupported'
                    translation_successful = False
                
                # Verify translation if successful
                if translation_successful:
                    try:
                        result_lang = detect(translated_text)
                        if result_lang != 'en':
                            print(f"  Warning: Translation result detected as {result_lang}, not English")
                            translation_successful = False
                    except:
                        pass  # If we can't verify, assume it worked
                
                # Overwrite original file if translation successful
                if translation_successful and data_path:
                    original_file_path = os.path.join(data_path, filename)
                    with open(original_file_path, 'w', encoding='utf-8') as f:
                        f.write(translated_text)
                    print(f"  Successfully translated and overwritten {filename}")
                
                # Add to analysis dataset
                translated_texts.append(translated_text)
                final_filenames.append(filename)
                
                # Log the translation
                translation_log.append({
                    'original_filename': filename,
                    'final_filename': filename,
                    'original_language': detected_lang,
                    'deepl_source_lang': deepl_source_lang,
                    'translation_service': translation_service,
                    'translation_successful': translation_successful,
                    'original_length': len(text),
                    'translated_length': len(translated_text),
                    'original_saved_as': f"original_{detected_lang}_{os.path.basename(filename)}"
                })
                
        except (LangDetectException, Exception) as e:
            print(f"Language detection failed for {filename}, treating as English: {e}")
            translated_texts.append(text)
            final_filenames.append(filename)
    
    # Save translation log in originals folder
    if translation_log:
        log_df = pd.DataFrame(translation_log)
        if save_originals_path:
            log_path = os.path.join(save_originals_path, 'translation_log.csv')
        else:
            log_path = 'translation_log.csv'
        log_df.to_csv(log_path, index=False)
        
        successful = sum(1 for log in translation_log if log['translation_successful'])
        print(f"\nTranslation complete: {successful}/{len(translation_log)} files successfully translated")
        print(f"Languages detected: {log_df['original_language'].unique()}")
        print(f"Translation log saved to: {log_path}")
        
        # Show usage info
        usage = translator.get_usage()
        print(f"DeepL API usage: {usage.character.count}/{usage.character.limit} characters used")
    else:
        print("\nNo non-English files detected")
    
    print(f"Dataset size: {len(translated_texts)} documents")
    
    return translated_texts, final_filenames, translation_log