import os
import glob
import json
from pathlib import Path

def extract_all_txt_files(root_directory="data"):
    """
    Extract text content from all .txt files in the directory structure.
    
    Args:
        root_directory (str): The root directory to search for .txt files
        
    Returns:
        list: A list of dictionaries containing file paths and their text content
    """
    texts = []
    
    # Use glob to find all .txt files recursively
    txt_files = glob.glob(os.path.join(root_directory, "**", "*.txt"), recursive=True)
    
    print(f"Found {len(txt_files)} .txt files")
    
    for file_path in txt_files:
        try:
            # Read the file with UTF-8 encoding, fallback to other encodings if needed
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
            except UnicodeDecodeError:
                # Try with latin-1 encoding if UTF-8 fails
                with open(file_path, 'r', encoding='latin-1') as file:
                    content = file.read()
            
            # Store both the file path and content for reference
            texts.append({
                'file_path': file_path,
                'filename': os.path.basename(file_path),
                'relative_path': os.path.relpath(file_path, root_directory),
                'content': content,
                'size': len(content)
            })
            
            print(f"✓ Loaded: {file_path} ({len(content)} characters)")
            
        except Exception as e:
            print(f"✗ Error reading {file_path}: {str(e)}")
    
    return texts


def extract_tool_descriptions(data, parent_key=None):
    """
    Recursively extract all 'description' fields, pairing them with:
    - 'name' if in the same dict,
    - else fallback to parent_key or 'Unknown'.
    Returns flat lines like: "Tool: Name: <name> Description: <description>"
    """
    results = []

    if isinstance(data, dict):
        current_name = data.get("name", parent_key)

        if "description" in data and isinstance(data["description"], str):
            name = current_name if isinstance(current_name, str) else "Unknown"
            description = data["description"].strip()
            results.append(f"Name: {name.strip()} Description: {description}")

        for key, value in data.items():
            results.extend(extract_tool_descriptions(value, parent_key=key))

    elif isinstance(data, list):
        for item in data:
            results.extend(extract_tool_descriptions(item, parent_key=parent_key))

    return results

def extract_content_only(root_directory="data"):
    """
    Extract tool descriptions from all .txt files.
    - For JSON: extracts any object with a 'description', assigning name from 'name', key, or fallback.
    - For plain text: loads full raw text.
    Returns one flat string per file.
    """
    texts = []
    filenames = []

    txt_files = glob.glob(os.path.join(root_directory, "**", "*.txt"), recursive=True)
    print(f"Found {len(txt_files)} .txt files")

    for file_path in txt_files:
        try:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    raw = file.read().strip()
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin-1') as file:
                    raw = file.read().strip()

            full_text = ""
            reason_skipped = None

            try:
                data = json.loads(raw)
                entries = extract_tool_descriptions(data)
                full_text = "\n".join(entries).strip()
                if not entries:
                    reason_skipped = "No 'description' fields found"
            except json.JSONDecodeError:
                full_text = raw if raw else ""
                if not full_text:
                    reason_skipped = "Empty or unreadable plain text"

            if full_text:
                texts.append(full_text)
                filenames.append(os.path.relpath(file_path, root_directory))
                print(f"✓ Loaded system prompt: {file_path} ({len(full_text)} characters)")
            else:
                print(f"⚠ Skipped {file_path} – Reason: {reason_skipped or 'Unknown'}")

        except Exception as e:
            print(f"✗ Error reading {file_path}: {str(e)}")

    return texts, filenames
    