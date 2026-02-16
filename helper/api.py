from pathlib import Path
import os

def setup_api_keys(api_key_dir=None):
    """Set up API keys from the provided directory. If no path provided, auto-detect SysPromptsDesign/.api_keys"""
    
    if api_key_dir is None:
        # Auto-detect the SysPromptsDesign directory
        current_dir = Path.cwd().resolve()
        # Look for SystemPromptDesign in the current path
        if 'SystemPromptDesign' in str(current_dir):
            # Find the SystemPromptDesign directory in the path
            path_parts = current_dir.parts
            try:
                sysprompts_idx = path_parts.index('SystemPromptDesign')
                sysprompts_path = Path(*path_parts[:sysprompts_idx + 1])
                api_key_dir = sysprompts_path / '.api_keys'
            except ValueError:
                raise FileNotFoundError("Could not find SystemPromptDesign directory in current path")
        else:
            # Try to find it by walking up the directory tree
            search_dir = current_dir
            while search_dir != search_dir.parent:  # Until we reach root
                if search_dir.name == 'SystemPromptDesign':
                    api_key_dir = search_dir / '.api_keys'
                    break
                search_dir = search_dir.parent
            
            if api_key_dir is None:
                raise FileNotFoundError("Could not find SystemPromptDesign directory. Please provide explicit path.")
    else:
        api_key_dir = Path(api_key_dir)
    
    if not api_key_dir.exists():
        raise FileNotFoundError(f"API keys directory not found at: {api_key_dir}")
    
    print(f"Loading API keys from: {api_key_dir}")
    
    provider_to_key_name = [
        ("openai", "OPENAI_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("wandb", "WANDB_API_KEY"),
        ("microsoft", "MICROSOFT_API_KEY"),
        ("deepl", "DEEPL_API_KEY")
    ]
    
    for provider, key_name in provider_to_key_name:
        key_path = api_key_dir / provider
        if key_path.exists():
            with open(key_path) as f:
                os.environ[key_name] = f.read().strip()
                print(f"Loaded API key for {provider}")