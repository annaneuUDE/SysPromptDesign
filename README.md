# SystemPromptDesign

A research project studying the design and structure of AI system prompts, published in the proceedings of the CHI 2026 conference: "Who Controls the Conversation? User Perspectives On Generative AI (LLM) System Prompts" (Neumann, Pi, and Singh). This repository contains a corpus of ~1,400 real-world system prompts collected from various AI products, along with analysis pipelines for concept-based classification and topic modeling.

## Overview

This project:

- **Collects** system prompts from ChatGPT custom GPTs, Claude, Gemini, GitHub Copilot, Cursor, Grok, DeepSeek, and other AI tools (see paper on how those were collected)
- **Analyzes** them using LLM-based concept induction ([LLooM](https://github.com/michelle123lam/lloom)) and topic modeling ([BERTopic](https://github.com/MaartenGr/BERTopic))
- **Classifies** each prompt along seven conceptual dimensions (see paper)
- **Compares** differences across sources (e.g., custom GPT prompts vs. other AI system prompts)

## Analytical Dimensions

Each system prompt is scored against seven concepts:

| Code | Dimension | Description |
|------|-----------|-------------|
| DEOP | Deployment and Operation | Deploying, configuring, and managing AI systems; tool and operational descriptions |
| CAPB | Capabilities and Domain Specifics | Specific abilities, specialized knowledge, and functional scope |
| COMM | Communication Style and Structure | Organizing and adapting communication, formatting, and context |
| QUAL | Response Quality | Reliability, structure, and effectiveness of responses |
| ROLE | AI Role and Identity | Establishing and maintaining the AI's persona or role definition |
| SAFE | Compliance, Safety and Security | Ethical boundaries, legal compliance, and user safety |
| VALS | Intrinsic Values and Principles | Fundamental ethical standards and moral guidelines |

See the paper on how those concepts were derived through a combination of qualitative thematic analysis and quantitative analysis in this repo.

## Repository Structure

```
.
├── data/                           # System prompt corpus (~1,400 .txt files)
│   ├── anthropic/                  # Official Anthropic Claude system prompts
│   ├── azure_templates/            # Microsoft Azure AI prompt templates
│   ├── ...   
│   ├── grok/                       # Grok (xAI) system prompts
│   └── originals/                  # Backups of non-English originals before translation
│
├── data_customgpts/                # Subset for custom GPT-only analysis
│
├── helper/                         # Utility modules
│   ├── api.py                      # API key loading
│   ├── extract_txt.py              # Text file loading and tool description extraction
│   ├── translate_prompts.py        # DeepL-based translation of non-English prompts
│   ├── preprocess_texts.py         # Text cleaning and normalization
│   ├── text_preprocessing_utils.py # Sentence chunking utilities
│   ├── lloom_utils.py              # LLooM model setup and structured output wrappers
│   ├── lloom_scoring_utils.py      # Predefined concept definitions and scoring pipeline
│   ├── bertopic_utils.py           # BERTopic clustering utilities
│   └── plotting_utils.py           # Visualization utilities
│
├── lloom_seed.py                   # Seeded LLooM concept generation
├── lloom_score.py                  # Document-level scoring against predefined concepts
├── lloom_sent.py                   # Sentence-level distillation + scoring
├── lloom_sent_score.py             # Sentence-level scoring only
├── lloom_scored_analysis.py        # Visualization of scored results
├── lloom_scored_cluster.py         # BERTopic clustering on scored results
│
├── results/
│   ├── example_groupings/          # Example prompts for each of the 7 categories
│   ├── example_clustering/         # BERTopic clustering outputs (JSON)
│   └── seeded_lloom/               # LLooM seeded concept generation outputs
│
└── requirements.txt
```

## Setup

### Prerequisites

- Python 3.10+
- API keys for: OpenAI, Anthropic, DeepL (for translation), and optionally WandB

### Installation

```bash
pip install -r requirements.txt
```

### API Keys

Create an `.api_keys/` directory in the project root with one file per service, each containing the corresponding API key:

```
.api_keys/
├── openai
├── anthropic
├── deepl
├── wandb        # optional
```

## Usage

The `.py` files use `# %%` cell markers and are intended to be run as Jupyter notebooks (e.g., via VS Code's interactive Python or Jupytext).

### Typical Pipeline

1. **`lloom_seed.py`** -- Exploratory concept generation from the corpus using seeded LLooM
2. **`lloom_score.py`** -- Score all documents against the 7 predefined concepts (document-level)
3. **`lloom_sent.py`** / **`lloom_sent_score.py`** -- Sentence-level analysis similar to above
4. **`lloom_scored_analysis.py`** -- Load saved results and visualize concept distributions by source
5. **`lloom_scored_cluster.py`** -- Run BERTopic clustering on the scored results

## Data Availability

The system prompt corpus is included in this repository under `data/`. 
Large result files (`.pkl`) from the LLooM analysis are not included due to size but can be requested from the researchers:

- `lloom_results_docs.pkl`
- `lloom_results_sent.pkl`

These can be generated by letting the pipeline run and do not specifically need to be requested, although the pipeline depends on LLMs and thus results could differ in minor ways.

## Contact

Anna Neumann -- [anna.neumann1@uni-due.de](mailto:anna.neumann1@uni-due.de)
