# Docsearch-AG

A document search and question-answering system powered by Google's Gemini 2.0 Flash with a Chainlit-based chat interface. The system provides intelligent answers with precise citations from uploaded documents.

## Features

- 📄 **Document Upload & Processing**: Automatically uploads and processes Markdown files from the `data/` directory
- 🤖 **AI-Powered Q&A**: Uses Gemini 2.0 Flash Experimental model for intelligent responses
- 📚 **Smart Citations**: Each claim in the answer is cited with unique identifiers ([1], [2], [3], etc.)
- 🔍 **Source Snippets**: Click on citations to view the relevant text snippets from source documents in a side panel
- 💬 **Conversation History**: Maintains in-memory conversation history during the session
- 🔄 **Re-upload Capability**: Force re-upload documents with a single click if files are updated
- 🎨 **Interactive UI**: Built with Chainlit for a modern chat experience

## Architecture

### Core Components

- **`agent.py`**: Main agent logic that handles:
  - File upload to Gemini API
  - Chat session management with uploaded files as context
  - Structured JSON responses with citations
  - In-memory conversation history
  
- **`app.py`**: Chainlit application that provides:
  - Chat interface
  - Citation rendering with clickable source elements
  - Re-upload action button
  - Async handling of agent operations

### Citation System

The system implements a sophisticated citation mechanism:

1. **Structured Output**: The LLM returns JSON with `answer` and `citations` fields
2. **Unique Citations**: Each distinct claim gets its own citation number (1, 2, 3, ...)
3. **Complete Snippets**: Citations include full paragraphs from source documents
4. **Interactive Display**: Citations are clickable and display source snippets in a side panel

## Setup

### Prerequisites

- Python 3.12 or higher
- Google API key with access to Gemini API

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Docsearch-AG
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

Or using `uv`:
```bash
uv sync
```

3. Create a `.env` file in the project root:
```bash
GOOGLE_API_KEY=your_api_key_here
```

4. Add your documents:
   - Place Markdown (`.md`) files in the `data/` directory
   - The system will recursively find all `.md` files

### Running the Application

Start the Chainlit server:
```bash
chainlit run app.py
```

The application will be available at `http://localhost:8000`

## Usage

1. **Initial Setup**: On first launch, the agent uploads all documents from `data/` to Gemini
2. **Ask Questions**: Type questions about your documents in the chat interface
3. **View Citations**: Click on citation numbers (e.g., [Source 1]) to see the source text
4. **Re-upload Files**: Click the "🔄 Re-upload Files" button if you've updated documents

## Project Structure

```
Docsearch-AG/
├── agent.py                 # Core agent logic
├── app.py                   # Chainlit application
├── chainlit.md             # Welcome screen content
├── pyproject.toml          # Project dependencies
├── .env                    # Environment variables (not in git)
├── data/                   # Document storage
│   ├── *.md               # Markdown documents
│   └── *.json             # Evaluation data
└── eval_results/          # Evaluation results
```

## Configuration

### Model Settings

The agent uses `gemini-2.0-flash-exp` by default. You can modify this in `agent.py`:

```python
self.model_name = "models/gemini-2.0-flash-exp"
```

### System Instructions

The agent is configured with detailed instructions for citation quality:
- Start numbering from [1]
- Each claim gets a unique citation
- Extract complete paragraphs for snippets
- Never reuse citation numbers

These can be customized in the `system_instruction` parameter in `agent.py`.

## Development

### Dependencies

- `chainlit>=2.3.0`: Chat interface framework
- `google-generativeai>=0.8.3`: Gemini API client
- `python-dotenv>=1.0.1`: Environment variable management

### Key Features Implementation

**File Upload with Deduplication**:
- Checks existing files on Gemini to avoid re-uploading
- Force re-upload option available via UI button

**Conversation History**:
- Maintained in-memory during session
- Includes user messages, assistant responses, and citations

**Citation Rendering**:
- Converts `[1]` to `[Source 1]` for Chainlit element linking
- Creates `cl.Text` elements with source snippets
- Displays in side panel when clicked

## Recent Updates

Based on recent development history:

1. **Citation System Refinement**: Implemented unique citation IDs with proper snippet extraction
2. **Conversation History**: Added in-memory conversation tracking (no disk persistence)
3. **UI Improvements**: Enhanced citation display with clickable source elements

## Testing & Evaluation

The project includes a comprehensive testing framework using **DeepEval** and **Google Gemini** models. The evaluation is split into two steps to optimize efficiency and cost.

### 1. Generate Responses
First, run the agent on the test dataset to generate and save responses. This step interacts with the LLM.

```bash
uv run python generate_agent_responses.py
```
- **Input**: `data/questions_answers_short.json`
- **Output**: `eval_results/responses.json`

### 2. Run Evaluation
Then, run DeepEval metrics on the pre-generated responses. This step is offline (except for the evaluation model calls) and does not re-run the agent.

```bash
uv run python run_deepeval.py
```

### Available Test Types
You can run specific tests using arguments:

```bash
# Run all tests (default)
uv run python run_deepeval.py all

# Run specific metrics
uv run python run_deepeval.py relevancy
uv run python run_deepeval.py faithfulness
uv run python run_deepeval.py contextual-relevancy
uv run python run_deepeval.py contextual-precision
```

### Metrics Explained
- **Answer Relevancy**: Does the answer address the question?
- **Faithfulness**: Is the answer grounded in context (no hallucinations)?
- **Contextual Relevancy**: Are retrieved citations relevant?
- **Contextual Precision**: Are all retrieved snippets useful?

### Configuration
- **Model**: Default is `gemini-2.5-flash`. Change with `--model` flag.
- **Data**: Add new test cases to `data/questions_answers_short.json`.

