import os
import glob
import time
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

class Agent:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")
        
        genai.configure(api_key=api_key)
        self.model_name = "models/gemini-2.0-flash-exp" 
        self.chat = None
        self.corpus_name = "docsearch-corpus"
        self.corpus = None

    def _create_corpus_and_upload(self):
        """Creates a corpus and uploads documents."""
        # Check if corpus exists (simplified: just create new for now or handle error)
        # In a real app, we'd list corpora and find existing one.
        try:
            self.corpus = genai.create_corpus(display_name=self.corpus_name)
            print(f"Created corpus: {self.corpus.name}")
        except Exception as e:
            print(f"Error creating corpus (might already exist?): {e}")
            # Fallback: List and find (not implemented for brevity, assuming fresh start or unique name handling needed)
            # For this demo, we'll just proceed.

        files = glob.glob("data/**/*.md", recursive=True)
        print(f"Found {len(files)} files to upload.")
        
        for file_path in files:
            print(f"Uploading {file_path}...")
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Create document in corpus
                doc = genai.create_document(
                    corpus=self.corpus.name,
                    display_name=os.path.basename(file_path)
                )
                
                # Add chunk (simplified: one chunk per file for small files, or let API handle if supported)
                # The Semantic Retriever API typically requires manual chunking or specific format.
                # Actually, the easier "File Search" (like OpenAI) is often via `genai.upload_file` + `tools='code_execution'`?
                # No, for RAG it's `tools=[retrieval.Retrieval(source=...)]`?
                
                # WAIT: The "Gemini File Search" (easy mode) is `genai.upload_file` then passing files to model.
                # Let's use that one as it's much simpler and matches the "File Search" description (100MB limit etc).
                pass 
            except Exception as e:
                print(f"Failed to upload {file_path}: {e}")

    def _upload_files_simple(self, force_reupload=False):
        """Uploads files using the simple File API for context caching/RAG."""
        files = glob.glob("data/**/*.md", recursive=True)
        uploaded_files = []
        print(f"Found {len(files)} files to upload.")
        
        # List existing files
        existing_files = {f.display_name: f for f in genai.list_files()}
        print(f"Found {len(existing_files)} existing files on Gemini.")
        
        # If force_reupload, delete ALL existing files first
        if force_reupload:
            print("Force re-upload enabled. Deleting all existing files...")
            for file_name, file_ref in existing_files.items():
                try:
                    genai.delete_file(file_ref.name)
                    print(f"Deleted {file_name}")
                except Exception as e:
                    print(f"Failed to delete {file_name}: {e}")
            existing_files = {}  # Clear the dict since we deleted everything
            print("All existing files deleted.")
        
        for file_path in files:
            display_name = os.path.basename(file_path)
            
            if display_name in existing_files:
                print(f"File {display_name} already exists. Skipping upload.")
                uploaded_files.append(existing_files[display_name])
                continue
                
            print(f"Uploading {file_path}...")
            try:
                # Upload the file
                file_ref = genai.upload_file(file_path, mime_type="text/markdown", display_name=display_name)
                print(f"Uploaded {file_path} as {file_ref.name}")
                
                # Wait for processing
                while file_ref.state.name == "PROCESSING":
                    print(".", end="", flush=True)
                    time.sleep(2)
                    file_ref = genai.get_file(file_ref.name)
                
                if file_ref.state.name == "FAILED":
                    print(f"Failed to process {file_path}")
                    continue
                    
                uploaded_files.append(file_ref)
                print(f"Processed {file_ref.name}")
            except Exception as e:
                print(f"Failed to upload {file_path}: {e}")
        
        return uploaded_files

    def start_chat(self, force_reupload=False):
        """Starts a new chat session with uploaded files."""
        # Use the simple upload method which fits "Gemini File Search" description
        uploaded_files = self._upload_files_simple(force_reupload=force_reupload)
        
        # Create the model with the files in the history/context
        history = []
        for file in uploaded_files:
             history.append({
                "role": "user",
                "parts": [file]
            })

        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "object",
                    "properties": {
                        "answer": {
                            "type": "string",
                            "description": "The answer to the user's question with inline citation markers like [1], [2]"
                        },
                        "citations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "integer", "description": "Citation number (1, 2, 3, etc.)"},
                                    "filename": {"type": "string", "description": "Source filename"},
                                    "snippet": {"type": "string", "description": "Relevant quoted text from the document"}
                                },
                                "required": ["id", "filename", "snippet"]
                            }
                        }
                    },
                    "required": ["answer", "citations"]
                }
            },
            system_instruction="""You are a helpful research assistant. Answer questions based on the provided documents with precision and clarity.

CITATION REQUIREMENTS:
1. Use inline citations [1], [2], [3], [4], etc. immediately after EACH distinct claim or fact
2. ALWAYS start numbering from [1] - do NOT use numbers from citations within the source documents
3. NEVER reuse the same citation number for different claims - each claim gets its own unique number
4. Cite frequently - every sentence with a factual claim should have its own citation
5. Each citation number must have a corresponding unique snippet in the citations array

SNIPPET QUALITY RULES:
- Extract COMPLETE PARAGRAPHS from the source document - never cut off mid-sentence
- Include the full paragraph that contains the relevant information
- If the relevant information spans multiple paragraphs, include all of them
- Snippets should be verbatim quotes from the document
- Each snippet should directly support the specific claim it's cited for
- Snippets should be self-contained and provide full context

EXAMPLE OF GOOD CITATIONS:
Question: "What is Context Engineering?"
Answer: "Context Engineering is a formal discipline for optimizing information payloads for LLMs [1]. It goes beyond simple prompt design [2]."
Citations: [
  {"id": 1, "filename": "paper.md", "snippet": "Context Engineering is a formal discipline that systematically optimizes information payloads for Large Language Models. This approach recognizes that the performance and efficacy of LLMs are fundamentally governed by the context they receive during inference."},
  {"id": 2, "filename": "paper.md", "snippet": "Context Engineering goes beyond simple prompt design to encompass the systematic optimization of functions for context generation, retrieval, selection, and assembly. It represents a comprehensive framework for managing the informational payloads required by modern AI systems."}
]

CRITICAL: 
- Your citation IDs must be 1, 2, 3, 4... NOT 1067, 1068, etc. from the source document
- Always include COMPLETE paragraphs - never end a snippet mid-sentence"""
        )
        
        self.chat = self.model.start_chat(history=history)
        # Initialize conversation history (separate from file upload history)
        self.conversation_history = []

    def send_message(self, message: str):
        """Sends a message to the agent and returns the response."""
        if not self.chat:
            self.start_chat()
        
        # Add user message to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": message
        })
        
        response = self.chat.send_message(message)
        
        # Parse JSON response
        import json
        try:
            data = json.loads(response.text)
            # Add assistant response to conversation history
            self.conversation_history.append({
                "role": "assistant",
                "content": data.get("answer", ""),
                "citations": data.get("citations", [])
            })
            return data
        except json.JSONDecodeError:
            # Fallback if not JSON
            fallback_data = {"answer": response.text, "citations": []}
            self.conversation_history.append({
                "role": "assistant",
                "content": response.text,
                "citations": []
            })
            return fallback_data
