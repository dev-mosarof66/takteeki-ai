# Kaizen AI Agent & Football Assistant

AI Assistant built with FastAPI, Pydantic AI, and OpenAI APIs.

##Live Link
Visit [here](https://nafnawal04-football-aiagent.hf.space)

## Features

- **Football Knowledge Assistant**: Answers questions about football formations, tactics, and general knowledge
- **Training Methodology Guidance**: Provides training advice and best practices
- **Tactical Analysis**: Explains tactical concepts and strategies
- **Real-time Chat Interface**: WebSocket and REST API support for interactive conversations
- **Search-Style Responses**: Uses OpenAI model knowledge for general questions (no live web search)


## Setup

### 1. Get Your OpenAI API Key

1. Visit [OpenAI](https://platform.openai.com/api-keys)
2. Sign in with your OpenAI account
3. Click "Create new secret key"
4. Copy the API key (starts with `sk-...`)


### 2. Configure Environment Variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
OPENAI_REALTIME_MODEL=gpt-realtime
OPENAI_REALTIME_VOICE=alloy
OPENAI_REALTIME_INPUT_FORMAT=pcm16
OPENAI_REALTIME_OUTPUT_FORMAT=pcm16
OPENAI_REALTIME_SAMPLE_RATE=24000
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=True
```

**Replace `your_openai_api_key_here` with your actual API key**

### 3. Create and Activate Virtual Environment

It's recommended to use a virtual environment to isolate project dependencies.

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt when activated.

### 4. Install Dependencies

With your virtual environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
# From the root directory
uvicorn app.main:app --reload
```

Or use Python directly:

```bash
python -m app.main
```

The API will be available at `http://localhost:8000/static/index.html`
The Live API will be available at `http://localhost:8000/static/live-chat.html`

### 6. Test the API

**Use the interactive docs**
- Open: http://localhost:8000/docs
- Try the endpoints interactively

## API Endpoints

### REST API

- `POST /api/ai-agent/query` - Main query endpoint (central dispatcher that routes to appropriate logic)
- `POST /api/ai-agent/navigate` - Process navigation commands
- `GET /api/ai-agent/available-routes` - Get all navigable routes with descriptions
- `POST /api/ai-agent/upload` - Upload and ingest files (Excel/Text) into RAG system
- `GET /api/ai-agent/health` - Health check endpoint

**Legacy Endpoints** (route to main query dispatcher):
- `POST /api/ai-agent/football-query` - Football-specific queries
- `POST /api/ai-agent/training-advice` - Training methodology queries
- `POST /api/ai-agent/tactical-analysis` - Tactical analysis queries
- `POST /api/ai-agent/context-aware-query` - Context-aware queries

### WebSocket

- `WS /ws/ai-agent` - Real-time text chat via WebSocket
- `WS /ws/live-chat` - Real-time audio/text chat with Live API (bidirectional audio streaming)

## Frontend

Open `frontend/index.html` in a browser, or serve it through the API (static files are served at `/static/`).

To test the frontend:

1. Make sure the backend is running
2. Open `frontend/index.html` in a browser
3. The frontend will connect to the backend API at the same origin

## Project Structure

```
ai-agent/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app entry point
│   ├── config.py               # Configuration and environment settings
│   ├── core/
│   │   ├── __init__.py
│   │   ├── agent.py           # Pydantic AI agent (brain of the system)
│   │   ├── tools.py           # Tool definitions (search, RAG, navigation)
│   │   └── prompts.py         # System prompts
│   ├── services/
│   │   ├── __init__.py
│   │   ├── openai_service.py  # OpenAI API integration (search-style answers)
│   │   ├── live_service.py    # OpenAI Realtime API (real-time audio)
│   │   └── rag_service.py     # RAG service (file-based retrieval)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py          # REST API endpoints
│   │   └── websocket.py       # WebSocket endpoints (text & audio chat)
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py         # Pydantic models (request/response schemas)
│   └── utils/
│       ├── __init__.py
│       └── helpers.py         # Utility functions
├── frontend/
│   ├── index.html             # Main web interface (text chat)
│   ├── app.js                 # JavaScript for REST/WebSocket
│   ├── live-chat.html         # Live chat interface (voice + text)
│   ├── live-chat.js           # JavaScript for Live API
│   └── styles.css             # Styling
├── data/
│   └── uploads/               # Uploaded files for RAG (Excel, text)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
```

## Technology Stack

- **Backend**: FastAPI, Pydantic AI, OpenAI APIs
- **Frontend**: JavaScript, HTML, CSS
- **AI Model**: OpenAI GPT (configurable)
- **Search**: Model knowledge (no live web search by default)

# TAKTEEKIAI-AI
# takteeki-ai
# takteeki-ai
