# HF AI Model Explorer

**AI Model Explorer** is a full-stack web application that transforms Hugging Face model repositories into interactive architecture visualizations. Instead of manually reading complex configuration files, users can visually explore transformer architectures, inspect model configurations, compare models, estimate deployment requirements, and receive LLM-powered technical explanations.

The platform is designed for AI engineers, machine learning researchers, students, and developers who want to better understand modern open-source foundation models.

---

## Features

### Interactive Architecture Visualization

- Convert Hugging Face model configurations into interactive architecture graphs
- Draggable, zoomable, and pannable node editor
- Expandable and collapsible transformer blocks
- Architecture search
- Mini-map navigation
- Layer dependency visualization
- Interactive node inspection

### Configuration Explorer

- Human-readable configuration cards
- Hidden size
- Attention heads
- Feed-forward dimensions
- Context length
- Vocabulary size
- Positional encoding
- Tokenizer information
- Model metadata

### LLM-Powered Architecture Analysis

Generate detailed reports including:

- Model overview
- Architecture explanation
- Training objective
- Supported tasks
- Strengths
- Limitations
- Memory requirements
- Inference characteristics
- Deployment recommendations
- Educational insights

### Component-Level Explanations

Explain individual architecture components including:

- Multi-Head Attention
- Grouped Query Attention (GQA)
- Multi-Query Attention (MQA)
- Rotary Position Embeddings (RoPE)
- RMSNorm
- LayerNorm
- SwiGLU
- Feed Forward Networks
- Embedding Layers
- Output Heads

Users can choose different explanation levels:

- Beginner
- Intermediate
- Advanced
- Research

### Architecture Health Report

Automatically detects architectural features including:

- Decoder-only architecture
- Encoder-decoder architecture
- RoPE
- Flash Attention compatibility
- RMSNorm
- Weight tying
- GQA
- Long-context support

### Hardware Estimator

Estimate deployment requirements including:

- FP32 VRAM
- FP16 VRAM
- INT8 memory
- INT4 memory
- CPU RAM
- Disk usage

Recommended hardware:

- RTX 3060
- RTX 3090
- RTX 4090
- NVIDIA L4
- NVIDIA L40
- A100
- H100

### Deployment Recommendations

Automatically generate deployment suggestions for:

- vLLM
- Hugging Face Transformers
- Ollama
- llama.cpp
- Text Generation Inference (TGI)

### Model Comparison

Compare two Hugging Face models by:

- Architecture
- Parameters
- Hidden dimensions
- Attention mechanism
- Context length
- Vocabulary size
- Memory requirements
- Supported tasks
- License
- Languages

### AI Copilot

Ask questions about any model such as:

- Why does this model use GQA?
- Explain RoPE.
- Can this run on my GPU?
- Compare with another model.
- Recommend LoRA settings.
- Explain hidden size.

### Export

Export reports as:

- Markdown
- PDF
- JSON
- PNG
- SVG

---

# Tech Stack

## Frontend

- Next.js
- React
- TypeScript
- Tailwind CSS
- React Flow
- Framer Motion
- shadcn/ui

## Backend

- FastAPI
- Python
- Hugging Face Hub API
- Transformers
- Pydantic
- LLM Integration

## Database

- PostgreSQL
- Redis (optional)

## Deployment

- Docker
- GitHub Actions
- Vercel
- Railway / Render

---

# System Architecture

```
                        User
                         │
                         ▼
               Next.js Frontend
                         │
         ┌───────────────┴───────────────┐
         ▼                               ▼
 Architecture Viewer             Dashboard UI
         │                               │
         └───────────────┬───────────────┘
                         ▼
                  FastAPI Backend
                         │
     ┌───────────────────┼────────────────────┐
     ▼                   ▼                    ▼
Hugging Face Hub   Config Parser        LLM Analysis
     │                   │                    │
     └──────────────┬────┴────────────────────┘
                    ▼
             Processed Model Data
                    │
                    ▼
         Interactive Architecture Graph
```

---

# Workflow

1. User enters a Hugging Face model repository.
2. Model metadata is fetched from the Hugging Face Hub.
3. Configuration files are downloaded and parsed.
4. Architecture nodes are generated automatically.
5. Interactive visualization is rendered using React Flow.
6. The LLM generates technical analysis and explanations.
7. Hardware estimation and deployment recommendations are computed.
8. Results are displayed in a unified dashboard.

---

# Project Structure

```
AI-Model-Explorer/

frontend/
│
├── app/
├── components/
├── hooks/
├── lib/
├── services/
├── types/
└── utils/

backend/
│
├── api/
├── services/
├── parser/
├── llm/
├── models/
├── schemas/
├── utils/
└── main.py

docker/

docs/

README.md
```

---

# Supported Model Families

- Llama
- Gemma
- Qwen
- Mistral
- Phi
- GPT-2
- Falcon
- Mixtral
- CLIP
- Whisper
- ViT
- Stable Diffusion
- Diffusers

---

# Core Functionalities

## Architecture Parsing

Automatically identifies:

- Embedding Layer
- Positional Encoding
- Transformer Blocks
- Attention Layers
- Feed Forward Networks
- Layer Normalization
- Output Head

Each component becomes an interactive node inside the architecture graph.

---

## Architecture Visualization

Interactive graph features:

- Drag nodes
- Zoom
- Pan
- Search
- Mini-map
- Node expansion
- Dependency highlighting
- Layer grouping
- Dark mode
- Responsive layout

---

## Configuration Explorer

Every configuration parameter includes:

- Value
- Description
- Importance
- Performance impact
- Memory impact

---

## LLM Analysis

Generate technical reports including:

- Architecture Overview
- Technical Summary
- Supported Tasks
- Strengths
- Weaknesses
- Memory Usage
- Deployment Suggestions
- Educational Notes

Responses are grounded using the model configuration, metadata, and model card to improve technical accuracy.

---

## Hardware Estimation

Estimate:

- FP32 memory
- FP16 memory
- INT8 memory
- INT4 memory
- CPU RAM
- Disk usage
- Approximate deployment cost

---

## Model Comparison

Visual comparison includes:

- Architecture
- Parameter count
- Hidden size
- Number of layers
- Attention heads
- Context window
- Memory usage
- Supported tasks
- License

---

## Use Cases

- Learn transformer architectures
- Explore Hugging Face models
- Compare open-source LLMs
- Understand deployment requirements
- Select models for production
- Study model internals
- AI education
- ML engineering workflows

---

# Future Improvements

- Live Hugging Face trending dashboard
- Architecture similarity scoring
- Transformer token flow animation
- Attention heatmaps
- Parameter visualization
- Plugin system for custom architectures
- ONNX model inspection
- TensorRT compatibility analysis
- Model quantization recommendations

---

# Local Development

Clone the repository:

```bash
git clone https://github.com/yourusername/AI-Model-Explorer.git
cd AI-Model-Explorer
```

Install frontend dependencies:

```bash
cd frontend
npm install
npm run dev
```

Install backend dependencies:

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

---

# Environment Variables

```
HF_TOKEN=
LLM_API_KEY=
DATABASE_URL=
REDIS_URL=
```

---

# License

This project is licensed under the MIT License.

---

## Author

**Dipak Chhetri**

Computer Science & Engineering (AI & ML)

GitHub: https://github.com/dipak-chh12
