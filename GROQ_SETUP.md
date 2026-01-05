# 🚀 Groq Setup Guide - For Resource-Constrained Laptops

## Why Groq?

✅ **Fast & Free**: Hosted open-source models with blazing-fast inference  
✅ **No Local Resources**: Runs in cloud, perfect for laptops with limited RAM/GPU  
✅ **Quality Models**: Llama 3.3 70B (better than GPT-3.5) and Llama 3.2 90B Vision  
✅ **Generous Free Tier**: 30 requests/min, 6,000 tokens/min for free  

## Quick Setup (5 minutes)

### 1. Get Groq API Key
```bash
# Visit: https://console.groq.com
# Sign up (free)
# Go to API Keys section
# Create new API key
# Copy the key (starts with gsk_...)
```

### 2. Add Keys to .env File
```bash
# Edit .env file
nano .env

# Add your keys:
GROQ_API_KEY=gsk_your_actual_groq_key_here
OPENAI_API_KEY=sk-proj-your_openai_key_here  # For embeddings only (very cheap)
MODEL_PROVIDER=groq
```

### 3. Run the Processor
```bash
# Activate environment
source rag_any/bin/activate

# Set model provider
export MODEL_PROVIDER=groq

# Run the script
python simple_lecture_processor.py
```

## What Models Are Used?

| Task | Model | Size | Speed |
|------|-------|------|-------|
| **Text Processing** | llama-3.3-70b-versatile | 70B params | ⚡ Super fast |
| **Vision (Slides)** | llama-3.2-90b-vision-preview | 90B params | ⚡ Fast |
| **Embeddings** | text-embedding-3-small (OpenAI) | - | ⚡ Fast |

## Cost Breakdown

### Groq (Text + Vision)
- **Free Tier**: 30 req/min, 6,000 tokens/min
- **For 10 lectures**: ~FREE (stays within limits)
- **If exceeding**: $0.05-0.10 per million tokens

### OpenAI (Embeddings Only)
- **text-embedding-3-small**: $0.02 per million tokens
- **For 10 lectures**: < $0.10 (less than 10 cents!)

### Total Cost: ~$0.10 for everything! 🎉

## Performance Comparison

| Aspect | Groq | Ollama Local | OpenAI |
|--------|------|--------------|--------|
| **Speed** | ⚡⚡⚡ Very Fast | 🐌 Slow | ⚡⚡ Fast |
| **Quality** | 90-95% | 85-90% | 95-100% |
| **Cost** | ~$0.10 | $0 | $1-5 |
| **RAM Needed** | 0 (cloud) | 16GB+ | 0 (cloud) |
| **GPU Needed** | ❌ No | ✅ Yes (recommended) | ❌ No |

## Example: Processing 10 Lectures

```python
# In simple_lecture_processor.py, edit the lectures list:
lectures = [
    {"id": "lecture_01", "slides": "./lectures/lecture_01/slides.pdf", 
     "transcript": "./lectures/lecture_01/transcript.txt"},
    {"id": "lecture_02", "slides": "./lectures/lecture_02/slides.pdf", 
     "transcript": "./lectures/lecture_02/transcript.txt"},
    # ... add all 10 lectures
]

# Then uncomment this line at the bottom:
asyncio.run(simple_lecture_processor())
```

## Folder Structure

```
RAGAny/
├── lectures/
│   ├── lecture_01/
│   │   ├── slides.pdf
│   │   └── transcript.txt
│   ├── lecture_02/
│   │   ├── slides.pdf
│   │   └── transcript.txt
│   └── ... (lecture_03 to lecture_10)
├── simple_lecture_processor.py
└── .env (with your GROQ_API_KEY)
```

## Troubleshooting

### Error: "Invalid API key"
```bash
# Check your .env file
cat .env | grep GROQ_API_KEY

# Make sure the key starts with gsk_
# Get a new key from: https://console.groq.com
```

### Error: "Rate limit exceeded"
```bash
# Free tier limits:
# - 30 requests per minute
# - 6,000 tokens per minute

# Solution: Add small delays between API calls
# Or upgrade to paid tier ($0.10 per million tokens)
```

### Vision model not working
```bash
# Groq's vision model requires base64 encoded images
# This is handled automatically in the script
# Make sure your slides are valid PDFs
```

## Need Help?

- Groq Documentation: https://console.groq.com/docs
- Groq Discord: https://discord.gg/groq
- Check examples in: raganything/examples/

## Summary

**Perfect for your laptop!** Groq gives you:
- 🚀 Fast inference (faster than OpenAI)
- 💰 Almost free (~10 cents for 10 lectures)
- 🧠 Smart models (Llama 3.3 70B is very good)
- 🖥️ No local resources needed
- ✅ Easy setup (just API key)

**Next Steps:**
1. Get API key from https://console.groq.com
2. Add to `.env` file
3. Run `python simple_lecture_processor.py`
4. Query your lecture knowledge base!
