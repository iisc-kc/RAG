# Processing Video Lectures with RAG-Anything

## 📊 Your Dataset: What Works and How

### ✅ **Directly Supported Formats**

| Format | Support | Processing Method |
|--------|---------|-------------------|
| **PDF Slides** | ✅ Native | MinerU parser - extracts text, images, tables, equations |
| **Transcripts** (.txt, .json, .srt) | ✅ Native | Direct text insertion via `insert_content_list()` |
| **Video Frames** (extracted) | ✅ Native | Process as images with VLM |
| **Audio** | ⚠️ Indirect | Use transcripts instead (audio → text via transcripts) |
| **Videos** | ⚠️ Indirect | Extract key frames, process as images |

### ❌ **Not Natively Supported** (Need Preprocessing)
- Raw video files (.mp4, .avi) - Need frame extraction
- Raw audio files (.mp3, .wav) - Use transcripts instead

---

## 🎯 Recommended Workflow for Your Data

### **Option 1: Optimal Approach (Slides + Transcripts)**
**Best for: Quick setup, most accurate text content**

```python
# Process PDF slides (contains visual content + structured info)
await rag.process_document_complete(
    file_path="lecture_01_slides.pdf",
    output_dir="./output/lecture_01"
)

# Insert transcript (contains spoken content)
content_list = [{
    "type": "text",
    "text": "Lecture 01 Transcript:\n\n" + transcript_text,
    "page_idx": 0
}]
await rag.insert_content_list(
    content_list=content_list,
    file_path="lecture_01_transcript.txt"
)
```

**Why this works:**
- ✅ Slides contain all visual information (diagrams, charts, equations)
- ✅ Transcripts provide the spoken explanations
- ✅ Combined, you get complete multimodal understanding
- ✅ No video processing overhead

### **Option 2: Enhanced Approach (+ Video Frames)**
**Best for: Capturing visual dynamics, instructor demonstrations**

```python
# 1. Extract key frames from video
frames = extract_frames_from_video("lecture_01.mp4", num_frames=10)

# 2. Process each frame as an image
for frame in frames:
    await rag.process_document_complete(
        file_path=frame,
        output_dir="./output/lecture_01/frames"
    )

# 3. Process slides + transcript (as in Option 1)
```

**When to use this:**
- Videos show content NOT in slides (whiteboard, demonstrations)
- Visual instructor actions are important
- Slide animations reveal information progressively

---

## 🚀 Quick Start: Three Ways to Process Your Data

### **Method 1: Manual Processing (Simple)**

```bash
# 1. Install opencv for video frame extraction (optional)
pip install opencv-python

# 2. Process each lecture manually
python examples/raganything_example.py lectures/lecture_01/slides.pdf --api-key YOUR_KEY

# 3. Insert transcripts programmatically
# (Use the example script below)
```

### **Method 2: Use the Video Processor Script (Automated)**

```bash
# 1. Organize your data:
mkdir -p lectures/lecture_01
# Place: video.mp4, slides.pdf, transcript.txt in each folder

# 2. Run the processor
python multimodal_video_processor.py
```

### **Method 3: Batch Processing (All at Once)**

```python
# See batch_video_processor.py example
await process_all_lectures(
    lectures_dir="./lectures",
    output_dir="./processed_lectures"
)
```

---

## 📁 Recommended Folder Structure

```
your_project/
├── lectures/
│   ├── lecture_01/
│   │   ├── video.mp4           # Optional: for frame extraction
│   │   ├── slides.pdf          # ✅ Required
│   │   ├── audio.mp3           # Not needed (use transcript)
│   │   └── transcript.txt      # ✅ Required
│   ├── lecture_02/
│   │   └── ...
│   └── lecture_10/
│       └── ...
├── rag_storage/                # RAG knowledge base (auto-created)
└── processed_lectures/         # Parsed outputs (auto-created)
```

---

## 💡 Key Insights for Your Use Case

### **Audio Files: Skip Processing**
- ❌ Don't process audio files directly (not supported)
- ✅ Use transcripts instead - they contain the same information
- 💰 Saves processing time and API costs

### **Videos: Strategic Frame Extraction**
- 📊 **If slides are comprehensive:** Skip video frame extraction
- 🎥 **If video has unique content:** Extract 5-10 key frames
- ⚡ **Performance tip:** Process videos last (most expensive)

### **Transcripts: Multiple Format Support**
The processor handles various transcript formats:
- Plain text (.txt)
- JSON (.json) - e.g., YouTube API format
- Subtitle files (.srt, .vtt)
- Structured JSON with timestamps

### **Querying Your Knowledge Base**

```python
# After processing all lectures:

# Query specific lecture content
result = await rag.aquery(
    "What does lecture 5 say about neural networks?",
    mode="hybrid"
)

# Query across all lectures
result = await rag.aquery(
    "Compare the approaches to optimization discussed in different lectures",
    mode="global"
)

# Query with visual context (if you processed slides/frames)
result = await rag.aquery(
    "Explain the diagram showing the transformer architecture",
    mode="hybrid",
    vlm_enhanced=True  # Uses VLM to analyze images
)
```

---

## 🔧 Advanced Configuration

### **Optimize for Your Dataset Size**

```python
config = RAGAnythingConfig(
    working_dir="./rag_storage",
    parser="mineru",
    parse_method="auto",
    
    # Multimodal settings
    enable_image_processing=True,    # For slide diagrams
    enable_table_processing=True,    # For data tables in slides
    enable_equation_processing=True, # For mathematical formulas
    
    # Performance settings
    max_concurrent_files=2,  # Process 2 lectures in parallel
)
```

### **Cost Optimization Tips**

1. **Process once, query many times:**
   - Processing creates the knowledge base (one-time cost)
   - Queries are cheaper (only LLM calls)

2. **Skip video frames if slides are good:**
   - Slides: ~$0.01-0.05 per PDF
   - Video frames: ~$0.10-0.50 per video (10 frames)

3. **Use gpt-4o-mini for parsing:**
   - 50-100x cheaper than gpt-4o
   - Good enough for content extraction

---

## ✅ Step-by-Step Example

```python
import asyncio
from pathlib import Path
from raganything import RAGAnything, RAGAnythingConfig

async def process_my_lectures():
    # Initialize RAG
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        enable_image_processing=True,
        enable_table_processing=True,
    )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=your_llm_function,
        vision_model_func=your_vision_function,
        embedding_func=your_embedding_function,
    )
    
    # Process all 10 lectures
    for i in range(1, 11):
        lecture_id = f"lecture_{i:02d}"
        
        # 1. Process PDF slides
        slides_path = f"lectures/{lecture_id}/slides.pdf"
        await rag.process_document_complete(
            file_path=slides_path,
            output_dir=f"./output/{lecture_id}"
        )
        
        # 2. Insert transcript
        with open(f"lectures/{lecture_id}/transcript.txt") as f:
            transcript = f.read()
        
        content_list = [{
            "type": "text",
            "text": f"# {lecture_id} Transcript\n\n{transcript}",
            "page_idx": 0
        }]
        
        await rag.insert_content_list(
            content_list=content_list,
            file_path=f"{lecture_id}_transcript.txt"
        )
    
    # Query the knowledge base
    result = await rag.aquery(
        "What are the main topics covered across all lectures?",
        mode="hybrid"
    )
    print(result)

# Run it
asyncio.run(process_my_lectures())
```

---

## 🎓 Summary: Your Data → RAG-Anything

| Your Data | What to Do | Priority |
|-----------|------------|----------|
| 10 PDF slides | ✅ Process with `process_document_complete()` | **HIGH** |
| 10 transcripts | ✅ Insert with `insert_content_list()` | **HIGH** |
| 10 videos | ⚠️ Extract frames (optional) | LOW |
| 10 audio files | ❌ Skip (use transcripts) | N/A |

**Estimated processing time:** 30-60 minutes for all 10 lectures (slides + transcripts only)

**Estimated cost:** $1-5 total (depends on API provider and slide complexity)
