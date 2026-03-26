# BibleAIAgent

Bible question-answering agent with a layered architecture (controller -> service -> DAO).

## Run As Application Service

### Local
1. Set environment variable `OPENAI_API_KEY`.
2. Start service:

```bash
python3 src/app.py
```

Service endpoints:
- `GET /health`
- `POST /v1/ask` with JSON body:

```json
{
  "question": "What is John 3:16 about?"
}
```

### Docker
1. Build image:

```bash
docker build -t bible-ai-agent .
```

2. Run container:

```bash
docker run --rm -p 8000:8000 -e OPENAI_API_KEY=your_key bible-ai-agent
```

3. Test:

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is John 3:16 about?"}'
```
