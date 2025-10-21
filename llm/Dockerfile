FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Copy requirements from the build context (llm/ → includes its parent copy)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy everything inside llm/
COPY . .

# Default start command
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8081"]
