# Start from a lightweight official Python image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy just the requirements first (this lets Docker cache this layer,
# so it doesn't reinstall everything every time you change your code)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download the NLTK data the app needs, at build time (not every startup)
RUN python -m nltk.downloader stopwords punkt punkt_tab wordnet

# Now copy the rest of the app (code, model files, html)
COPY . .

# Tell Docker which port the app listens on
EXPOSE 8000

# The command that runs when the container starts
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
