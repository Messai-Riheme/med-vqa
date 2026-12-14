# CPU demo image (NOT built or tested; see docs/deployment.md).
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
COPY app ./app
COPY .streamlit ./.streamlit
RUN pip install --no-cache-dir -e . --no-deps
ENV MEDVQA_NUM_BEAMS=1
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
