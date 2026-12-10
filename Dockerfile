FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY help_center ./help_center
RUN pip install --no-cache-dir -e .
ENV PYTHONUNBUFFERED=1 PORT=8080
CMD ["python", "-m", "support_agent.serve"]
