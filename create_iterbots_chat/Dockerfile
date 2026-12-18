FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir openai==3.72.0
COPY __init__.py config.py environment.py referee.py server.py ./create_iterbots_chat/

ENV PYTHONPATH=/app
WORKDIR /data
EXPOSE 8080
ENTRYPOINT ["python", "-m", "create_iterbots_chat.server", "--host", "0.0.0.0"]
