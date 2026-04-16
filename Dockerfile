#docker file for titanic prediction system and exposing it to port 8080

FROM python:3.10-slim

WORKDIR /app

RUN useradd -m con586

COPY requirements.txt .

RUN pip install --upgrade pip

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ /app/src/
COPY models/ /app/models/

RUN chown -R con586:con586 /app

USER con586

EXPOSE 8000

CMD ["uvicorn", "src.spi:app", "--host", "0.0.0.0", "--port", "8000"]
