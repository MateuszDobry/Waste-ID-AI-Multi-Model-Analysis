FROM python:3.9-slim

# Ustaw zmienne środowiskowe
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Zainstaluj zależności systemowe
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Ustaw katalog roboczy
WORKDIR /app

# Skopiuj requirements.txt
COPY requirements.txt .

# Zainstaluj zależności Python
RUN pip install --no-cache-dir -r requirements.txt

# Skopiuj kod aplikacji
COPY . .

# Skopiuj model (upewnij się, że plik resnet.pth jest w katalogu models/)
COPY models/resnet.pth /app/models/resnet.pth

#PLACEHOLDERS
# COPY models/drugi.pth /app/models/drugi.pth
# COPY models/trzeci.pth /app/models/trzeci.pth

# Utwórz katalog dla templates jeśli nie istnieje
RUN mkdir -p templates

# Eksponuj port
EXPOSE 5000

# Uruchom aplikację
CMD ["python", "app.py"]
