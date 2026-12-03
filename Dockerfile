# Ambiente CPU para o teste mínimo e as reivindicações R1 (tabelas e figuras).
#   docker build -t ic-stego .
#   docker run --rm -v "$PWD/reproducao/pesos:/repo/reproducao/pesos" ic-stego                  # teste mínimo
#   docker run --rm -v "$PWD/reproducao/saida:/repo/reproducao/saida" ic-stego python reproducao/resumir.py
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends g++ git libboost-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
COPY requisitos.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 \
    && pip install --no-cache-dir -r requisitos.txt
COPY modelo/ modelo/
COPY reproducao/ reproducao/
COPY runs/ runs/
RUN python reproducao/compilar_stc.py
ENV MPLBACKEND=Agg
CMD ["python", "reproducao/teste_minimo.py"]
