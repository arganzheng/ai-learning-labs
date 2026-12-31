FROM python:3.12-slim
RUN pip install --no-cache-dir numpy torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY ddp.py /ddp.py
