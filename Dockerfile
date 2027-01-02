# The server in a container. It speaks MCP over standard input and output, so start it with -i and without -t. It opens no network port.
#   docker build -t climate-analysis-mcp .
#   docker run --rm -v climate:/climate climate-analysis-mcp python -m climate.boundaries
#   docker run --rm -i -v climate:/climate climate-analysis-mcp
FROM python:3.13-slim
# chromium makes the PDF edition of the reports
RUN apt-get update && apt-get install -y --no-install-recommends chromium && rm -rf /var/lib/apt/lists/*
# its own sandbox needs rights that a container does not have; it only prints the program's own pages
RUN echo 'export CHROMIUM_FLAGS="$CHROMIUM_FLAGS --no-sandbox --disable-dev-shm-usage"' > /etc/chromium.d/container
WORKDIR /src
COPY pyproject.toml README.md LICENSE requirements.txt server.py ./
COPY climate climate
COPY data/country_groups.yaml data/country_groups.yaml
COPY data/boundaries/lakes.geojson data/boundaries/lakes.geojson
RUN pip install --no-cache-dir . && rm -rf /src/*
RUN useradd --create-home climate && mkdir /climate && chown climate /climate
USER climate
WORKDIR /climate
ENV CLIMATE_MCP_HOME=/climate PYTHONUNBUFFERED=1
VOLUME /climate
CMD ["climate-analysis-mcp"]
