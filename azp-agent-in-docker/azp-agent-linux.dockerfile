FROM ubuntu:22.04
ENV TARGETARCH="linux-x64" \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y \
      curl \
      git \
      jq \
      ca-certificates \
      docker.io \
      libicu70 \
      python3 \
      python3-pip \
      python3-venv \
      default-jre && \
    rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
      scikit-learn \
      pandas \
      joblib \
      numpy \
      h2o \
      hyperopt \
      mlflow[extras] \
      tensorflow-cpu \
      azureml-mlflow

RUN curl -sL https://aka.ms/InstallAzureCLIDeb | bash

WORKDIR /azp
COPY start.sh ./start.sh
RUN chmod +x ./start.sh

RUN useradd -m -d /home/agent agent && \
    chown -R agent:agent /azp /home/agent

RUN apt-get update && apt-get install -y ca-certificates curl gnupg docker.io && rm -rf /var/lib/apt/lists/* && \
    mkdir -p /usr/local/lib/docker/cli-plugins && \
    curl -fsSL "https://github.com/docker/compose/releases/download/v2.24.0/docker-compose-linux-x86_64" \
      -o /usr/local/lib/docker/cli-plugins/docker-compose && \
    chmod +x /usr/local/lib/docker/cli-plugins/docker-compose && \
    ln -sf /usr/local/lib/docker/cli-plugins/docker-compose /usr/local/bin/docker-compose

USER agent

ENTRYPOINT ["./start.sh"]
