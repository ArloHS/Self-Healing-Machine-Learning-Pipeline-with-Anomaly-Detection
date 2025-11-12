FROM apache/airflow:2.8.1

USER root
RUN apt-get update && apt-get install -y \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    lsb-release
RUN curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg
RUN echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/debian \
  $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null
RUN apt-get update && apt-get install -y docker-ce-cli
USER airflow

# Copy requirements.txt into the image
COPY requirements.txt /opt/airflow/requirements.txt

# Install the dependencies from requirements.txt
RUN pip install --user -r /opt/airflow/requirements.txt

# Add missing dependency required by Prismas Node binary
USER root
RUN apt-get update && apt-get install -y libatomic1
USER airflow

# Trigger download of Prisma CLI binary
RUN python -m prisma --version
