CONTEXT       := .
DOCKERFILE    := azp-agent-linux.dockerfile
AGENT_NAME    := azure-pipelines-agent
IMAGE_NAME    := azp-agent:linux
ENV_FILE      := .env

HOST_DOCKER_GID := $(shell stat -c '%g' /var/run/docker.sock)

WORK_DIR        := /azp/_work
DOWNLOADS_DIR   := /azp/_downloads

BUILD_ARGS ?=
HOST_DOCKER_GID := $(shell stat -c '%g' /var/run/docker.sock)
WORK_DIR        := /azp/_work
DOWNLOADS_DIR   := /azp/_downloads
CONTEXT         := .
AGENT_NAME      := azure-pipelines-agent
IMAGE_NAME      := azp-agent:linux
ENV_FILE        := .env
.PHONY: build build-no-cache run run-simple logs logs-once stop start remove ps shell gid ensure-dirs

build:
	DOCKER_BUILDKIT=1 BUILDKIT_PROGRESS=plain \
	docker build \
		--file $(DOCKERFILE) \
		--build-arg BUILDKIT_INLINE_CACHE=1 \
		$(BUILD_ARGS) \
		--tag $(IMAGE_NAME) \
		$(CONTEXT)

build-no-cache:
	DOCKER_BUILDKIT=1 BUILDKIT_PROGRESS=plain \
	docker build \
		--no-cache \
		--file $(DOCKERFILE) \
		--build-arg BUILDKIT_INLINE_CACHE=1 \
		$(BUILD_ARGS) \
		--tag $(IMAGE_NAME) \
		$(CONTEXT)

run: ensure-dirs
	docker run -d \
		--name $(AGENT_NAME) \
		--env-file $(ENV_FILE) \
		--env HOST_DOCKER_GID=$(HOST_DOCKER_GID) \
		-v /var/run/docker.sock:/var/run/docker.sock \
		-v "$(CONTEXT)":/azp \
		-v $(WORK_DIR):$(WORK_DIR) \
		-v $(DOWNLOADS_DIR):$(DOWNLOADS_DIR) \
		-w /azp \
		--user 0 \
		--entrypoint /bin/bash \
		$(IMAGE_NAME) -lc 'set -e; echo "Host docker.sock GID: $$HOST_DOCKER_GID"; SOCK_GROUP=$$(getent group "$$HOST_DOCKER_GID" | cut -d: -f1 || true); if [ -z "$$SOCK_GROUP" ]; then groupadd -g "$$HOST_DOCKER_GID" dockersock || true; SOCK_GROUP=dockersock; fi; usermod -aG "$$SOCK_GROUP" agent || true; chgrp "$$HOST_DOCKER_GID" /var/run/docker.sock || true; chmod 660 /var/run/docker.sock || true; ls -l /var/run/docker.sock; id agent; exec su -s /bin/bash agent -c "./start.sh"'

ensure-dirs:
	mkdir -p $(WORK_DIR) $(DOWNLOADS_DIR)

run-simple: ensure-dirs
	docker run -d \
		--name $(AGENT_NAME) \
		--env-file $(ENV_FILE) \
		--group-add $(HOST_DOCKER_GID) \
		-v /var/run/docker.sock:/var/run/docker.sock \
		-v "$(CONTEXT)":/azp \
		-v $(WORK_DIR):$(WORK_DIR) \
		-v $(DOWNLOADS_DIR):$(DOWNLOADS_DIR) \
		-w /azp \
		$(IMAGE_NAME) /bin/bash -lc 'exec /bin/bash ./start.sh'

logs:
	docker logs -f $(AGENT_NAME)

logs-once:
	- docker logs $(AGENT_NAME)

stop:
	- docker stop $(AGENT_NAME)

start:
	docker start $(AGENT_NAME)

remove:
	- docker rm -f $(AGENT_NAME)

ps:
	docker ps

shell:
	docker exec -it $(AGENT_NAME) bash

gid:
	@echo "Host docker.sock -> $$(ls -l /var/run/docker.sock)"
	@echo "HOST_DOCKER_GID = $(HOST_DOCKER_GID)"
