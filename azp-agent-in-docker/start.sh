#!/bin/bash
set -e

: "${AZP_URL:?Need AZP_URL}"
: "${AZP_TOKEN:?Need AZP_TOKEN}"

echo -n "$AZP_TOKEN" > /azp/.token

rm -rf /azp/agent

echo "Determining matching Azure Pipelines agent..."
PACKAGE_URL=$(curl -sSL \
  -u user:$(cat /azp/.token) \
  "$AZP_URL/_apis/distributedtask/packages/agent?platform=$TARGETARCH&top=1" \
  | jq -r '.value[0].downloadUrl')

echo "Downloading and extracting agent..."
mkdir -p /azp/agent
curl -sSL "$PACKAGE_URL" | tar -xz --unlink --no-same-owner -C /azp/agent

echo "Configuring agent..."
/azp/agent/config.sh --unattended \
  --url "$AZP_URL" \
  --auth pat \
  --token "$(cat /azp/.token)" \
  --pool "${AZP_POOL:-Default}" \
  --agent "${AZP_AGENT_NAME:-$(hostname)}" \
  --work "${AZP_WORK:-_work}" \
  --replace

echo "Ensuring Docker Compose v2 is available..."
export DOCKER_CONFIG="${HOME}/.docker"
mkdir -p "$DOCKER_CONFIG/cli-plugins"
if ! docker compose version >/dev/null 2>&1; then
  ARCH="$(uname -m)"; BIN="docker-compose-linux-x86_64"
  [ "$ARCH" = "aarch64" ] && BIN="docker-compose-linux-aarch64"
  curl -fsSL "https://github.com/docker/compose/releases/download/v2.24.0/$BIN" \
    -o "$DOCKER_CONFIG/cli-plugins/docker-compose"
  chmod +x "$DOCKER_CONFIG/cli-plugins/docker-compose"
fi

if ! command -v docker-compose >/dev/null 2>&1; then
  ln -sf "$DOCKER_CONFIG/cli-plugins/docker-compose" "$HOME/.local/bin/docker-compose" 2>/dev/null || true
  ln -sf "$DOCKER_CONFIG/cli-plugins/docker-compose" "/usr/local/bin/docker-compose" 2>/dev/null || true
fi
docker compose version || true

echo "Running agent..."
exec /azp/agent/run.sh
