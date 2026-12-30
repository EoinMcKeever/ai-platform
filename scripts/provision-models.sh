#!/usr/bin/env bash

set -euo pipefail

MODEL_FILE="${MODEL_FILE:-config/models.txt}"

if [[ ! -f "$MODEL_FILE" ]]; then
    echo "Model configuration file not found: $MODEL_FILE"
    exit 1
fi

echo "Checking Ollama availability..."

docker compose exec -T ollama ollama list > /dev/null

echo "Starting model provisioning..."

while IFS= read -r model <&3 || [[ -n "$model" ]]; do

    [[ -z "$model" || "$model" == \#* ]] && continue

    echo "Checking model: $model"

    if docker compose exec -T ollama ollama show "$model" \
        > /dev/null 2>&1; then

        echo "Already installed: $model"

    else

        echo "Downloading model: $model"

        docker compose exec -T ollama ollama pull "$model"

        docker compose exec -T ollama ollama show "$model" \
            > /dev/null

        echo "Successfully installed: $model"

    fi

done 3< "$MODEL_FILE"

echo "Model provisioning complete."

docker compose exec -T ollama ollama list