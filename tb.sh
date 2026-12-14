#!/bin/bash
# TensorBoard de todos los runs -> abrir http://127.0.0.1:6006 en Windows
cd "$(dirname "$0")" && exec uv run tensorboard --logdir outputs/runs --host 127.0.0.1 --port 6006
