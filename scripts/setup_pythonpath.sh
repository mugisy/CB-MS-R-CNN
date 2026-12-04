#!/usr/bin/env bash
# Make the custom modules (copy-paste transform, optionally the loss) importable.
export PYTHONPATH="$PYTHONPATH:$(pwd)/configs/sidewalk"
echo "PYTHONPATH += $(pwd)/configs/sidewalk"