#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access before submitting compute jobs.
# The script is idempotent and skips files that already exist.
# Estimated total download size: 0.012 GB
# Estimated disk usage after extraction: 0.012 GB

set -e

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

mkdir -p data/downloads/mnist/raw
base_url="https://storage.googleapis.com/cvdf-datasets/mnist"
for file in \
  train-images-idx3-ubyte.gz \
  train-labels-idx1-ubyte.gz \
  t10k-images-idx3-ubyte.gz \
  t10k-labels-idx1-ubyte.gz
do
  [ -e "data/downloads/mnist/raw/${file}" ] || \
    curl -L --fail --retry 3 -o "data/downloads/mnist/raw/${file}" "${base_url}/${file}"
done
