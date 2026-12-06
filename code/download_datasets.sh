#!/usr/bin/env bash
# Download the candidate datasets for Aim A from the public CELLxGENE Census
# (release 2025-11-10). Files are AnnData .h5ad with raw counts and author labels.
# Usage: bash download_datasets.sh [target_dir]   (about 30 GB in total; pick what you need)
set -euo pipefail
DIR=${1:-data}; mkdir -p "$DIR"
BASE=https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2025-11-10/h5ads
declare -A IDS=(
  [kidney_sc_v1.5]=dea717d4-7bc0-4e46-950f-fd7e1cc8df7d      # 1.8 GB
  [kidney_sn_v1.5]=a12ccb9b-4fbe-457d-8590-ac78053259ef      # 3.0 GB
  [hao_cite_pbmc]=ed5d841d-6346-47d4-ab2f-7119ad7e3a35       # 2.6 GB
  [stephenson_covid_pbmc]=c7775e88-49bf-4ba2-a03b-93f00447c958
  [lupus_pbmc]=218acb0f-9f2f-4f76-b90b-15a4b7c7f629
  [hlca_full]=9f222629-9e39-47d0-b83f-e08d610c7479
  [aida_v2]=c838aec3-03ef-4398-b882-0e3912abfff0
  [islet_t2d]=e51bae9a-c747-4b64-904a-4da7cda218ab           # 5.9 GB
  [retina_sc]=be41a86a-b606-4b1c-8055-32f334898775
  [retina_sn_adult]=0129dbd9-a7d3-4f6b-96b9-1da155a93748
)
for name in "${!IDS[@]}"; do
  echo "downloading $name"; curl -fL -C - -o "$DIR/$name.h5ad" "$BASE/${IDS[$name]}.h5ad"
done
