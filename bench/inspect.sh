set -x
B=https://huggingface.co/datasets/tencent/HY3D-Bench/resolve/main/full/test
for d in water_tight_meshes sample_points images; do
  echo "=== $d"
  curl -sL "$B/$d/chunk_1263.tar.gz" | head -c 80000000 | tar tzvf - 2>/dev/null | head -40
done
