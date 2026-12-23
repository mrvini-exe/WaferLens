#!/usr/bin/env bash
# Download the ONNX Runtime C++ library (Linux x64, CPU) into third_party/,
# which Git ignores. CMake finds it there; ORT-based targets are skipped without it.
set -euo pipefail
cd "$(dirname "$0")/.."
version=1.31.1
sha256=c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9
name=onnxruntime-linux-x64-$version
target=third_party/onnxruntime
if [[ -f $target/VERSION_NUMBER && $(<"$target/VERSION_NUMBER") == "$version" ]]; then
  echo "ONNX Runtime $version is already in $target"
  exit 0
fi
mkdir -p third_party
work=$(mktemp -d -p third_party)  # not /tmp, which is often a small RAM disk
trap 'rm -rf "$work"' EXIT
curl -fL --retry 3 -o "$work/ort.tgz" \
  "https://github.com/microsoft/onnxruntime/releases/download/v$version/$name.tgz"
echo "$sha256  $work/ort.tgz" | sha256sum --check --quiet
tar -xzf "$work/ort.tgz" -C "$work"
rm -rf "$target"
mv "$work/$name" "$target"
echo "installed ONNX Runtime $version in $target"
