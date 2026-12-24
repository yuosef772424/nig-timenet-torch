#!/usr/bin/env bash
# Run once in Termux:  bash install.sh
set -e
cd "$(dirname "$0")"
if command -v pkg >/dev/null; then
  pkg update -y
  pkg install -y libc++ openssl python python-numpy
fi
chmod +x xs
./xs check
echo "جاهز. شغّل:  ./xs"
