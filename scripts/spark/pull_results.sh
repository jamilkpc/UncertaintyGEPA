#!/usr/bin/env bash
# Copia o /out de cada Spark (o volume /dstack-cache/gepa-final do host) para paper_materials/spark_shards/,
# um pacote por shard, e desempacota em shard<k>/. So le.
#   SSH_CONFIG=~/ssh_sparks.conf bash scripts/spark/pull_results.sh 0:spark-a 1:spark-b ...
# Cada argumento e <shard>:<host>, com <host> definido no SSH_CONFIG (usuario dstack, chave do dstack). A chave
# so e aceita enquanto houver um run seu naquele host, entao copie antes de parar os runs.
# O container nao tem rsync e o link pode ser lento (NetBird): tar + xz direto do host, todos em paralelo
# (~11 MB por shard em vez de ~100 MB). Depois junte com scripts/spark/merge_shards.py.
set -uo pipefail
cd "$(dirname "$0")/../.."
D=paper_materials/spark_shards; mkdir -p "$D"
for arg in "$@"; do
  k=${arg%%:*}; h=${arg#*:}
  ( n=$(ssh -F "$SSH_CONFIG" "$h" 'find /dstack-cache/gepa-final -type f | wc -l')
    if ssh -F "$SSH_CONFIG" -o ServerAliveInterval=30 "$h" 'tar -C /dstack-cache/gepa-final -cf - . | xz -6' > "$D/shard$k.tar.xz.part" \
       && mv "$D/shard$k.tar.xz.part" "$D/shard$k.tar.xz" && xz -t "$D/shard$k.tar.xz"; then
      mkdir -p "$D/shard$k" && tar -C "$D/shard$k" -xJf "$D/shard$k.tar.xz"
      echo "shard $k: remoto $n arquivos, local $(find "$D/shard$k" -type f | wc -l | tr -d ' ')"
    else echo "shard $k: FALHOU (rode de novo so este)"; fi ) &
done
wait
