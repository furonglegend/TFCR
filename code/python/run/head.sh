PIDF=/97/fr/tracealloc/queue/running/$(basename "$0").pid
echo $$ > "$PIDF"
trap 'rm -f "$PIDF"' EXIT
