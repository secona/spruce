#!/usr/bin/env bash

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

modules=(
  "exec.plot"
  "exec.plot_ncu"
  "jit.plot"
  "tile_count.plot"
)

declare -A exit_codes
overall_status=0

for mod in "${modules[@]}"; do
  echo "--- $mod ---"
  python3 -m "$mod"
  rc=$?
  exit_codes["$mod"]=$rc

  if [ "$rc" -ne 0 ]; then
    overall_status=1
  fi
done

echo
echo "=== Summary ==="
for mod in "${modules[@]}"; do
  printf "%-18s : %d\n" "$mod" "${exit_codes[$mod]}"
done

exit "$overall_status"
