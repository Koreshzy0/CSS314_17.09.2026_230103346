#!/usr/bin/env bash
# Runs the whole Karp-Flatt lab in order and commits each raw log right after its task.
# Expected runtime ~2-2.5 h. Keep the Mac plugged in; run as:  caffeinate -i ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

[ -d .git ] || git init
git add kfutil.py task1_gil.py task2_ipc.py task3_shm.py task4_granularity.py verify_lab.py \
        run_all.sh README.md .gitignore
git commit -m "Add Karp-Flatt benchmark suite and verifier" || echo "(scripts already committed)"

for script in task1_gil task2_ipc task3_shm task4_granularity; do
  task="${script%%_*}"
  if git ls-files --error-unmatch "logs/$task.jsonl" >/dev/null 2>&1; then
    echo "== $task already committed, skipping"; continue
  fi
  python3 "$script.py" --fresh
  git add "logs/$task.jsonl"
  git commit -m "$task: raw telemetry and timings ($(date '+%Y-%m-%d %H:%M:%S'))"
done

python3 verify_lab.py | tee RESULTS.txt
git add RESULTS.txt
git commit -m "Add RESULTS.txt (verify_lab.py stdout)"
echo "All done. Push:  git remote add origin <url> && git push -u origin HEAD"
