#!/usr/bin/env bash
# Runs the whole lab in order and commits each raw log right after its task finishes.
# Total runtime: ~100+ minutes. Keep the laptop plugged in and awake; close heavy apps.
set -euo pipefail
cd "$(dirname "$0")"

[ -d .git ] || git init
git add labutil.py task1_mc.py task2_membw.py task3_serial_dom.py task4_nbody_weak.py \
        verify_gustafson.py run_all.sh README.md .gitignore
git commit -m "Add weak-scaling benchmark suite and verifier" || echo "(scripts already committed)"

for script in task1_mc task2_membw task3_serial_dom task4_nbody_weak; do
  task="${script%%_*}"
  python3 "$script.py"
  git add "logs/$task.jsonl"
  git commit -m "$task: raw kernel telemetry and timings ($(date '+%Y-%m-%d %H:%M:%S'))"
done

python3 verify_gustafson.py | tee RESULTS.txt
git add RESULTS.txt
git commit -m "Add RESULTS.txt (verify_gustafson.py stdout)"
echo "All done. Add a remote and push:  git remote add origin <url> && git push -u origin HEAD"
