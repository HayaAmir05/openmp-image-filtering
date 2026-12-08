#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=Agg OMP_DYNAMIC=FALSE
unset OMP_THREAD_LIMIT
g++ -std=c++17 -O3 -fopenmp -shared -fPIC project/filters.cpp -o project/filters.so
unzip -oq Dataset.zip
(cd project && python3 run.py demo samples/grace_hopper.jpg)
python3 photo.py
if [[ "${1:-demo}" == live ]]; then
    (cd project && python3 -u live.py)
fi
if [[ "${1:-demo}" == report ]]; then
    echo 'Running five rounds. Each printed line gives round, threads (0 = sequential), and filtering seconds.'
    (cd project && python3 -u run.py benchmark ../dataset --passes 40 --repeats 5)
    python3 report.py
    echo 'Your report is ready: Project_Report.pdf'
fi
