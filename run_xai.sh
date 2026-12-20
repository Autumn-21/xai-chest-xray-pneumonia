#!/bin/bash
# Runs Task 2 evaluation and the XAI pipeline (Tasks 3-6) in order.
# LIME prints a progress bar on stderr, which is kept out of its log.
set -e
cd "$(dirname "$0")"
python3 -u 06_compare_models.py > outputs/task2_compare_run.log 2>&1
python3 -u 07_gradcam.py > outputs/xai_gradcam_run.log 2>&1
python3 -u 08_lime.py > outputs/xai_lime_run.log 2> outputs/xai_lime_stderr.log
python3 -u 09_rise.py > outputs/xai_rise_run.log 2>&1
python3 -u 10_compare_xai.py > outputs/xai_compare_run.log 2>&1
echo XAI_DONE >> outputs/xai_compare_run.log
