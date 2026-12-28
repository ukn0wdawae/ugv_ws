#!/usr/bin/env bash
# Run in ugv-gazebo after collection, with the real B0 checkpoint in checkpoints/.
set -eo pipefail
cd "$(dirname "$0")"
python_ml="${ML_PYTHON:-../.venv_ml/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
model=segformer_b0_gazebo_4world
mkdir -p engines reports/sim_adaptation
"$python_ml" -m offroad_ml.sim_data.evaluate_sim --sanity-only
"$python_ml" -u -m offroad_ml.sim_data.fine_tune_sim "$@"
"$python_ml" -m offroad_ml.deploy.export_onnx --checkpoint "checkpoints/$model.pth" \
    --output "engines/$model.onnx" --parity-provider cpu --report-json "engines/$model.onnx_report.json"
"$python_ml" -m offroad_ml.deploy.build_tensorrt --onnx "engines/$model.onnx" --precision fp16 \
    --timing-cache engines/trt_timing.cache --report-json "engines/$model.trt_report.json"
"$python_ml" -m offroad_ml.sim_data.evaluate_sim
