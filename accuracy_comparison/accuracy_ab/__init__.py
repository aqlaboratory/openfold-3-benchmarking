# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Model-agnostic A/B accuracy comparison of structure predictions.

  schemas.py      prediction manifest and score table (the interfaces between stages)
  categories.py   category definitions (categories/*.yml) and calibration files
  adapters/       a model's output layout -> prediction manifest (of3.py)
  score.py        manifest -> score table, with this repository's OpenStructure/DockQ scripts
  analyze.py      score tables -> per-category outcomes (statistics in stats.py)
  report.py, plots.py, calibrate.py, sensitivity.py
  compare_predictions.py   prediction-vs-prediction agreement (manifests in)
  run.py          running OpenFold3 (OpenFold3-specific)
"""
