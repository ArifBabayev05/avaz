# source this: exports KAGGLE_API_TOKEN from ~/.kaggle/kaggle.json for the Kaggle CLI 2.x
export KAGGLE_API_TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/.kaggle/kaggle.json'))['key'])")
export KAGGLE_USERNAME=arifbabayev0520025
