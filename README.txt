
# Machine Health Monitoring using Sound Analysis

## Setup
1. Extract your `Healthy/` and `Broken/` folders into a folder named `data/` at the project root.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run training:
   ```bash
   python train_model.py
   ```

## Notes
- The script expects data structure:
```
data/
  Healthy/*.csv
  Broken/*.csv
```
- Adjust FS (sample rate) in `train_model.py` if needed.
- Trained model will be saved as `machine_health_model.h5`.
