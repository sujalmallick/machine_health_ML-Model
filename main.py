# train_rf_final.py
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# BASE DIRECTORY
BASE_DIR = os.path.join(os.path.dirname(__file__), "new_data")


# Folder names inside BASE_DIR
HEALTHY_DIR = os.path.join(BASE_DIR, "Healthy")
BROKEN_DIR  = os.path.join(BASE_DIR, "Broken")

WINDOW_LEN = 1000
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)



def list_files():
    """
    Returns list of: (file_path, label, load)
    filename pattern: b_signal_0001.csv OR h_signal_0020.csv
    """
    files = []
    for d in (HEALTHY_DIR, BROKEN_DIR):
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".csv"):
                continue

            path = os.path.join(d, fn)

            # state detection: first letter of filename
            state = fn[0].lower()   # 'b' or 'h'

            # extract load number if exists → signal_XXXX
            try:
                load = int(fn.split('_')[-1].split('.')[0])
            except:
                load = 0

            files.append((path, state, load))

    return files


def time_features(x):
    return {
        'mean': np.mean(x),
        'std': np.std(x),
        'rms': np.sqrt(np.mean(x**2)),
        'ptp': np.max(x) - np.min(x),
        'kurt': stats.kurtosis(x, fisher=True, bias=False),
        'skew': stats.skew(x, bias=False),
        'moment2': stats.moment(x, moment=2)
    }


def freq_features(x, fs=30):
    yf = np.abs(rfft(x))
    xf = rfftfreq(len(x), 1/fs)

    if yf.size == 0:
        return {'dom_freq': 0.0, 'spec_energy': 0.0}

    dom_freq = xf[np.argmax(yf)]
    spec_energy = np.sum(yf**2)
    return {'dom_freq': float(dom_freq), 'spec_energy': float(spec_energy)}


rows = []
labels = []

for path, state, load in list_files():
    df = pd.read_csv(path)

    # sensors a1, a2, a3, a4
    for sensor in ['a1', 'a2', 'a3', 'a4']:
        vals = df[sensor].values
        n_chunks = vals.shape[0] // WINDOW_LEN

        for i in range(n_chunks):
            chunk = vals[i*WINDOW_LEN : (i+1)*WINDOW_LEN]

            td = time_features(chunk)
            fd = freq_features(chunk)

            row = {
                'sensor_a1': 1 if sensor=='a1' else 0,
                'sensor_a2': 1 if sensor=='a2' else 0,
                'sensor_a3': 1 if sensor=='a3' else 0,
                'sensor_a4': 1 if sensor=='a4' else 0,
                'load': load,

                'mean': td['mean'],
                'std': td['std'],
                'rms': td['rms'],
                'ptp': td['ptp'],
                'kurt': td['kurt'],
                'skew': td['skew'],
                'moment2': td['moment2'],
                'dom_freq': fd['dom_freq'],
                'spec_energy': fd['spec_energy']
            }

            rows.append(row)
            labels.append(1 if state == 'b' else 0)  # 1 = broken, 0 = healthy

df_feat = pd.DataFrame(rows)

X = df_feat.values.astype(float)
y = np.array(labels, dtype=int)

print("Dataset shape:", X.shape, y.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.8, random_state=RANDOM_STATE, stratify=y
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(X_train, y_train)


y_pred = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


PLOT_SENSOR = 'a2'
example = {'h': None, 'b': None}

for path, state, load in list_files():
    df = pd.read_csv(path)
    if PLOT_SENSOR not in df.columns:
        continue
    vals = df[PLOT_SENSOR].values
    if vals.shape[0] >= WINDOW_LEN and example[state] is None:
        example[state] = vals[:WINDOW_LEN].copy()
    if example['h'] is not None and example['b'] is not None:
        break

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# Healthy
ax = axes[0,0]
if example['h'] is not None:
    ax.plot(example['h'], linewidth=0.7)
    ax.set_title(f"Healthy waveform - {PLOT_SENSOR}")

# Broken
ax = axes[0,1]
if example['b'] is not None:
    ax.plot(example['b'], linewidth=0.7, color='tab:orange')
    ax.set_title(f"Broken waveform - {PLOT_SENSOR}")

# Spectrogram
ax = axes[1,0]
spec_src = example['b'] if example['b'] is not None else example['h']
if spec_src is not None:
    f, t, Sxx = signal.spectrogram(spec_src, fs=30, nperseg=256, noverlap=128)
    ax.pcolormesh(t, f, np.log1p(Sxx), shading='auto')
    ax.set_title("Spectrogram (log scale)")

# Feature importances
ax = axes[1,1]
feat_names = df_feat.columns.tolist()
importances = rf.feature_importances_
top = np.argsort(importances)[-5:]
ax.barh([feat_names[i] for i in top], importances[top])
ax.set_title("Top-5 Feature Importances")

plt.tight_layout()
plt.show()
