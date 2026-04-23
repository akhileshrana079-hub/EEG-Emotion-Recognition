import numpy as np
import pickle
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- STEP 1: LOAD POSITIONS ----------------
import math

def load_positions(file_path):
    positions = []

    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()

            # skip empty lines
            if len(parts) == 0:
                continue

            nums = []
            for p in parts:
                try:
                    nums.append(float(p))
                except:
                    continue

            if len(nums) < 2:
                continue

            a, b = nums[-2], nums[-1]

            # detect angle-radius vs x-y
            if abs(a) > 1:
                angle = a
                radius = b
                x = radius * math.cos(math.radians(angle))
                y = radius * math.sin(math.radians(angle))
            else:
                x = a
                y = b

            positions.append((x, y))

    return positions


# ---------------- STEP 2: MAP TO GRID ----------------
def map_to_grid(eeg_sample, positions):
    grid = np.zeros((9, 9))
    count = np.zeros((9, 9))

    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    for i, (x, y) in enumerate(positions):
        xi = int((x - min_x) / (max_x - min_x) * 8)
        yi = int((y - min_y) / (max_y - min_y) * 8)

        xi = max(0, min(8, xi))
        yi = max(0, min(8, yi))

        grid[xi][yi] += eeg_sample[i]
        count[xi][yi] += 1

    for i in range(9):
        for j in range(9):
            if count[i][j] > 0:
                grid[i][j] /= count[i][j]

    return grid


# ---------------- STEP 3: LOAD DATA ----------------
data_npz = np.load("EEG_DE_features/1_123.npz", allow_pickle=True)

data = pickle.loads(data_npz["data"])
labels = pickle.loads(data_npz["label"])

print("Total trials:", len(data))


# ---------------- STEP 4: TAKE ONE TRIAL ----------------
trial = data[0]  # shape (18, 310)

trial = trial.reshape(trial.shape[0], 5, 62)
print("Reshaped trial:", trial.shape)




# ---------------- STEP 5: LOAD POSITIONS ----------------
positions = load_positions("channel_62_pos.locs")

print("Positions loaded:", len(positions))
print("First 5:", positions[:5])


# ---------------- STEP 6: CONVERT FULL TRIAL ----------------
all_grids = []

for t in range(trial.shape[0]):   # time steps
    band_grids = []

    for b in range(5):           # 5 frequency bands
        sample = trial[t][b]
        grid = map_to_grid(sample, positions)
        band_grids.append(grid)

    all_grids.append(band_grids)

all_grids = np.array(all_grids)

print("Final data shape:", all_grids.shape)


# ---------------- STEP 7: PREPARE FOR MODEL ----------------
X = torch.tensor(all_grids, dtype=torch.float32)
y = torch.tensor(labels[0], dtype=torch.long)

print("X:", X.shape)
print("y:", y.shape)


# ---------------- STEP 8: CNN MODEL ----------------
class EEG_CNN(nn.Module):
    def __init__(self):
        super(EEG_CNN, self).__init__()

        self.conv1 = nn.Conv2d(5, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)

        self.fc1 = nn.Linear(32 * 9 * 9, 64)
        self.fc2 = nn.Linear(64, 5)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ---------------- STEP 9: TRAIN ----------------
model = EEG_CNN()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10

for epoch in range(epochs):
    optimizer.zero_grad()

    outputs = model(X)
    loss = criterion(outputs, y)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")


# ---------------- STEP 10: PREDICTION ----------------
with torch.no_grad():
    preds = torch.argmax(model(X), dim=1)

print("Predictions:", preds[:10])
print("Actual:", y[:10])

