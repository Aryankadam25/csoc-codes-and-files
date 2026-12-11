import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import time
import tracemalloc
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix , ConfusionMatrixDisplay



train_df = pd.read_csv('mnist_train.csv')
test_df = pd.read_csv('mnist_test.csv')

# creating the training and testing data
X_train = train_df.drop('label', axis=1).reset_index(drop=True)
y_train = train_df['label'].reset_index(drop=True)
X_test = test_df.drop('label', axis=1).reset_index(drop=True)
y_test = test_df['label'].reset_index(drop=True)

# dropping the columns which have all the values as 0 as they do not contribute to the model

des = X_train.describe()
des.drop('count', inplace=True)
cols = []
for col in des.columns:
    if(des.loc['min', col] == 0 and des.loc['max', col] == 0):
        cols.append(col)
    
X_train.drop(cols, axis=1, inplace=True)
X_test.drop(cols, axis=1, inplace=True)

# min max normalization to scale the data between 0 and 1
X_train = X_train / 255.0
X_test = X_test / 255.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


X_train_np = X_train.to_numpy()
y_train_np = y_train.to_numpy()
X_test_np = X_test.to_numpy()
y_test_np = y_test.to_numpy()

X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32, device=device)
y_train_tensor = torch.tensor(y_train_np, dtype=torch.long, device=device)
X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32, device=device)
y_test_tensor = torch.tensor(y_test_np, dtype=torch.long, device=device)

batch_size = 128

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

class Neural_network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(717, 128)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.layer3 = nn.Linear(64, 10)
    
    def forward(self, X):
        output = self.relu1(self.layer1(X))
        output = self.relu2(self.layer2(output))
        output = self.layer3(output)
        
        return output
    
model = Neural_network().to(device=device)

epochs = 50
learning_rate = 0.01

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

train_loss = []
train_acc = []

start_time = time.time()
tracemalloc.start()

for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    total = 0
    correct = 0
    
    for X_batch, y_batch in train_loader:
        # forward pass
        output = model(X_batch)
        loss = criterion(output, y_batch)
        epoch_loss += loss.item()
        
        # backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        _, predicted = torch.max(output.data, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()
    
    avg_loss = epoch_loss / len(train_loader)
    accuracy = correct / total
    
    train_loss.append(avg_loss)
    train_acc.append(accuracy)
    
    # Optional: Print progress every 10 epochs so you know it's working
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy * 100:.2f}%")
    
end_time = time.time()
current_mem, peak_mem = tracemalloc.get_traced_memory()
tracemalloc.stop()

peak_mem_mb = peak_mem / (1024 * 1024)
total_time = end_time - start_time


print(f"Total Convergence Time: {total_time:.2f} seconds")
print(f"Peak Memory Usage: {peak_mem_mb:.2f} MB")


model.eval()
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    _, test_predictions = torch.max(test_outputs, 1)
    
test_predictions_np = test_predictions.cpu().numpy()
test_accuracy = np.mean(test_predictions_np == y_test_np)
print(f"Final Test Accuracy: {test_accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test_np, test_predictions_np)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
fig1, ax1 = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax1, cmap='Oranges', colorbar=False)
plt.title("Confusion Matrix")

# Convergence Graphs
fig2, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_loss, label='PyTorch Training Loss', color='orange')
axes[0].set_title('Training Loss over Epochs')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Loss')
axes[0].legend()

axes[1].plot(train_acc, label='Training Accuracy', color='red')
axes[1].set_title('PyTorch Accuracy over Epochs')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Accuracy')
axes[1].legend()

# Display the plots (script will pause here until you close the windows)
plt.show()