import numpy as np
import pandas as pd
import time 
import tracemalloc
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

#data preparation
train_df = pd.read_csv('mnist_train.csv')
test_df = pd.read_csv('mnist_test.csv')

# Shuffling the training data
train_df = train_df.sample(frac=1, random_state=42)

# Creating the training and testing data
X_train = train_df.drop('label', axis=1).reset_index(drop=True)
y_train = train_df['label'].reset_index(drop=True)
X_test = test_df.drop('label', axis=1).reset_index(drop=True)
y_test = test_df['label'].reset_index(drop=True)

# Dropping the columns which have all the values as 0

des = X_train.describe()
des.drop('count', inplace=True)
cols = []
for col in des.columns:
    if (des.loc['min', col] == 0 and des.loc['max', col] == 0):
        cols.append(col)
    
X_train.drop(cols, axis=1, inplace=True)
X_test.drop(cols, axis=1, inplace=True)

# Normalization to scale the data between 0 and 1
X_train = X_train / 255.0
X_test = X_test / 255.0

# Convert to NumPy arrays
X_train = X_train.to_numpy()
y_train = y_train.to_numpy()
X_test = X_test.to_numpy()
y_test = y_test.to_numpy()


class layer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs, n_neurons) * np.sqrt(2.0 / n_inputs)
        self.biases = np.zeros((1, n_neurons))
        
    def forward(self, h):
        self.h = h
        self.a = np.dot(self.h, self.weights) + self.biases
        
    def backward(self, grad_a):
        self.grad_weights = np.dot((self.h).T, grad_a) / grad_a.shape[0]
        self.grad_biases = np.mean(grad_a, axis=0, keepdims=True)
        self.grad_h = np.dot(grad_a, (self.weights).T)
        
class ReLU:
    def forward(self, a):
        self.a = a
        self.h = np.maximum(0, self.a)
        
    def relu_derivative(self, x):
        return x > 0  
        
    def backward(self, grad_h):
        self.grad_a = grad_h * self.relu_derivative(self.a)

class Softmax:
    def one_hot(self, y): 
        self.one_hot_y = np.zeros((len(y), 10))
        self.one_hot_y[np.arange(len(y)), y] = 1
        return self.one_hot_y
    
    def forward(self, a, y):
        self.a = a
        max_a = np.max(self.a, axis=1, keepdims=True)
        exp_a = np.exp(self.a - max_a)
        self.h = exp_a / np.sum(exp_a, axis=1, keepdims=True)
        h_clipped = np.clip(self.h, 1e-7, 1 - 1e-7)
        self.correct_confidences = h_clipped[np.arange(len(y)), y]
        self.loss = np.mean(-np.log(self.correct_confidences))

    def backward(self, y):
        self.grad_a = (self.h - self.one_hot(y))
        
def eval(y_hat, y):
    pred = np.argmax(y_hat, axis=1)
    return np.mean(pred == y)


layer1 = layer(717, 128)
relu1 = ReLU()
layer2 = layer(128, 64)
relu2 = ReLU()
layer3 = layer(64, 10)
softmax = Softmax()

epochs = 100
batch_size = 128
learning_rate = 0.01

train_loss = []
train_acc = []

start_time = time.time()
tracemalloc.start()

for epoch in range(epochs):
    idx = np.arange(len(X_train))
    np.random.shuffle(idx)
    X_train_shuffled = X_train[idx]
    y_train_shuffled = y_train[idx]
    epoch_loss = 0
    
    for i in range(len(X_train) // batch_size):
        start_idx = i * batch_size
        end_idx = start_idx + batch_size
        
        X_batch = X_train_shuffled[start_idx:end_idx]
        y_batch = y_train_shuffled[start_idx:end_idx]
        
        # Forward propagation
        layer1.forward(X_batch)
        relu1.forward(layer1.a)
        layer2.forward(relu1.h)
        relu2.forward(layer2.a)
        layer3.forward(relu2.h)
        softmax.forward(layer3.a, y_batch)
        
        epoch_loss += softmax.loss
        
        # Backpropagation
        softmax.backward(y_batch)
        layer3.backward(softmax.grad_a)
        relu2.backward(layer3.grad_h)
        layer2.backward(relu2.grad_a)
        relu1.backward(layer2.grad_h)
        layer1.backward(relu1.grad_a) 
        
        # Update weights
        layer1.weights -= learning_rate * layer1.grad_weights
        layer1.biases -= learning_rate * layer1.grad_biases
        layer2.weights -= learning_rate * layer2.grad_weights
        layer2.biases -= learning_rate * layer2.grad_biases
        layer3.weights -= learning_rate * layer3.grad_weights
        layer3.biases -= learning_rate * layer3.grad_biases 
        
    avg_loss = epoch_loss / (len(X_train) // batch_size)
    
    # Forward pass on whole dataset for calculating accuracy
    layer1.forward(X_train)
    relu1.forward(layer1.a)
    layer2.forward(relu1.h)
    relu2.forward(layer2.a)
    layer3.forward(relu2.h)
    softmax.forward(layer3.a, y_train)
    
    accuracy = eval(softmax.h, y_train)
    train_loss.append(avg_loss)
    train_acc.append(accuracy)
    
    # Print progress every 10 epochs
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}, Accuracy: {accuracy * 100:.2f}%")

end_time = time.time()
current_mem, peak_mem = tracemalloc.get_traced_memory()
tracemalloc.stop()

# Convert bytes to Megabytes (MB)
peak_mem_mb = peak_mem / (1024 * 1024)
total_time = end_time - start_time

print("="*40)
print(f"Total Convergence Time: {total_time:.2f} seconds")
print(f"Peak Memory Usage: {peak_mem_mb:.2f} MB")

#evaluation on testing data
layer1.forward(X_test)
relu1.forward(layer1.a)
layer2.forward(relu1.h)
relu2.forward(layer2.a)
layer3.forward(relu2.h)
softmax.forward(layer3.a, y_test)

test_predictions = np.argmax(softmax.h, axis=1)
test_accuracy = np.mean(test_predictions == y_test)
print(f"Final Test Accuracy: {test_accuracy * 100:.2f}%")

# Plot 1: Confusion Matrix
cm = confusion_matrix(y_test, test_predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

fig1, ax1 = plt.subplots(figsize=(8, 8))
disp.plot(ax=ax1, cmap='Blues', colorbar=False)
plt.title("Confusion Matrix - From Scratch Model")

# Plot 2: Convergence Curves
fig2, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_loss, label='Training Loss', color='blue')
axes[0].set_title('Training Loss over Epochs')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Loss')
axes[0].legend()

axes[1].plot(train_acc, label='Training Accuracy', color='green')
axes[1].set_title('Accuracy over Epochs')
axes[1].set_xlabel('Epochs')
axes[1].set_ylabel('Accuracy')
axes[1].legend()

plt.show()