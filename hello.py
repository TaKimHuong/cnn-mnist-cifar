# cnn_mnist_cifar_full.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Dataset MNIST
# -----------------------------
transform_mnist = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset_mnist = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)
trainloader_mnist = torch.utils.data.DataLoader(trainset_mnist, batch_size=64, shuffle=True)

testset_mnist = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)
testloader_mnist = torch.utils.data.DataLoader(testset_mnist, batch_size=64, shuffle=False)

# -----------------------------
# 2️⃣ CNN MNIST
# -----------------------------
class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc1 = nn.Linear(64*5*5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64*5*5)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_mnist = MNIST_CNN()
print("----- MNIST CNN -----")
print(model_mnist)

# -----------------------------
# 3️⃣ Train MNIST (demo 3 epoch)
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_mnist.parameters(), lr=0.001)

epochs_mnist = 3
for epoch in range(epochs_mnist):
    running_loss = 0.0
    for images, labels in trainloader_mnist:
        optimizer.zero_grad()
        outputs = model_mnist(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f'MNIST Epoch {epoch+1}, Loss: {running_loss/len(trainloader_mnist):.4f}')

# -----------------------------
# 4️⃣ Visualize MNIST Conv1 filters (6 filter đầu)
# -----------------------------
filters = model_mnist.conv1.weight.data
plt.figure(figsize=(6,6))
for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(filters[i,0].cpu(), cmap='gray')
    plt.axis('off')
plt.suptitle("MNIST Conv1 Filters (first 6)")
plt.show()

# -----------------------------
# 5️⃣ Tổng số tham số MNIST
# -----------------------------
total_params = sum(p.numel() for p in model_mnist.parameters())
trainable_params = sum(p.numel() for p in model_mnist.parameters() if p.requires_grad)
print(f'MNIST Total parameters: {total_params}')
print(f'MNIST Trainable parameters: {trainable_params}')

# -----------------------------
# 6️⃣ Dataset CIFAR-10
# -----------------------------
transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

trainset_cifar = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cifar)
trainloader_cifar = torch.utils.data.DataLoader(trainset_cifar, batch_size=64, shuffle=True)

testset_cifar = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar)
testloader_cifar = torch.utils.data.DataLoader(testset_cifar, batch_size=64, shuffle=False)

# -----------------------------
# 7️⃣ CNN CIFAR-10
# -----------------------------
class CIFAR10_CNN(nn.Module):
    def __init__(self):
        super(CIFAR10_CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.fc1 = nn.Linear(128*2*2, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128*2*2)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_cifar = CIFAR10_CNN()
print("----- CIFAR-10 CNN -----")
print(model_cifar)

# -----------------------------
# 8️⃣ Train CIFAR-10 (demo 2 epoch)
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_cifar.parameters(), lr=0.001)

epochs_cifar = 2
for epoch in range(epochs_cifar):
    running_loss = 0.0
    for images, labels in trainloader_cifar:
        optimizer.zero_grad()
        outputs = model_cifar(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f'CIFAR-10 Epoch {epoch+1}, Loss: {running_loss/len(trainloader_cifar):.4f}')

# -----------------------------
# 9️⃣ Tổng số tham số CIFAR-10
# -----------------------------
total_params = sum(p.numel() for p in model_cifar.parameters())
trainable_params = sum(p.numel() for p in model_cifar.parameters() if p.requires_grad)
print(f'CIFAR-10 Total parameters: {total_params}')
print(f'CIFAR-10 Trainable parameters: {trainable_params}')

# -----------------------------
# 10️⃣ Visualize CIFAR-10 Conv1 filters (6 filter đầu)
# -----------------------------
filters = model_cifar.conv1.weight.data
plt.figure(figsize=(6,6))
for i in range(6):
    plt.subplot(2,3,i+1)
    # CIFAR-10 có 3 kênh, lấy kênh đầu tiên để hiển thị
    plt.imshow(filters[i,0].cpu(), cmap='gray')
    plt.axis('off')
plt.suptitle("CIFAR-10 Conv1 Filters (first 6)")
plt.show()