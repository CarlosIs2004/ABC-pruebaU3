import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Cargar Datos
data = pd.read_csv('datos_espe.csv', header=None)
X = data.iloc[:, :-1].values  # Las 63 coordenadas
y = data.iloc[:, -1].values   # La letra (etiqueta)

# 2. Codificar Etiquetas (A, B, C... -> 0, 1, 2...)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)

# Guardar el encoder para usarlo en el script final
with open('encoder_espe.pkl', 'wb') as f:
    pickle.dump(encoder, f)

# 3. Dividir Dataset (80% entrenamiento, 20% prueba)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Convertir a Tensores de PyTorch
X_train = torch.FloatTensor(X_train)
y_train = torch.LongTensor(y_train)
X_test = torch.FloatTensor(X_test)
y_test = torch.LongTensor(y_test)

# 4. Definir la Red Neuronal (MLP - Perceptrón Multicapa)
class ESPEModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ESPEModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

model = ESPEModel(63, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 5. Entrenamiento
print(f"Entrenando con {len(encoder.classes_)} clases: {encoder.classes_}")
for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 10 == 0:
        print(f'Época [{epoch+1}/100], Perdida: {loss.item():.4f}')

# 6. Guardar el modelo
torch.save(model.state_dict(), 'modelo_espe.pth')
print("¡Modelo guardado como 'modelo_espe.pth'!")