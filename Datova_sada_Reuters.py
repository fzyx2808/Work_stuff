import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from keras.datasets import reuters

(train_data, train_labels),(test_data, test_labels) = reuters.load_data(num_words=10000)
#print(train_labels.shape)

#==================================
# Příprava dat
#==================================

word_index = reuters.get_word_index()

seznam =[]

for (key, value) in word_index.items(): # Metoda items() v Pythonu patří slovníkům (dict) a vrací všechny dvojice klíč–hodnota jako n-tice (klíč, hodnota).
    seznam.append((value, key))
reversed = dict(seznam)

odkodovani =" ".join([reversed.get(i-3,"?") for i in train_data[0]])

#Vektorizace
#==========================

def vektorizace(sekvence, dimenze =10000):
    vysledek = torch.zeros(len(sekvence), dimenze)
    for i, recenze in enumerate(sekvence):
        vysledek[i, recenze] = 1.0
    return vysledek

x_train_vektorizace = vektorizace(train_data)
x_test_vektorizace = vektorizace(test_data)


def sparse_to_categorical(labels, num_classes = 46):
    vysledek = torch.zeros(len(labels), num_classes)
    for i, label in enumerate(labels):
        vysledek[i,label] = 1.0 
    return vysledek


y_train_sparse = torch.tensor(train_labels, dtype=torch.long) # crossEntropy má toto ráda
y_test_sparse  = torch.tensor(test_labels,  dtype=torch.long)

#Síť=========================

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10000, 64)
        self.fc2 = nn.Linear(64,64)
        self.fc3 = nn.Linear(64,46)

    def forward(self,x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = NeuralNetwork()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss(reduction='mean') # PyTorchová nn.CrossEntropyLoss je ve výchozím stavu ta „sparse“ varianta, očekává indexy a tedy nemužeme použít one_hot_

def accuracy(logity,y): #Logity jsou surová čísla, která vyjdou z poslední vrstvy sítě
    predikce = logity.argmax(dim=1) # Při argmax(dim=1) hledáš nejvyšší hodnotu v každém řádku,
    return (predikce == y).float().mean().item() #.float Ten převede booleovské hodnoty na desetinná čísla.

def top_k_accuracy(logity, y, k=3):
    top_k = logity.topk(k, dim=1).indices        
    trefa = (top_k == y.unsqueeze(1)).any(dim=1) 
    return trefa.float().mean().item()


#Validační data===============
x_val = x_train_vektorizace[:1000]
zbytek_x_train = x_train_vektorizace[1000:]
y_val = y_train_sparse[:1000]
zbytek_y_train = y_train_sparse[1000:]

#Trenovani,           
# TensorDataset je obal, který spojí vstupy a štítky dohromady
Train_loader = DataLoader(TensorDataset(zbytek_x_train,zbytek_y_train), batch_size=512, shuffle=True)
Validation_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=512)

for epocha in range(30):
    
    model.train()
    for x,y in Train_loader:
        optimizer.zero_grad()
        y_pred = model(x)
        loss = loss_fn(y_pred, y)
        loss.backward()
        optimizer.step()

    model.eval()
    soucet_loss, spravne, celkem = 0.0, 0.0, 0.0
    with torch.no_grad():
        for x,y in Validation_loader:
            y_pred = model(x)
            soucet_loss += loss_fn(y_pred,y).item() * x.size(0)
            spravne += (y_pred.argmax(dim=1) == y).sum().item() # sum spočítá shody
            celkem += x.size(0)

        print(f"Epocha {epocha+1:2d} | 📉 val loss: {soucet_loss/celkem:.2%} "
        f"| 🎯 val acc: {spravne/celkem:.2%}")

        val_chyba = soucet_loss / celkem
        val_presnost = spravne / celkem  

print(f"📉 Celková chyba na validačních datech:   {val_chyba:.2%}")
print(f"🎯 Celková přesnost na validačních datech: {val_presnost:.2%}")

#=============================
#Finální testovani
#=============================
test_loader = DataLoader(TensorDataset(x_test_vektorizace, y_test_sparse), batch_size = 512)

model.eval()
spravne, celkem = 0.0, 0.0
with torch.no_grad():
    y_pred = model(x)
    predikce = y_pred.argmax(dim=1)
    spravne += (predikce ==y).sum().item()
    celkem += x.size(0)

uspesnost = spravne / celkem
print(f"🎯 Finální úspěšnost sítě na testovacích datech je {uspesnost:.2%}")