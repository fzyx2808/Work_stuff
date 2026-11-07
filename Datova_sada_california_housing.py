import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from keras.datasets import california_housing
import numpy as np

torch.manual_seed(42)
(train_data, train_targets), (test_data, test_targets) = california_housing.load_data(version ="small")
#print(train_data.shape[1])
# Takže jedna datová jednotka představuje jednu oblast Kalifornie, která je popsána 8 vstupními proměnnými.
# train_targets je vektor o 480 složkách, kde každá složka je mediánová cena domu v jednom bloku. Složka train_targets[i] patří k bloku popsanému řádkem train_data[i].

#=================================================
# Standardizace pro finální model (Z-score normalization)
#=================================================

Prumer = train_data.mean(axis = 0) # máme celkem 8 pruměrů pro 8 proměnných 
smerodatna_odchylka = train_data.std(axis = 0) 
x_train_normalized =(train_data - Prumer)/smerodatna_odchylka
x_test_normalized = (test_data - Prumer) / smerodatna_odchylka # Neuronová síť se učí chápat data podle určité stupnice. Když jí potom dáme testovací data, musíme zachovat stejnou stupnici.

y_train_normalized = train_targets / 100000
y_test_normalized = test_targets / 100000 

#============================
# Síť
#============================

class NeuralNetwork(nn.Module): # Díky nn.Module, tedy díky této rodičovské třídě můžeme dělat fancy věci, které umí neuronka, je to podvozek auta zvaného NN. 
    def __init__(self, n_in, n_out):
        super().__init__()
        self.fc1 = nn.Linear(n_in,64)
        self.fc2 = nn.Linear(64,64)
        self.fc3 = nn.Linear(64,n_out)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

def giving_model():
    model = NeuralNetwork(n_in=train_data.shape[1], n_out=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss() # ztrátová funkce: střední kvadratická chyba
    return model, optimizer, loss_fn

 

# K-násobná křížová validace
#======================================

k = 4
num_val_examples = len(train_data) // k # // znamená celočíselné dělení.
num_epochs = 50
score =[] # finální val MAE každého foldu
historie_mae = [] # uchovává průběh validační MAE po všech 50 epochách ve všech foldech.

for i in range(k):
    fold_x_val = train_data[i*num_val_examples:(i+1)*num_val_examples]
    fold_y_val = y_train_normalized[i * num_val_examples : (i + 1)*num_val_examples]

    fold_x_train = np.concatenate([train_data[:i * num_val_examples], train_data[(i + 1) * num_val_examples:]], axis=0) # np.concatenate() je funkce z knihovny NumPy, která spojuje několik polí do jednoho.
    
    #x_train[:a]  # Všechno před validací
    #x_train[b:]  # Všechno za validací
    fold_y_train = np.concatenate([y_train_normalized[: i * num_val_examples], y_train_normalized[(i + 1) * num_val_examples :]],axis=0)

    # Validační data nesmějí ovlivnit průměr ani odchylku pro tento fold.
    fold_prumer = fold_x_train.mean(axis=0)
    fold_odchylka = fold_x_train.std(axis=0)
    fold_x_train = (fold_x_train - fold_prumer) / fold_odchylka
    fold_x_val = (fold_x_val - fold_prumer) / fold_odchylka

    X_tr  = torch.tensor(fold_x_train, dtype=torch.float32)
    Y_tr  = torch.tensor(fold_y_train, dtype=torch.float32).reshape(-1, 1)
    X_val = torch.tensor(fold_x_val,   dtype=torch.float32)
    Y_val = torch.tensor(fold_y_val,   dtype=torch.float32).reshape(-1, 1)

    Train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=16, shuffle=True)
    Val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=16)
    model, optimizer, loss_fn = giving_model()
    
    # ---------- Trénink ----------
    mae_v_tomto_foldu = []
    for epoch in range(num_epochs):
        model.train()
        train_soucet_mse, train_celkem = 0.0, 0
        for xb, yb in Train_loader:
            optimizer.zero_grad()
            y_pred = model(xb)
            loss = loss_fn(y_pred, yb)
            loss.backward()
            optimizer.step()
            train_soucet_mse += loss.item() * xb.size(0)
            train_celkem += xb.size(0)

        train_mse = train_soucet_mse / train_celkem

        # ---------- Validace ----------
        model.eval()
        soucet_mse, soucet_mae, celkem = 0.0, 0.0, 0
        with torch.no_grad():
            for xv, yv in Val_loader:
                pred = model(xv)
                soucet_mse += loss_fn(pred, yv).item() * xv.size(0)
                soucet_mae += nn.L1Loss()(pred, yv).item() * xv.size(0)
                celkem += xv.size(0)

        val_mse = soucet_mse / celkem
        val_mae = soucet_mae / celkem
        mae_v_tomto_foldu.append(val_mae)

    historie_mae.append(mae_v_tomto_foldu)
    score.append(val_mae)
    print(f"   ✅ Fold {i + 1} hotov: val MAE = {val_mae:.4f} (≈ {val_mae * 100000:,.0f} $)")       

prumerna_historie = np.mean(historie_mae, axis=0)
nejlepsi_epocha = int(np.argmin(prumerna_historie)) + 1

print(f"Nejnižší průměrná val MAE byla v epoše {nejlepsi_epocha}: "
      f"≈ {prumerna_historie[nejlepsi_epocha - 1] * 100000:,.0f} $")

#======================================
# Finální model: trénink na VŠECH trénovacích datech, test na testu
#======================================
print("\n🎯 FINÁLNÍ MODEL")

X_train_all = torch.tensor(x_train_normalized,dtype=torch.float32)
Y_train_all = torch.tensor(y_train_normalized, dtype=torch.float32).reshape(-1, 1)
X_test = torch.tensor(x_test_normalized,dtype=torch.float32)
Y_test = torch.tensor(y_test_normalized,dtype=torch.float32).reshape(-1, 1)

full_loader = DataLoader(TensorDataset(X_train_all, Y_train_all),batch_size=16,shuffle=True)
final_model, optimizer, loss_fn = giving_model()

for epoch in range(nejlepsi_epocha):
    final_model.train()

    for xb, yb in full_loader:
        optimizer.zero_grad()
        y_pred = final_model(xb)
        loss = loss_fn(y_pred, yb)
        loss.backward()
        optimizer.step()

final_model.eval()
with torch.no_grad():
    test_pred = final_model(X_test)
    test_mse = loss_fn(test_pred, Y_test).item()
    test_mae = nn.L1Loss()(test_pred, Y_test).item()
    test_r2 = 1 - (((Y_test - test_pred) ** 2).sum().item()/((Y_test - Y_test.mean()) ** 2).sum().item())


print("\n🏠 Ukázka předpovědí:")

for j in range(5):
    print(
        f"odhad: {test_pred[j].item() * 100000:>10,.0f} $ "
        f"skutečnost: {Y_test[j].item() * 100000:>10,.0f} $"
    )