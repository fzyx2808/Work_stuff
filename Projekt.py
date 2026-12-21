from pathlib import Path
from typing import Any
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer #	Převádí text na čísla
from sklearn.preprocessing import MultiLabelBinarizer       # 	Převádí kategorie na binární hodnoty
from torch.utils.data import Dataset, DataLoader
import tqdm

EMOTIONS = [
    'admiration', 'amusement', 'anger', 'annoyance',
    'approval', 'caring', 'confusion', 'curiosity',
    'desire', 'disappointment', 'disapproval', 'disgust',
    'embarrassment', 'excitement', 'fear', 'gratitude',
    'grief', 'joy', 'love', 'nervousness',
    'optimism', 'pride', 'realization', 'relief',
    'remorse', 'sadness', 'surprise', 'neutral',
]
# ============================================================
# 1. HYPERPARAMETRY NEURONOVÉ SÍTĚ
# ============================================================

class HyperParameters:
    def __init__(self):
        self.input_size = 5000
        self.hidden_one = 256
        self.hidden_two = 128
        #self.hidden_final = 28
        self.output_size = 28

        self.learning_rate = 0.001
        self.batch_size = 64
        self.epochs = 15
        self.dropout = 0.3 # Nastavuje pravděpodobnost dočasného vynulování jednotlivých aktivací neuronů během trénování na 30%, kvůli overfitting
        self.patient = 3

parameters = HyperParameters()

class DataPreparation:
    def __init__(self, parameters):
        self.parameters = parameters
        self.data_path = Path(__file__).resolve().parent / "Data"
        
        self.Vectorizer =TfidfVectorizer(max_features=5000,
                            lowercase = True,
                            ngram_range=(1,2),
                            dtype=np.float32)

        self.mlb = MultiLabelBinarizer(classes=range(parameters.output_size))

    def load_data(self):
        self.train_data = pd.read_parquet(self.data_path / "train.parquet")
        self.validation_data = pd.read_parquet(self.data_path / "validation.parquet")

    def prepare_data(self):

        X_train = self.train_data["text"]
        X_val = self.validation_data["text"]
        y_train = self.train_data["labels"]
        y_val = self.validation_data["labels"]

        self.X_train_V = self.Vectorizer.fit_transform(X_train)
        self.X_val_V = self.Vectorizer.transform(X_val)

        self.y_train_v = np.asarray(self.mlb.fit_transform(y_train), dtype=np.float32)
        self.y_val_v = np.asarray(self.mlb.transform(y_val), dtype=np.float32)

        self.parameters.input_size = self.X_train_V.shape[1]

class EmotionDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = torch.tensor(y, dtype = torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index): # Jejím účelem je získat jeden konkrétní trénovací vzorek a jeho odpovídající cílové hodnoty.
        x = self.x[index:index + 1]
        x = x.toarray()
        x = x.flatten()

        y = self.y[index]
        return x,y 

# ============================================================
# 4. ARCHITEKTURA NEURONOVÉ SÍTĚ
# ============================================================

class NeuralNetwork(nn.Module):
    def __init__(self, parameters):
        super().__init__()

        self.layer1 = nn.Linear(parameters.input_size, parameters.hidden_one)
        self.layer2 = nn.Linear(parameters.hidden_one, parameters.hidden_two)
        self.layer3 = nn.Linear(parameters.hidden_two, parameters.output_size)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(parameters.dropout)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.layer3(x)
        return x

class Trainer:
    def __init__(self, model, parameters):
        self.parameters = parameters
        self.model = model
        self.error_function = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr = parameters.learning_rate)
        self.train_losses = []
        self.val_losses = []

        #self.threshold = 0.5  #Nastavuje rozhodovací hranici pro převod pravděpodobností na binární predikce.
        self.model_path = Path(__file__).resolve().parent / "best_model.pt"

    def train_epoch(self, train_loader):
        total_loss = 0

        self.model.train()
        for x_batch, y_batch in tqdm.tqdm(train_loader, desc="Training"):
            self.optimizer.zero_grad()
            predictions = self.model(x_batch)
            loss = self.error_function(predictions, y_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        total_loss = 0
        all_predictions = []
        all_labels = []

        self.model.eval()
        with torch.no_grad():
            for x_batch, y_batch in tqdm.tqdm(val_loader, desc="Validation"):
                predictions = self.model(x_batch)
                loss = self.error_function(predictions, y_batch)
                total_loss += loss.item() * x_batch.size(0)

                probabilities = torch.sigmoid(predictions)
                all_predictions.append(probabilities.cpu().numpy())
                all_labels.append(y_batch.cpu().numpy())

        average_loss = total_loss / len(val_loader.dataset)
        predictions = np.concatenate(all_predictions)
        labels = np.concatenate(all_labels)

        return average_loss, predictions, labels

    def fit(self, train_loader, val_loader):
        best_val_loss = float('inf')
        for epoch in range(self.parameters.epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, predictions, labels = self.validate(val_loader)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.model_path)

            print(f"Epoch {epoch+1}/{self.parameters.epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        self.model.load_state_dict(
            torch.load(
                self.model_path,
                map_location=next(self.model.parameters()).device,
                weights_only=True
            )
        )

def emotion_names(row):
    return ", ".join(EMOTIONS[i] for i in np.flatnonzero(row)) or "žádná"

def show_results(texts, labels, probs, threshold, split):

    
    predictions = probs >= threshold
    correct_answers = 0
    total_answers = len(labels)

    correct_emotions = []
    predicted_emotions = []
    answers = []

    for i in range(total_answers):

        correct = emotion_names(labels[i])
        predicted = emotion_names(predictions[i])

        correct_emotions.append(correct)
        predicted_emotions.append(predicted)

        if np.array_equal(predictions[i], labels[i]):
            correct_answers += 1
            answers.append("Ano")
        else:
            answers.append("Ne")

    accuracy = correct_answers / total_answers * 100

    score = f1_score(
        labels,
        predictions,
        average="micro",
        zero_division=0
    )

    print("\nVÝSLEDKY NEURONOVÉ SÍTĚ")
    print("Dataset:", split)
    print("Celkový počet odpovědí:", total_answers)
    print("Správné odpovědi:", correct_answers)
    print("Špatné odpovědi:", total_answers - correct_answers)
    print(f"Úspěšnost: {accuracy:.2f} %")
    print(f"Micro F1: {score:.2%}")

    results = pd.DataFrame()

    results["Text"] = texts.to_list()
    results["Správné emoce"] = correct_emotions
    results["Předpověď"] = predicted_emotions
    results["Přesná shoda"] = answers

    print("\nUKÁZKA ODPOVĚDÍ")

    for i in range(min(5, total_answers)):
        print("\nText:", texts.iloc[i])
        print("Správná odpověď:", correct_emotions[i])
        print("Odpověď sítě:", predicted_emotions[i])
        print("Správně:", answers[i])

    path = Path(__file__).parent / "vysledky.csv"

    results.to_csv(
        path,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    print("\nVýsledky byly uloženy do:", path)
if __name__ == "__main__":
    torch.manual_seed(42)
    params = HyperParameters()
    data = DataPreparation(params)
    data.load_data()
    data.prepare_data()

    train_dataset = EmotionDataset(data.X_train_V, data.y_train_v)
    val_dataset = EmotionDataset(data.X_val_V, data.y_val_v)
    train_loader = DataLoader(train_dataset, batch_size=params.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=params.batch_size, shuffle=False)

    trainer = Trainer(NeuralNetwork(params), params)
    trainer.fit(train_loader, val_loader)

    _, probs, labels = trainer.validate(val_loader)
    threshold = max(
        np.arange(1, 20) / 20,
        key=lambda t: f1_score(labels, probs >= t, average="micro", zero_division=0)
    )

    test_path = data.data_path / "test.parquet"
    if test_path.exists():
        test = pd.read_parquet(test_path)
        test_dataset = EmotionDataset(
            data.Vectorizer.transform(test["text"]),
            data.mlb.transform(test["labels"])
        )
        test_loader = DataLoader(test_dataset, batch_size=params.batch_size, shuffle=False)
        _, probs, labels = trainer.validate(test_loader)
        show_results(test["text"], labels, probs, threshold, "TEST")
    else:
        print("Chybí test.parquet. Výsledky pocházejí z validace použité k ladění.")
        show_results(data.validation_data["text"], labels, probs, threshold, "VALIDACE")
