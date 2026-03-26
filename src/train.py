import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from src.models.transformer import TemporalTransformer
from sklearn.model_selection import train_test_split

def train_model(data_path='data/inflammation_data.csv', epochs=10, batch_size=16):
    df = pd.read_csv(data_path)
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    # Use only 10 days for prediction to speed up
    X = X[:, :240] 
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Reshape for Transformer (seq_len, batch, input_dim)
    # X_train is (80, 480) -> (480, 80, 1)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).T.unsqueeze(-1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).T.unsqueeze(-1)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)
    
    dataset = TensorDataset(X_train_t.transpose(0, 1), y_train_t)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = TemporalTransformer(input_dim=1)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Training Temporal Transformer...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in dataloader:
            # batch_X is (batch, seq_len, 1) -> (seq_len, batch, 1)
            batch_X = batch_X.transpose(0, 1)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
            
    # Save model
    torch.save(model.state_dict(), 'src/models/transformer_model.pth')
    print("Model saved to src/models/transformer_model.pth")
    
    # Evaluation
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        test_preds = (test_outputs > 0.5).float()
        accuracy = (test_preds == y_test_t).float().mean()
        print(f"Test Accuracy: {accuracy.item():.4f}")

if __name__ == "__main__":
    train_model()
