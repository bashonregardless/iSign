import os
import math
import numpy as np
import pandas as pd
import io
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import comet_ml

from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from transformers import AutoTokenizer

# Import from our custom modules
from dataset import iSignPoseDataset, collate_poses
from model import PoseTransformer

def evaluate(model, data_loader, criterion, device, tokenizer):
    """Calculates loss and accuracy on a validation set."""
    model.eval()
    total_loss, total_correct, total_tokens = 0, 0, 0
    with torch.no_grad():
        for batch in data_loader:
            pose_data = batch['pose_data'].to(device).permute(1, 0, 2)
            labels = batch['labels'].to(device)
            decoder_input, target_output = labels[:, :-1].permute(1, 0), labels[:, 1:].permute(1, 0)
            
            output = model(pose_data, decoder_input)
            loss = criterion(output.reshape(-1, tokenizer.vocab_size), target_output.reshape(-1))
            total_loss += loss.item()

            preds = output.argmax(dim=-1)
            non_pad_mask = (target_output != tokenizer.pad_token_id)
            total_correct += ((preds == target_output) & non_pad_mask).sum().item()
            total_tokens += non_pad_mask.sum().item()
            
    avg_loss = total_loss / len(data_loader)
    accuracy = total_correct / total_tokens if total_tokens > 0 else 0
    return avg_loss, accuracy

def main():
    # --- [COMET] Initialize the experiment ---
    experiment = comet_ml.Experiment()

    # --- Configuration ---
    SUBSCRIPTION_ID = "b065024f-42bc-42b0-bf52-3a99c638b4a8"
    RESOURCE_GROUP = "rg-iSign-project"
    WORKSPACE_NAME = "mlw-isign"
    DATA_STORE_NAME = "isign_datastore"
    CSV_BLOB_PATH = 'data/iSign_v1.1.csv'
    POSE_FOLDER = "poses"
    ACCOUNT_NAME = "stisigndata"
    CONTAINER_NAME = "isign-data"
    
    # Hyperparameters
    NUM_EPOCHS = 5
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4

    # --- [COMET] Log Hyperparameters ---
    hyper_params = {"learning_rate": LEARNING_RATE, "num_epochs": NUM_EPOCHS, "batch_size": BATCH_SIZE}
    experiment.log_parameters(hyper_params)

    # --- Azure ML Connection ---
    print("📁 Connecting to Azure ML Workspace and Data...")
    credential = DefaultAzureCredential()
    ml_client = MLClient(credential, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)
    datastore = ml_client.datastores.get(DATA_STORE_NAME)
    
    container_client = BlobServiceClient(
        account_url=f"https://{datastore.account_name}.blob.core.windows.net",
        credential=credential
    ).get_container_client(datastore.container_name)

    # --- Data Subsetting ---
    print("📝 Creating data subset...")
    blob_client_instance = container_client.get_blob_client(CSV_BLOB_PATH)
    blob_data = blob_client_instance.download_blob().readall()
    full_df = pd.read_csv(io.BytesIO(blob_data))
    
    full_df.dropna(subset=['text'], inplace=True)
    full_df['video_id'] = full_df['uid'].apply(lambda uid: uid.rsplit('-', 1)[0])
    
    unique_video_ids = full_df['video_id'].unique()
    np.random.shuffle(unique_video_ids)
    split_index = int(len(unique_video_ids) * 0.8)
    train_video_ids, val_video_ids = unique_video_ids[:split_index], unique_video_ids[split_index:]

    train_df = full_df[full_df['video_id'].isin(train_video_ids)].copy()
    val_df = full_df[full_df['video_id'].isin(val_video_ids)].copy()
    print(f"Split created with {len(train_df)} training and {len(val_df)} validation sequences.")

    # --- Training Setup ---
    print("⚙️ Setting up for training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    train_dataset = iSignPoseDataset(train_df, tokenizer, credential, ACCOUNT_NAME, CONTAINER_NAME, POSE_FOLDER)
    val_dataset = iSignPoseDataset(val_df, tokenizer, credential, ACCOUNT_NAME, CONTAINER_NAME, POSE_FOLDER)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_poses)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_poses)

    model = PoseTransformer(num_tokens=tokenizer.vocab_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    CHECKPOINT_DIR = "./outputs/checkpoints"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "isign_transformer_checkpoint.pth")
    start_epoch = 0

    if os.path.exists(CHECKPOINT_PATH):
        print(f"Resuming training from checkpoint: {CHECKPOINT_PATH}")
        checkpoint = torch.load(CHECKPOINT_PATH)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1

    train_losses, val_losses, val_accuracies = [], [], []

    # --- Training Loop ---
    print(f"🔥 Starting training loop on device: {device}...")
    with experiment.train():
        for epoch in range(start_epoch, NUM_EPOCHS):
            model.train()
            epoch_loss = 0
            for i, batch in enumerate(train_loader):
                pose_data, labels = batch['pose_data'].to(device).permute(1, 0, 2), batch['labels'].to(device)
                decoder_input, target_output = labels[:, :-1].permute(1, 0), labels[:, 1:].permute(1, 0)
                optimizer.zero_grad()
                output = model(pose_data, decoder_input)
                loss = criterion(output.reshape(-1, tokenizer.vocab_size), target_output.reshape(-1))
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            val_loss, val_accuracy = evaluate(model, val_loader, criterion, device, tokenizer)
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)

            experiment.log_metrics({"train_loss": avg_train_loss, "val_loss": val_loss, "val_accuracy": val_accuracy}, epoch=epoch + 1)
            
            print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
            print(f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}")

            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict()}, CHECKPOINT_PATH)

    print("✅ Training finished.")

    # --- Final Model Saving ---
    FINAL_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "isign_final_model.pth")
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    experiment.log_asset(FINAL_MODEL_PATH, file_name="isign_final_model.pth")
    print(f"💾 Final model saved to: {FINAL_MODEL_PATH}")

    # --- Plotting Results ---
    epochs_range = range(start_epoch, NUM_EPOCHS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(epochs_range, train_losses, label='Training Loss')
    ax1.plot(epochs_range, val_losses, label='Validation Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax2.plot(epochs_range, val_accuracies, label='Validation Accuracy', color='g')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    experiment.log_figure(figure=fig, figure_name="Training Curves")
    plt.show()

    experiment.end()

if __name__ == "__main__":
    main()
