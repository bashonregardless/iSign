import os
import io
import torch
import pandas as pd
from torch.utils.data import Dataset
import torch.nn.utils.rnn as rnn_utils
from pose_format import Pose
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

class iSignPoseDataset(Dataset):
    """
    PyTorch Dataset that loads iSign pose data directly from Azure Blob Storage.
    It connects to the storage on initialization and fetches each pose file on-demand.
    """
    def __init__(self, dataframe, tokenizer, credential, account_name, container_name, poses_folder=None, max_len=128):
        self.df = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pose_folder = poses_folder
        self.account_name = account_name
        self.container_name = container_name
        self.credential = credential
        self.container_client = None # Lazy initialization for multiprocessing compatibility

    def _get_container_client(self):
        """Initializes the BlobServiceClient and ContainerClient if they don't exist."""
        if self.container_client is None:
            account_url = f"https://{self.account_name}.blob.core.windows.net"
            blob_service_client = BlobServiceClient(account_url, credential=self.credential)
            self.container_client = blob_service_client.get_container_client(self.container_name)
        return self.container_client

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        uid, text = row['uid'], row['text']
        
        # Ensure text is a string before tokenizing
        tokenized_text = self.tokenizer(str(text), return_tensors="pt", padding="max_length", truncation=True, max_length=self.max_len)
        
        # Construct the full path to the blob in storage
        blob_name = f"{self.pose_folder}/{uid}.pose" if self.pose_folder else f"{uid}.pose"
        
        # Get container client and download the specific blob
        container_client = self._get_container_client()
        blob_client = container_client.get_blob_client(blob_name)
        
        data_buffer = blob_client.download_blob().readall()
        
        # Load pose data from the in-memory buffer
        p = Pose.read(data_buffer)

        # Reshape pose data into (frames, features)
        pose_tensor = torch.from_numpy(p.body.data.data).float()
        num_frames = pose_tensor.shape[0]
        pose_tensor = pose_tensor.reshape(num_frames, -1) 

        return {"pose_data": pose_tensor, "labels": tokenized_text.input_ids.squeeze()}

def collate_poses(batch):
    """
    Custom collate function to pad pose sequences in a batch to the same length.
    """
    poses = [item['pose_data'] for item in batch]
    labels = [item['labels'] for item in batch]
    
    # pad_sequence handles variable-length sequences by padding shorter ones
    padded_poses = rnn_utils.pad_sequence(poses, batch_first=True, padding_value=0.0)
    
    # Labels are already padded by the tokenizer, so we just stack them
    return {"pose_data": padded_poses, "labels": torch.stack(labels)}
