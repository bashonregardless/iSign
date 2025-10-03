import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Injects positional information into the input embeddings.
    This is crucial because the Transformer architecture itself does not have a notion of sequence order.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        return x + self.pe[:x.size(0)]

class PoseTransformer(nn.Module):
    """
    A sequence-to-sequence Transformer model for translating sign language poses to text.
    It consists of an encoder to process the pose sequence and a decoder to generate the text sequence.
    """
    def __init__(self, num_tokens, d_model=256, nhead=8, num_encoder_layers=4, num_decoder_layers=4, dim_feedforward=1024, input_features=1728):
        super(PoseTransformer, self).__init__()
        self.d_model = d_model
        
        # Encoder components
        self.input_projection = nn.Linear(input_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Decoder components
        self.embedding = nn.Embedding(num_tokens, d_model)
        
        # Core Transformer
        self.transformer = nn.Transformer(
            d_model=d_model, 
            nhead=nhead, 
            num_encoder_layers=num_encoder_layers, 
            num_decoder_layers=num_decoder_layers, 
            dim_feedforward=dim_feedforward, 
            batch_first=False # Expects (seq_len, batch, feature)
        )
        
        # Final output layer
        self.fc_out = nn.Linear(d_model, num_tokens)

    def forward(self, src, tgt):
        """
        Forward pass for the PoseTransformer.
        Args:
            src: Pose sequence tensor, shape [src_seq_len, batch_size, input_features]
            tgt: Target text sequence tensor, shape [tgt_seq_len, batch_size]
        """
        # Generate a mask to prevent the decoder from looking at future tokens
        tgt_mask = self.transformer.generate_square_subsequent_mask(tgt.size(0)).to(src.device)
        
        # Process source (pose) sequence
        src = self.input_projection(src) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        
        # Process target (text) sequence
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)
        
        # Pass through the Transformer
        output = self.transformer(src, tgt, tgt_mask=tgt_mask)
        
        # Generate final token predictions
        return self.fc_out(output)
