import torch.nn as nn

class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_dims, dropout_rate, residual: bool = True):
        super(PointWiseFeedForward, self).__init__()

        self.conv1 = nn.Conv1d(hidden_dims, hidden_dims, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_dims, hidden_dims, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        # SASRec/TiSASRec(_CST) callers apply no residual around this module
        # (feats = self.forward_layers[i](feats)), so they need it done here.
        # CSR.py's caller already adds its own residual outside
        # (seqs_emb + dropout2(ff_out)) -- residual=True there would double it.
        self.residual = residual

    def forward(self, inputs):
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # as Conv1D requires (N, C, Length)
        if self.residual:
            outputs = outputs + inputs
        return outputs