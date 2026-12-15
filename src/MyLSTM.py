# ruff: noqa: N999 - the file is named after the class
import torch
from torch import nn


class MyLSTM(nn.Module):
    """
    LSTM solution 

    Input:
        x: (batch_size, sequence_length, input_size)

    Initial states:
        (h_0, c_0), each of shape (batch_size, hidden_size)

    Returns:
        outputs: (batch_size, sequence_length, hidden_size)
        (h_n, c_n): final hidden and cell states
    """

    def __init__(self, input_size, hidden_size, peephole=False):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.peephole = peephole

        # Input-to-hidden and hidden-to-hidden weights
        self.weight_ih = nn.Parameter(
            torch.empty(input_size, 4 * hidden_size)
        )
        self.weight_hh = nn.Parameter(
            torch.empty(hidden_size, 4 * hidden_size)
        )

        self.bias = nn.Parameter(torch.zeros(4 * hidden_size))

        # Separate peephole connections for input, forget and output gates
        if peephole:
            self.peephole_i = nn.Parameter(torch.zeros(hidden_size))
            self.peephole_f = nn.Parameter(torch.zeros(hidden_size))
            self.peephole_o = nn.Parameter(torch.zeros(hidden_size))

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize model parameters."""

        nn.init.xavier_uniform_(self.weight_ih)

        for weight in self.weight_hh.chunk(4, dim=1):
            nn.init.orthogonal_(weight)

        nn.init.zeros_(self.bias)

        # Positive forget-gate bias
        with torch.no_grad():
            self.bias[self.hidden_size:2 * self.hidden_size].fill_(1.0)

    def forward(self, x, init_states=None):
        batch_size = x.shape[0]
        hidden_size = self.hidden_size

        # Initialize hidden and cell states
        if init_states is None:
            h_t = x.new_zeros(batch_size, hidden_size)
            c_t = x.new_zeros(batch_size, hidden_size)
        else:
            h_t, c_t = init_states

        # Compute input projections for all timesteps at once
        input_gates = x @ self.weight_ih

        outputs = []

        for step_gates in input_gates.unbind(dim=1):

            # Calculate all four gates
            gates = (
                step_gates
                + h_t @ self.weight_hh
                + self.bias
            )

            # Split gates: input, forget, candidate, output
            i, f, g, o = gates.chunk(4, dim=1)

            # Peephole connections
            if self.peephole:
                i = i + c_t * self.peephole_i
                f = f + c_t * self.peephole_f

            # Gate activations
            i = torch.sigmoid(i)
            f = torch.sigmoid(f)
            g = torch.tanh(g)

            # Update cell state
            c_t = f * c_t + i * g

            if self.peephole:
                o = o + c_t * self.peephole_o

            o = torch.sigmoid(o)

            # Update hidden state
            h_t = o * torch.tanh(c_t)

            outputs.append(h_t)

        # (sequence, batch, hidden) -> (batch, sequence, hidden)
        outputs = torch.stack(outputs, dim=1) if outputs else x.new_empty(
            batch_size, 0, hidden_size
        )

        return outputs, (h_t, c_t)
