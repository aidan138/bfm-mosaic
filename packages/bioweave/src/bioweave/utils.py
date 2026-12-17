import torch
from torch import nn


def is_pow_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_pow_two(n: int):
    return (
        1 << (n - 1).bit_length()
    )  # shifts 1 up by your binary bit length as 2 pow always have 1 bit high


def step_by_pow_two(start: int, end: int):
    steps = [start]
    curr = next_pow_two(start)

    while True:
        if start < end:
            curr *= 2
            if curr >= end:
                break
        else:
            curr /= 2
            if curr <= end:
                break

        steps.append(int(curr))

    steps.append(end)
    return steps


# ------- init utils ---------------------------------------------------------------
def init_kaiming_weights(input_dim: int, output_dim: int):
    W = torch.empty((output_dim, input_dim), requires_grad=True)
    nn.init.kaiming_normal_(W, mode="fan_out", nonlinearity="relu")  # in-place op
    return W
