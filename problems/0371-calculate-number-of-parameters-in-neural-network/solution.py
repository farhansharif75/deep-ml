def calculate_parameters(layers: list[dict]) -> int:
    """
    Calculate the total number of trainable parameters in a neural network.

    Args:
        layers: List of dictionaries, each describing a layer.

    Returns:
        Total number of trainable parameters (int).
    """
    num_params = 0
    for layer in layers:
        if layer['type'] == 'dense':
            num_params += layer['input_size'] * layer['output_size']
            if layer.get('bias', True):
                num_params += layer['output_size']
        elif layer['type'] == 'conv2d':
            num_params += layer['in_channels'] * layer['out_channels'] * layer['kernel_size'] ** 2
            if layer.get('bias', True):
                num_params += layer['out_channels']

    return num_params