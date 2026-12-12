"""OccProphet voxel pooling for the local PyTorch CUDA runtime."""


def occ_pool(features, coordinates, batch, depth, height, width):
    depth, height, width = int(depth), int(height), int(width)
    x, y, z, b = coordinates.long().unbind(1)
    index = ((b * depth + z) * height + x) * width + y
    channels = features.shape[1]
    output = features.new_zeros((batch * depth * height * width, channels))
    output.index_add_(0, index, features)
    return output.reshape(batch, depth, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()
