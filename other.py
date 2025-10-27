import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Parameters
width, height = 500, 500
samples = 150000  # Detail
max_iter = 2000	  # Cheap way to make the image brighter
zoom = 1

# Image buffer: one layer per escape speed bin
escape_bins = 50  # Number of color bins
image = np.zeros((escape_bins, height, width), dtype=np.uint32)

def pixel_to_complex(x, y):
    re = (x - width / 2) * 4.0 / (zoom * width)
    im = (y - height / 2) * 4.0 / (zoom * height)
    return complex(re, im)

# Main sampling loop
for _ in range(samples):
    px, py = np.random.randint(0, width), np.random.randint(0, height)
    c = pixel_to_complex(px, py)
    z = 0
    trajectory = []

    for i in range(max_iter):
        zr = abs(z.real)
        zi = abs(z.imag)
        z = complex(zr, zi)**2 + c
        if abs(z) > 2:
            break
        trajectory.append(z)

    if 2 < abs(z) < 100:
        bin_index = int((i / max_iter) * (escape_bins - 1))
        for z_point in trajectory:
            x = int((z_point.real * zoom * width / 4.0) + width / 2)
            y = int((z_point.imag * zoom * height / 4.0) + height / 2)
            if 0 <= x < width and 0 <= y < height:
                image[bin_index, y, x] += 1

# Define custom colormap
colors = [
    (0.0, '#000040'),  
    (0.2, '#400080'),  
    (0.4, '#8000C0'),  
    (0.6, '#FF8000'),  
    (0.8, '#FFFF00'),  
    (1.0, '#FFFFFF')   
]
custom_cmap = LinearSegmentedColormap.from_list('colors', colors)

# Normalize and color blend with gamma correction
stacked = np.zeros((height, width, 3))
gamma = 1.5  # Adjust to brighten or deepen contrast

for i in range(escape_bins):
    layer = np.log(image[i] + 1)
    layer /= layer.max() + 1e-8  # Avoid division by zero
    layer = layer ** (1 / gamma)  # Apply gamma correction
    color = custom_cmap(i / escape_bins)[:3]
    for j in range(3):
        stacked[:, :, j] += layer * color[j]

# Normalize final image
stacked /= stacked.max()

# Display
plt.imshow(stacked, extent=[-2, 2, -2, 2])
plt.axis('off')
plt.title("Fish, Birds, and Whales") 
plt.show()
