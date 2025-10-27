import cupy as cp
import numpy as np
import matplotlib.pyplot as plt

width, height = 4000, 4000
#brighter (more detail)
samples = 8_000_000
#denser (cheap way to brighten image)
max_iter = 16_000
zoom = 1

# Randomly sample c values on the CPU
cx = np.random.uniform(-2, 2, samples).astype(np.float32)
cy = np.random.uniform(-2, 2, samples).astype(np.float32)

# Move to GPU
cx_gpu = cp.asarray(cx)
cy_gpu = cp.asarray(cy)
density_gpu = cp.zeros((height, width), dtype=cp.uint32)

kernel_code = r'''
extern "C" __global__
void burningship_buddhabrot(const float* cx, const float* cy,
                            unsigned int* density,
                            int samples, int width, int height,
                            float zoom, int max_iter) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= samples) return;

    float c_re = cx[idx];
    float c_im = cy[idx];
    float zx = 0.0;
    float zy = 0.0;

    const int max_path = 1000;
    float path_x[max_path];
    float path_y[max_path];
    int path_len = 0;

    for (int i = 0; i < max_iter && path_len < max_path; ++i) {
        float xtemp = zx * zx - zy * zy + c_re;
	zy = fabsf(2.0f * zx * zy) + c_im;
        zx = xtemp;
	


        if (zx * zx + zy * zy > 2.0f) break;

        path_x[path_len] = zx;
        path_y[path_len] = zy;
        ++path_len;
    }

    if (zx * zx + zy * zy <= 2.0f) return;

    for (int i = 0; i < path_len; ++i) {
        int x = (int)((path_x[i] * zoom * width / 4.0f) + width / 2);
        int y = (int)((path_y[i] * zoom * height / 4.0f) + height / 2);

        if (x >= 0 && x < width && y >= 0 && y < height) {
            atomicAdd(&density[y * width + x], 1);
        }
    }
}
'''

mod = cp.RawModule(code=kernel_code)
kernel = mod.get_function('burningship_buddhabrot')

threads_per_block = 256
blocks = (samples + threads_per_block - 1) // threads_per_block

kernel((blocks,), (threads_per_block,),
       (cx_gpu, cy_gpu, density_gpu, np.int32(samples),
        np.int32(width), np.int32(height),
        np.float32(zoom), np.int32(max_iter)))

# Move image to CPU
image = cp.asnumpy(density_gpu)
image = np.log(image + 1)

plt.imshow(image, cmap='inferno', extent=[-2, 2, -2, 2])
plt.axis('off')
plt.title("Burning Ship Buddhabrot (GPU)")
plt.show()
