import numpy as np
import pyopencl as cl
import time

n = 1000000
local_size = 256

a = np.random.rand(n).astype(np.float32)
b = np.random.rand(n).astype(np.float32)
c = np.zeros_like(a)

platforms = cl.get_platforms()
platform = platforms[0]
devices = platform.get_devices(device_type=cl.device_type.GPU)
if not devices:
    devices = platform.get_devices(device_type=cl.device_type.CPU)
device = devices[0]

context = cl.Context([device])

queue = cl.CommandQueue(context, device, properties=cl.command_queue_properties.PROFILING_ENABLE)

buffer_a = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=a)
buffer_b = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=b)
buffer_c = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, c.nbytes)

kernel_code = """
__kernel void vector_add(
    __global const float* a,
    __global const float* b,
    __global float* c,
    const int n)
{
    int i = get_global_id(0);
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
"""
program = cl.Program(context, kernel_code).build()

kernel = program.vector_add

kernel.set_args(buffer_a, buffer_b, buffer_c, np.int32(n))

global_size = ((n + local_size - 1) // local_size) * local_size


start_time = time.time()
event = cl.enqueue_nd_range_kernel(queue, kernel, (global_size,), (local_size,))
event.wait()
cl.enqueue_copy(queue, c, buffer_c)
queue.finish()
exec_time = time.time() - start_time

kernel_time = (event.profile.end - event.profile.start) * 1e-9

print(f"Размер вектора: {n}")
print(f"Размер рабочей группы: {local_size}")
print(f"Общее время: {exec_time:.6f} сек")
print(f"Время ядра: {kernel_time:.6f} сек")
print(f"Накладные расходы: {exec_time - kernel_time:.6f} сек")

expected = a + b
max_diff = np.max(np.abs(expected - c))
print(f"Максимальная разница: {max_diff:.6e}")
print("Результат верный" if max_diff < 1e-5 else "Ошибка!")