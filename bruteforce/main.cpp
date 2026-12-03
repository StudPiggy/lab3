#define _CRT_SECURE_NO_WARNINGS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char* kernel_src =
"__kernel void brute_force_crc32(unsigned int target, __global int *results, int limit) {\n"
"    int id = get_global_id(0);\n"
"    if (id >= limit) return;\n"
"    \n"
"    unsigned int crc = 0xFFFFFFFF;\n"
"    int digits[5];\n"
"    digits[0] = (id / 10000) % 10;\n"
"    digits[1] = (id / 1000) % 10;\n"
"    digits[2] = (id / 100) % 10;\n"
"    digits[3] = (id / 10) % 10;\n"
"    digits[4] = id % 10;\n"
"    \n"
"    for (int i = 0; i < 5; i++) {\n"
"        unsigned int byte = (unsigned int)(digits[i] + 48);\n"
"        crc ^= byte;\n"
"        for (int j = 0; j < 8; j++) {\n"
"            if (crc & 1) crc = (crc >> 1) ^ 0xEDB88320;\n"
"            else crc = crc >> 1;\n"
"        }\n"
"    }\n"
"    crc = ~crc;\n"
"    if (crc == target) {\n"
"        results[id] = id;\n"
"    } else {\n"
"        results[id] = -1;\n"
"    }\n"
"}\n";

unsigned int calc_crc32(const char* msg, int len) {
    unsigned int crc = 0xFFFFFFFF;
    for (int i = 0; i < len; i++) {
        crc ^= (unsigned int)msg[i];
        for (int j = 0; j < 8; j++) {
            if (crc & 1) crc = (crc >> 1) ^ 0xEDB88320;
            else crc = crc >> 1;
        }
    }
    return ~crc;
}

int main() {
    char target_str[6];
    printf("Enter a 5-digit password: ");
    scanf("%5s", target_str);

    unsigned int target_crc = calc_crc32(target_str, 5);
    printf("Target CRC32: %08x (for '%s')\n\n", target_crc, target_str);

    clock_t c_start = clock();
    int cpu_found = -1;
    char str[6];
    str[5] = '\0';
    for (int i = 0; i < 100000; i++) {
        sprintf(str, "%05d", i);
        if (calc_crc32(str, 5) == target_crc) {
            cpu_found = i;
            break;
        }
    }
    clock_t c_end = clock();
    double cpu_time = (double)(c_end - c_start) * 1000.0 / CLOCKS_PER_SEC;

    if (cpu_found != -1) printf("CPU: Found: %05d (Time: %.2f ms)\n", cpu_found, cpu_time);
    else printf("CPU: Not found (Time: %.2f ms)\n", cpu_time);

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_mem result_buf;
    cl_int err;

    clGetPlatformIDs(1, &platform, NULL);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    program = clCreateProgramWithSource(context, 1, &kernel_src, NULL, &err);

    err = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char* log = (char*)malloc(log_size);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        printf("OpenCL build error:\n%s\n", log);
        free(log);
        return 1;
    }

    kernel = clCreateKernel(program, "brute_force_crc32", &err);

    int* h_results = (int*)malloc(100000 * sizeof(int));
    for (int i = 0; i < 100000; i++) h_results[i] = -1;

    result_buf = clCreateBuffer(context, CL_MEM_READ_WRITE, 100000 * sizeof(int), NULL, &err);

    clSetKernelArg(kernel, 0, sizeof(unsigned int), &target_crc);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &result_buf);
    int limit = 100000;
    clSetKernelArg(kernel, 2, sizeof(int), &limit);

    size_t global_size = 100096;
    size_t local_size = 64;

    cl_event ev;
    clock_t g_start = clock();

    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_size, &local_size, 0, NULL, &ev);
    clWaitForEvents(1, &ev);

    clEnqueueReadBuffer(queue, result_buf, CL_TRUE, 0, 100000 * sizeof(int), h_results, 0, NULL, NULL);
    clFinish(queue);

    clock_t g_end = clock();
    double gpu_time = (double)(g_end - g_start) * 1000.0 / CLOCKS_PER_SEC;

    int gpu_found = -1;
    for (int i = 0; i < 100000; i++) {
        if (h_results[i] != -1) {
            gpu_found = h_results[i];
            break;
        }
    }

    if (gpu_found != -1) printf("GPU: Found: %05d (Time: %.2f ms)\n", gpu_found, gpu_time);
    else printf("GPU: Not found (Time: %.2f ms)\n", gpu_time);

    clReleaseMemObject(result_buf);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    clReleaseEvent(ev);
    free(h_results);

    return 0;
}