
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include <chrono>

// Alphanumeric letters means 26 lowercase + 26 uppercase + 10 digits = 62 total characters.
// Therefore, if there are 6 total letters, then there are 62^6 = 56,800,235,584 total distinct strings.
// For 5 total letters, there are 62^5 = 916,132,832 total distinct passwords.
#define PASS_SIZE 6
#define TOTAL_NUM_PASSWDS 56800235584ULL

/*
    __constant__ implies that this constant (which is only accessible by the host, ie, the CPU) needs to
    be accessed from the GPU as well. Therefore, we will be copying it into the GPU's VRAM (shared memory
    for all threads and blocks).
*/
const std::string KEY = "P1yU5";
__constant__ char d_KEY[PASS_SIZE + 1];

std::string _cipher(const std::string& passwd);
// Form a password and apply cipher on it till the
void sequential_brute_force(const std::string& original_ciphertext);
__global__ void parallel_brute_force(const char *original_ciphertext, volatile int* found_passwd);

int main(void) {
    std::string original_password;
    std::cout << "Enter password of length " << PASS_SIZE << ": ";
    std::cin >> original_password;
    if (original_password.length() != PASS_SIZE) {
        return 0;
    }

    std::string original_ciphertext = _cipher(original_password);
    std::cout << "Generated ciphertext: " << original_ciphertext << "\n";

    std::cout << "Starting sequential brute force attack...\n";
    auto seqbf_start = std::chrono::high_resolution_clock::now();
    sequential_brute_force(original_ciphertext);
    auto seqbf_end = std::chrono::high_resolution_clock::now();
    std::cout << "Sequential brute force attack finished!\n";
    std::chrono::duration<double> seqbf_duration = seqbf_end - seqbf_start;
    
    std::cout << "Starting parallel brute force attack...\n";
    /*
        Even though gridSize might be bigger than the total available number of threads, blocks and streaming multiplexers,
        the compiler handles this by gracefully distributing the load across each block in the GPU.
        
        The strategy here is to divide the total workload (62^5 passwords) across all blocks equally to find the
        password as fast as possible.
        It is recommended to use a multiple of 32 threads per block (the warp size) for efficiency, therefore
        we get the grid size by dividing the total workload over 32 * 8 = 256 threads per block.
        Grid Size = 62^5 / 256 = 3578644
    */
    dim3 block_size(256);
    dim3 grid_size(3578644);
    // Copying the key over to the GPU's memory
    cudaError_t err = cudaMemcpyToSymbol(d_KEY, KEY.c_str(), KEY.length() + 1);
    if (err != cudaSuccess) {
        std::cerr << "Failed to copy key to symbol: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }
    // Copying the original ciphertext over to the GPU's memory
    const char* ct_str = original_ciphertext.c_str();
    char* d_og_ciphertext;
    cudaMalloc(&d_og_ciphertext, PASS_SIZE + 1);
    cudaMemcpy(d_og_ciphertext, ct_str, PASS_SIZE + 1, cudaMemcpyHostToDevice);
    /* 
        found_passwd will act as a flag that every thread will check before executing its logic.
        This is to ensure that the kernel stops executing once the password is found
    */ 
    int *found_passwd;
    cudaMalloc(&found_passwd, sizeof(int));
    cudaMemset(found_passwd, 0, sizeof(int));

    auto parbf_start = std::chrono::high_resolution_clock::now();
    parallel_brute_force<<<grid_size, block_size>>>(d_og_ciphertext, found_passwd);
    // To wait for the kernel to stop before stopping the timer
    cudaDeviceSynchronize();
    auto parbf_end = std::chrono::high_resolution_clock::now();
    std::cout << "Parallel brute force attack finished!\n";
    std::chrono::duration<double> parbf_duration = parbf_end - parbf_start;

    cudaFree(d_og_ciphertext);
    cudaFree(found_passwd);

    std::cout << "Sequential brute force takes " << seqbf_duration.count() << " seconds to crack the encryption.\n";
    std::cout << "Parallel brute force takes " << parbf_duration.count() << " seconds to crack the encryption.\n";

    return 0;
}

/*
==========================================================================================
                             Sequential Brute Force Attack
==========================================================================================
*/

std::string _generate_password_seq(uint64_t index);
std::string _cipher(const std::string& passwd);

void sequential_brute_force(const std::string& original_ciphertext) {
    uint64_t idx = 0;
    while (idx < TOTAL_NUM_PASSWDS) {
        std::string gen_passwd = _generate_password_seq(idx);
        if (_cipher(gen_passwd) == original_ciphertext) {
            break;
        }
        idx++;
    }
}

std::string _generate_password_seq(uint64_t index) {
    const std::string charset = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    const int charsetSize = charset.length(); // Should be 62

    // Check if the requested index is valid
    if (index >= TOTAL_NUM_PASSWDS) {
        return "";
    }

    std::string password(PASS_SIZE, ' ');
    uint64_t currentIndex = index;

    // Generate password characters from right to left
    for (int i = PASS_SIZE - 1; i >= 0; --i) {
        password[i] = charset[currentIndex % charsetSize];
        currentIndex /= charsetSize;
    }

    return password;
}

std::string _cipher(const std::string& passwd) {
    std::string result(PASS_SIZE, ' ');

    for (size_t i = 0; i < PASS_SIZE; i++) {
        result[i] = passwd[i] ^ KEY[i];
    }

    return result;
}

/*
==========================================================================================
                                Parallel Brute Force Attack
==========================================================================================
*/

__device__ void _generate_password_dev(uint64_t index, char* passwd_buf);
__device__ void _cipher_dev(const char *passwd_buf, char *cipher_buf);
__device__ bool _compare_ct(const char* s1, const char* s2, size_t len);

__device__ __forceinline__ void atomicExchWrapper(volatile int* address, int val) {
    atomicExch((int*)address, val);
}

__global__ void parallel_brute_force(const char *original_ciphertext, volatile int *found_passwd) {
    if (*found_passwd) {
        return;
    }

    uint64_t passwd_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (passwd_idx >= TOTAL_NUM_PASSWDS) {
        return;
    }

    // + 1 to null-terminate the string, which is good practice for C-strings
    char passwd[PASS_SIZE + 1];
    _generate_password_dev(passwd_idx, passwd);

    char ciphertext[PASS_SIZE + 1];
    _cipher_dev(passwd, ciphertext);

    if (_compare_ct(ciphertext, original_ciphertext, PASS_SIZE)) {
        atomicExchWrapper(found_passwd, 1);
        return;
    }
}

// This __device__ function can be called from a __global__ kernel.
__device__ void _generate_password_dev(uint64_t index, char* password_buffer) {
    const char charset[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    const int charsetSize = 62;

    for (int i = PASS_SIZE - 1; i >= 0; --i) {
        password_buffer[i] = charset[index % charsetSize];
        index /= charsetSize;
    }

    password_buffer[PASS_SIZE] = '\0';
}

__device__ void _cipher_dev(const char* passwd_buf, char *cipher_buf) {
    for (size_t i = 0; i < PASS_SIZE; i++) {
        cipher_buf[i] = passwd_buf[i] ^ d_KEY[i];
    }
}

__device__ bool _compare_ct(const char* s1, const char* s2, size_t len) {
    for (int i = 0; i < len; ++i) {
        if (s1[i] != s2[i]) {
            return false;
        }
    }
    return true;
}