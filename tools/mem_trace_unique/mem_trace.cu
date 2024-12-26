/*
 * Copyright 2024 Peijing Li and Stanford University
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

 /* every tool needs to include this once */
#include "nvbit_tool.h"

/* nvbit interface file */
#include "nvbit.h"

/* for channel */
#include "utils/channel.hpp"

/* nvbit utility functions */
#include "utils/utils.h"

/* contains definition of the mem_access_t structure */
#include "common.h"

#define HEX(x) "0x" << std::setfill('0') << std::setw(16) << std::hex << (uint64_t)x \
         << std::dec

#define CHANNEL_SIZE (1l << 20)

struct CTXstate {
    /* context id */
    int id;

    /* Channel used to communicate from GPU to CPU receiving thread */
    ChannelDev* channel_dev;
    ChannelHost channel_host;

    volatile bool recv_thread_done = false;
};

/* lock */
pthread_mutex_t mutex;
pthread_mutex_t cuda_event_mutex;

/* map to store context state */
std::unordered_map<CUcontext, CTXstate*> ctx_state_map;

/* skip flag used to avoid re-entry on the nvbit_callback when issuing
 * flush_channel kernel call */
bool skip_callback_flag = false;

/* global control variables for this tool */
uint32_t instr_begin_interval = 0;
uint32_t instr_end_interval = UINT32_MAX;
int verbose = 0;

/* opcode to id map and reverse map  */
std::map<std::string, int> opcode_to_id_map;
std::map<int, std::string> id_to_opcode_map;

/* grid launch id, incremented at every launch */
uint64_t grid_launch_id = 0;

void* recv_thread_fun(void* args);

// maximum number of kernels to instrument
#define MAX_KERNELS 100
// kernel id counter; the id to assign to the next kernel
uint32_t kernel_id = 0;
// lookup table for kernel id
std::unordered_map<CUfunction, uint32_t> kernel_id_map;
std::unordered_map<uint32_t, std::string> kernel_id_to_name;

// flag to determine if kernel names should be printed mangled or not
int mangled = 0;

// For counting the unique cache lines accessed by each instruction
// Number of unique cache lines accessed by each kernel
std::unordered_set<uint64_t> unique_cache_lines_global;
std::unordered_map<uint32_t, std::unordered_set<uint64_t>> unique_cache_lines_kernel;
std::unordered_map<uint32_t, std::unordered_set<uint64_t>> unique_cache_lines_kernel_sm0;
void process_addrs(uint64_t* addrs, int num_addrs, uint32_t k_id, uint32_t sm_id);

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
    GET_VAR_INT(
        instr_begin_interval, "INSTR_BEGIN", 0,
        "Beginning of the instruction interval where to apply instrumentation");
    GET_VAR_INT(
        instr_end_interval, "INSTR_END", UINT32_MAX,
        "End of the instruction interval where to apply instrumentation");
    GET_VAR_INT(verbose, "TOOL_VERBOSE", 0, "Enable verbosity inside the tool");
    GET_VAR_INT(mangled, "MANGLED_NAMES", 1,
        "Print kernel names mangled or not");
    std::string pad(100, '-');
    printf("%s\n", pad.c_str());

    /* set mutex as recursive */
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&mutex, &attr);
    pthread_mutex_init(&cuda_event_mutex, &attr);
}

/* Set used to avoid re-instrumenting the same functions multiple times */
std::unordered_set<CUfunction> already_instrumented;

void instrument_function_if_needed(CUcontext ctx, CUfunction func, uint32_t k_id) {
    assert(ctx_state_map.find(ctx) != ctx_state_map.end());
    CTXstate* ctx_state = ctx_state_map[ctx];

    /* Get related functions of the kernel (device function that can be
     * called by the kernel) */
    std::vector<CUfunction> related_functions =
        nvbit_get_related_functions(ctx, func);

    /* add kernel itself to the related function vector */
    related_functions.push_back(func);

    /* iterate on function */
    for (auto f : related_functions) {
        /* "recording" function was instrumented, if set insertion failed
         * we have already encountered this function */
        if (!already_instrumented.insert(f).second) {
            continue;
        }

        /* get vector of instructions of function "f" */
        const std::vector<Instr*>& instrs = nvbit_get_instrs(ctx, f);

        if (verbose) {
            printf(
                "MEMTRACE: CTX %p, Inspecting CUfunction %p name %s at address "
                "0x%lx\n",
                ctx, f, nvbit_get_func_name(ctx, f), nvbit_get_func_addr(f));
        }

        uint32_t cnt = 0;
        /* iterate on all the static instructions in the function */
        for (auto instr : instrs) {
            if (cnt < instr_begin_interval || cnt >= instr_end_interval ||
                instr->getMemorySpace() == InstrType::MemorySpace::NONE ||
                instr->getMemorySpace() == InstrType::MemorySpace::CONSTANT) {
                cnt++;
                continue;
            }
            if (verbose) {
                instr->printDecoded();
            }

            if (opcode_to_id_map.find(instr->getOpcode()) ==
                opcode_to_id_map.end()) {
                int opcode_id = opcode_to_id_map.size();
                opcode_to_id_map[instr->getOpcode()] = opcode_id;
                id_to_opcode_map[opcode_id] = std::string(instr->getOpcode());
            }

            int opcode_id = opcode_to_id_map[instr->getOpcode()];
            int mref_idx = 0;
            /* iterate on the operands */
            for (int i = 0; i < instr->getNumOperands(); i++) {
                /* get the operand "i" */
                const InstrType::operand_t* op = instr->getOperand(i);

                if (op->type == InstrType::OperandType::MREF) {
                    /* insert call to the instrumentation function with its
                     * arguments */
                    nvbit_insert_call(instr, "instrument_mem", IPOINT_BEFORE);
                    /* predicate value */
                    nvbit_add_call_arg_guard_pred_val(instr);
                    /* opcode id */
                    nvbit_add_call_arg_const_val32(instr, opcode_id);
                    /* memory reference 64 bit address */
                    nvbit_add_call_arg_mref_addr64(instr, mref_idx);
                    /* add "space" for kernel function pointer that will be set
                     * at launch time (64 bit value at offset 0 of the dynamic
                     * arguments)*/
                    nvbit_add_call_arg_launch_val64(instr, 0);
                    /* add pointer to channel_dev*/
                    nvbit_add_call_arg_const_val64(
                        instr, (uint64_t)ctx_state->channel_dev);
                    // pass the ID of the kernel
                    nvbit_add_call_arg_const_val32(instr, k_id);    
                    mref_idx++;
                }
            }
            cnt++;
        }
    }
}

/* flush channel */
__global__ void flush_channel(ChannelDev* ch_dev) { ch_dev->flush(); }

void init_context_state(CUcontext ctx) {
    CTXstate* ctx_state = ctx_state_map[ctx];
    ctx_state->recv_thread_done = false;
    cudaMallocManaged(&ctx_state->channel_dev, sizeof(ChannelDev));
    ctx_state->channel_host.init((int)ctx_state_map.size() - 1, CHANNEL_SIZE,
        ctx_state->channel_dev, recv_thread_fun, ctx);
    nvbit_set_tool_pthread(ctx_state->channel_host.get_thread());
}


uint32_t try_instrument_function(
        CUcontext ctx, CUfunction func, 
        nvbit_api_cuda_t cbid, void* params) {

    // skip kernel if it has already been instrumented
    if (kernel_id_map.find(func) != kernel_id_map.end()) {
        return kernel_id_map[func];
    }

    // stop instrumenting if we have instrumented the maximum number of kernels
    if (kernel_id >= MAX_KERNELS) {
        /* keep record of total number of launched kernels */
        int new_kernel_id = kernel_id++;
        return new_kernel_id;
    }
    // map the function to a new kernel id
    int new_kernel_id = kernel_id++;
    kernel_id_map[func] = new_kernel_id;
    kernel_id_to_name[new_kernel_id] = nvbit_get_func_name(ctx, func, mangled);

    /* instrument */
    instrument_function_if_needed(ctx, func, new_kernel_id);

    int nregs = 0;
    CUDA_SAFECALL(
        cuFuncGetAttribute(&nregs, CU_FUNC_ATTRIBUTE_NUM_REGS, func));

    int shmem_static_nbytes = 0;
    CUDA_SAFECALL(
        cuFuncGetAttribute(&shmem_static_nbytes,
            CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func));

    /* get function name and pc */
    const char* func_name = nvbit_get_func_name(ctx, func);
    uint64_t pc = nvbit_get_func_addr(func);

    /* set grid launch id at launch time */
    nvbit_set_at_launch(ctx, func, (uint64_t)&grid_launch_id);

    /* enable instrumented code to run */
    nvbit_enable_instrumented(ctx, func, true);

    // Print kernel launch information
    if(verbose) {
        if (cbid == API_CUDA_cuLaunchKernelEx_ptsz ||
        cbid == API_CUDA_cuLaunchKernelEx) {
        cuLaunchKernelEx_params* p = (cuLaunchKernelEx_params*)params;
        printf(
            "MEMTRACE: CTX 0x%016lx - LAUNCH - Kernel pc 0x%016lx - "
            "Kernel name %s - grid launch id %ld - grid size %d,%d,%d "
            "- block size %d,%d,%d - nregs %d - shmem %d - cuda stream "
            "id %ld\n",
            (uint64_t)ctx, pc, func_name, grid_launch_id,
            p->config->gridDimX, p->config->gridDimY,
            p->config->gridDimZ, p->config->blockDimX,
            p->config->blockDimY, p->config->blockDimZ, nregs,
            shmem_static_nbytes + p->config->sharedMemBytes,
            (uint64_t)p->config->hStream);
        } else {
            cuLaunchKernel_params* p = (cuLaunchKernel_params*)params;
            printf(
                "MEMTRACE: CTX 0x%016lx - LAUNCH - Kernel pc 0x%016lx - "
                "Kernel name %s - grid launch id %ld - grid size %d,%d,%d "
                "- block size %d,%d,%d - nregs %d - shmem %d - cuda stream "
                "id %ld\n",
                (uint64_t)ctx, pc, func_name, grid_launch_id, p->gridDimX,
                p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY,
                p->blockDimZ, nregs,
                shmem_static_nbytes + p->sharedMemBytes,
                (uint64_t)p->hStream);
        }
    }

    return new_kernel_id;
}


void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
    const char* name, void* params, CUresult* pStatus) {
    pthread_mutex_lock(&cuda_event_mutex);

    /* we prevent re-entry on this callback when issuing CUDA functions inside
     * this function */
    if (skip_callback_flag) {
        pthread_mutex_unlock(&cuda_event_mutex);
        return;
    }
    skip_callback_flag = true;

    // lambda to determine if cbid is a kernel launch
    auto is_kernel_launch = [](nvbit_api_cuda_t cbid) {
        return cbid == API_CUDA_cuLaunchKernel_ptsz ||
               cbid == API_CUDA_cuLaunchKernel ||
               cbid == API_CUDA_cuLaunchCooperativeKernel ||
               cbid == API_CUDA_cuLaunchCooperativeKernel_ptsz ||
               cbid == API_CUDA_cuLaunchKernelEx ||
               cbid == API_CUDA_cuLaunchKernelEx_ptsz;
    };

    if (is_kernel_launch(cbid)) {
        CTXstate* ctx_state = ctx_state_map[ctx];

        // get the kernel function
        CUfunction func;
        if (cbid == API_CUDA_cuLaunchKernelEx_ptsz ||
            cbid == API_CUDA_cuLaunchKernelEx) {
            cuLaunchKernelEx_params* p = (cuLaunchKernelEx_params*)params;
            func = p->f;
        } else {
            cuLaunchKernel_params* p = (cuLaunchKernel_params*)params;
            func = p->f;
        }

        if (!is_exit) {
            /* Make sure GPU is idle */
            cudaDeviceSynchronize();
            assert(cudaGetLastError() == cudaSuccess);
            try_instrument_function(ctx, func, cbid, params);
        } else {
            // make sure user kernel finishes to avoid deadlock
            cudaDeviceSynchronize();
            /* push a flush channel kernel */
            flush_channel << <1, 1 >> > (ctx_state->channel_dev);

            /* Make sure GPU is idle */
            cudaDeviceSynchronize();
            assert(cudaGetLastError() == cudaSuccess);

            /* increment grid launch id for next launch */
            grid_launch_id++;
        }
    }
    skip_callback_flag = false;
    pthread_mutex_unlock(&cuda_event_mutex);
}

void* recv_thread_fun(void* args) {
    CUcontext ctx = (CUcontext)args;

    pthread_mutex_lock(&mutex);
    /* get context state from map */
    assert(ctx_state_map.find(ctx) != ctx_state_map.end());
    CTXstate* ctx_state = ctx_state_map[ctx];

    ChannelHost* ch_host = &ctx_state->channel_host;
    pthread_mutex_unlock(&mutex);
    char* recv_buffer = (char*)malloc(CHANNEL_SIZE);

    while (!ctx_state->recv_thread_done) {
        /* receive buffer from channel */
        uint32_t num_recv_bytes = ch_host->recv(recv_buffer, CHANNEL_SIZE);
        if (num_recv_bytes > 0) {
            uint32_t num_processed_bytes = 0;
            // iterate over the received buffer
            while (num_processed_bytes < num_recv_bytes) {
                // cast the received buffer to mem_access_t
                mem_access_t* ma =
                    (mem_access_t*)&recv_buffer[num_processed_bytes];
                
                process_addrs(ma->addrs, 32, ma->kernel_launch_id, ma->sm_id);
                if(verbose) {
                    std::stringstream ss;
                    // print the memory access
                    ss << "CTX " << HEX(ctx) << " - grid_launch_id "
                        << ma->grid_launch_id << " - CTA " << ma->cta_id_x << ","
                        << ma->cta_id_y << "," << ma->cta_id_z << " - warp "
                        << ma->warp_id << " - " << id_to_opcode_map[ma->opcode_id]
                        << " - on SM " << ma->sm_id << " - addrs: ";
                    for (int i = 0; i < 32; i++) {
                        uint64_t addr = ma->addrs[i];
                        // 32 bytes per sector of L1 cache
                        uint64_t cache_line = addr >> 5;
                        ss << HEX(cache_line) << " ";
                    }
                    printf("MEMTRACE: %s\n", ss.str().c_str());
                }
                num_processed_bytes += sizeof(mem_access_t);
            }
        }
    }
    ctx_state->recv_thread_done = false;
    free(recv_buffer);
    return NULL;
}

void nvbit_at_ctx_init(CUcontext ctx) {
    pthread_mutex_lock(&mutex);
    printf("MEMTRACE: STARTING CONTEXT %p\n", ctx);
    assert(ctx_state_map.find(ctx) == ctx_state_map.end());
    CTXstate* ctx_state = new CTXstate;
    ctx_state_map[ctx] = ctx_state;
    pthread_mutex_unlock(&mutex);
}

void nvbit_tool_init(CUcontext ctx) {
    pthread_mutex_lock(&mutex);
    assert(ctx_state_map.find(ctx) != ctx_state_map.end());
    init_context_state(ctx);
    pthread_mutex_unlock(&mutex);
}

void nvbit_at_ctx_term(CUcontext ctx) {
    pthread_mutex_lock(&mutex);
    skip_callback_flag = true;
    printf("MEMTRACE: TERMINATING CONTEXT %p\n", ctx);

    // print number of unique cache lines accessed by the program
    printf("MEMTRACE: Number of unique cache lines accessed by the program: %lu\n", unique_cache_lines_global.size());
    // print number of unique cache lines accessed by each kernel
    for (auto it = unique_cache_lines_kernel_sm0.begin(); it != unique_cache_lines_kernel_sm0.end(); ++it) {
        // get the name of the kernel
        std::string kernel_name = kernel_id_to_name[it->first];
        printf("MEMTRACE: Number of unique lines accessed by L1 cache of kernel %s: %lu\n", kernel_name.c_str(), it->second.size());
    }
    for (auto it = unique_cache_lines_kernel.begin(); it != unique_cache_lines_kernel.end(); ++it) {
        // get the name of the kernel
        std::string kernel_name = kernel_id_to_name[it->first];
        printf("MEMTRACE: Number of unique lines accessed by L2 cache of kernel %s: %lu\n", kernel_name.c_str(), it->second.size());
    }


    /* get context state from map */
    assert(ctx_state_map.find(ctx) != ctx_state_map.end());
    CTXstate* ctx_state = ctx_state_map[ctx];

    /* Notify receiver thread and wait for receiver thread to
     * notify back */
    ctx_state->recv_thread_done = true;
    while (!ctx_state->recv_thread_done);

    ctx_state->channel_host.destroy(false);
    cudaFree(ctx_state->channel_dev);
    skip_callback_flag = false;
    delete ctx_state;
    pthread_mutex_unlock(&mutex);
}

void process_addrs(uint64_t* addrs, int num_addrs, uint32_t k_id, uint32_t sm_id) {
    for (int i = 0; i < num_addrs; i++) {
        uint64_t addr = addrs[i];
        // 32 bytes per sector of L1 cache
        uint64_t cache_line = addr >> 5;
        // Add the cache line to the set of unique cache lines if it is not already there
        unique_cache_lines_global.insert(cache_line);
        unique_cache_lines_kernel[k_id].insert(cache_line);
        if (sm_id == 0) {
            unique_cache_lines_kernel_sm0[k_id].insert(cache_line);
        }
    }
}
