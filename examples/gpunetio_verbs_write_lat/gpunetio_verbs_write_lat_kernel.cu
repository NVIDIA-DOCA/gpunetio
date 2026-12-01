/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <doca_gpunetio_dev_verbs_qp.cuh>
#include <doca_gpunetio_dev_verbs_cq.cuh>

#include "verbs_common.h"

#define ENABLE_DEBUG 0

/*
 * Ping-pong write latency test.
 * The code assumes the CUDA kernel is launched with only 1 CUDA thread.
 *
 * Each message carries an 8-bit sequence number in its last byte. Sequence numbers continue from
 * start_iters across launches on the same buffers: restarting from 1 would match the last value of
 * the previous launch whenever num_iters % 256 == 1, letting a side run ahead of its peer.
 *
 * The QP object is copied to shared memory at the beginning of the kernel, so the data path reads
 * and updates the QP fields in shared memory instead of GPU global memory. It is copied back to GPU
 * global memory at the end: the next launch on the same QP resumes from the SQ producer index and
 * the CQ consumer index left by this one. Every device function called on the shared memory copy
 * must accept a QP in shared memory, which is why the CQ is polled in EXCLUSIVE mode: the default
 * GPU mode updates the CQ consumer index with a .global reduction, which requires a global memory
 * address.
 *
 * With qp_in_shared_memory false, the kernel works on the QP in GPU global memory instead. The
 * software-emulated no DBR mode needs it: while the kernel runs, its CPU thread reads the SQ
 * producer index from the QP in GPU global memory to update the DBR. A build with
 * DOCA_GPUNETIO_VERBS_USE_LDG also keeps the QP in GPU global memory, as the __ldg() loads of the
 * constant QP fields require a global memory address.
 */
template <bool is_client, enum doca_gpu_dev_verbs_nic_handler nic_handler>
__global__ void write_lat(struct doca_gpu_dev_verbs_qp *qp_gmem, uint32_t start_iters,
                          uint32_t num_iters, uint32_t size, uint8_t *local_poll_buf,
                          uint32_t local_poll_mkey, uint8_t *local_post_buf,
                          uint32_t local_post_mkey, uint8_t *dst_buf, uint32_t dst_buf_mkey,
                          bool qp_in_shared_memory) {
    const bool use_qp_sh = qp_in_shared_memory && (DOCA_GPUNETIO_VERBS_USE_LDG == 0);
    __shared__ struct doca_gpu_dev_verbs_qp qp_sh;
    struct doca_gpu_dev_verbs_qp *qp = use_qp_sh ? &qp_sh : qp_gmem;
    uint64_t wqe_idx = 0;
    struct doca_gpu_dev_verbs_wqe *wqe_ptr;
    uint64_t scnt = 0;
    uint64_t rcnt = 0;
    int status;
    int idx = (size * threadIdx.x) + (size - 1);
    uint64_t dst = (uint64_t)(dst_buf + (size * threadIdx.x));
    uint64_t src = (uint64_t)(local_post_buf + (size * threadIdx.x));

#ifdef DOCA_GPUNETIO_VERBS_HAS_TMA_COPY
    /* Source of the cp.async.bulk BlueFlame copy, which requires 16B alignment (the WQE type only
     * has 8B) */
    __shared__ __align__(16) struct doca_gpu_dev_verbs_wqe wqe_ptr_sh[CUDA_THREADS_LAT];
#endif

    /* The kernel runs a single CUDA thread: the copies in and out of shared memory need no
     * synchronization */
    if (use_qp_sh) qp_sh = *qp_gmem;

    wqe_idx = doca_gpu_dev_verbs_atomic_read<uint64_t,
                                             DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
        &qp->sq_wqe_pi);

    while (scnt < num_iters || rcnt < num_iters) {
        if (rcnt < num_iters && (scnt >= 1 || is_client == true)) {
            ++rcnt;
            /*
             * To ensure correctness, client and servers polls on the latest byte of the expected
             * message. This should reflect an increased latency for bigger message size.
             */
            while (DOCA_GPUNETIO_VOLATILE(local_poll_buf[idx]) != (uint8_t)(start_iters + rcnt));
        }

        doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS>();

        if (scnt < num_iters) {
            ++scnt;
            DOCA_GPUNETIO_VOLATILE(local_post_buf[idx]) = (uint8_t)(start_iters + scnt);

#ifdef DOCA_GPUNETIO_VERBS_HAS_TMA_COPY
            if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF) {
                doca_gpu_dev_verbs_wqe_prepare_write(qp, &wqe_ptr_sh[threadIdx.x], wqe_idx,
                                                     MLX5_OPCODE_RDMA_WRITE,
                                                     DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                                                     0,  // immediate
                                                     dst, dst_buf_mkey, src, local_post_mkey, size);

                // SW-emulated reliable BF
                wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
                doca_gpu_dev_verbs_wqe_prepare_write(qp, wqe_ptr, wqe_idx, MLX5_OPCODE_RDMA_WRITE,
                                                     DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                                                     0,  // immediate
                                                     dst, dst_buf_mkey, src, local_post_mkey, size);
            } else {
#endif
                wqe_ptr = doca_gpu_dev_verbs_get_wqe_ptr(qp, wqe_idx);
                doca_gpu_dev_verbs_wqe_prepare_write(qp, wqe_ptr, wqe_idx, MLX5_OPCODE_RDMA_WRITE,
                                                     DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE,
                                                     0,  // immediate
                                                     dst, dst_buf_mkey, src, local_post_mkey, size);

#ifdef DOCA_GPUNETIO_VERBS_HAS_TMA_COPY
            }
#endif
            /* DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU is needed to enforce an internal fence before
             * updating the BlueFlame to prevent instructions reordering */
            if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF) {
#ifdef DOCA_GPUNETIO_VERBS_HAS_TMA_COPY
                doca_gpu_dev_verbs_submit_bf<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                             DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(
                    qp, wqe_idx + 1, &(wqe_ptr_sh[threadIdx.x]));
#else
                doca_gpu_dev_verbs_submit_bf<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                             DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>(qp, wqe_idx + 1,
                                                                                 wqe_ptr);
#endif
            } else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW) {
                /* Free flow: the CPU thread rings the doorbell once it sees the WQE ready */
                doca_gpu_dev_verbs_mark_wqes_ready_free_flow(qp, wqe_idx, wqe_idx);
            } else {
                doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                                          DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU, nic_handler>(
                    qp, (wqe_idx + 1),
                    DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_CPU_PROXY_UPDATE_PI);  // Useful only in case
                                                                            // of CPU proxy
            }

            wqe_idx++;
        }
    }

    /* Free flow doesn't move the producer index the next launch starts from: move it here */
    if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW)
        doca_gpu_dev_verbs_atomic_max<uint64_t,
                                      DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(
            &qp->sq_wqe_pi, wqe_idx);

    status = doca_gpu_dev_verbs_poll_cq_collapsed_at<
        DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(qp, wqe_idx - 1);
    if (status != 0) {
#if ENABLE_DEBUG == 1
        printf("Error CQE!\n");
#endif
    }

    if (use_qp_sh) *qp_gmem = qp_sh;
}

extern "C" {

doca_error_t gpunetio_verbs_write_lat(cudaStream_t stream, struct doca_gpu_dev_verbs_qp *qp,
                                      uint32_t start_iters, uint32_t num_iters,
                                      uint32_t cuda_blocks, uint32_t cuda_threads, uint32_t size,
                                      uint8_t *local_poll_buf, uint32_t local_poll_mkey,
                                      uint8_t *local_post_buf, uint32_t local_post_mkey,
                                      uint8_t *dst_buf, uint32_t dst_buf_mkey,
                                      enum doca_gpu_dev_verbs_nic_handler nic_handler,
                                      bool is_client, bool qp_in_shared_memory) {
    cudaError_t result = cudaSuccess;

    /* Check no previous CUDA errors */
    result = cudaGetLastError();
    if (cudaSuccess != result) {
        DOCA_LOG(LOG_ERR, "[%s:%d] cuda failed with %s", __FILE__, __LINE__,
                 cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    if (cuda_blocks != 1) {
        DOCA_LOG(LOG_ERR, "The kernel supports only 1 CUDA Block, requested cuda_blocks=%u",
                 cuda_blocks);
        return DOCA_ERROR_BAD_STATE;
    }

    if (cuda_threads != 1) {
        DOCA_LOG(LOG_ERR, "The kernel supports only 1 CUDA Thread, requested cuda_threads=%u",
                 cuda_threads);
        return DOCA_ERROR_BAD_STATE;
    }

    if (is_client) {
        if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF)
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB)
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_NO_DBR)
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_NO_DBR>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY)
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW)
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else
            write_lat<true, DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
    } else {
        if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF)
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_BF>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB)
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_NO_DBR)
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_NO_DBR>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY)
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else if (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW)
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_CPU_PROXY_FREE_FLOW>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
        else
            write_lat<false, DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO>
                <<<cuda_blocks, cuda_threads, 0, stream>>>(
                    qp, start_iters, num_iters, size, local_poll_buf, local_poll_mkey,
                    local_post_buf, local_post_mkey, dst_buf, dst_buf_mkey, qp_in_shared_memory);
    }

    result = cudaGetLastError();
    if (cudaSuccess != result) {
        DOCA_LOG(LOG_ERR, "[%s:%d] cuda failed with %s", __FILE__, __LINE__,
                 cudaGetErrorString(result));
        return DOCA_ERROR_BAD_STATE;
    }

    return DOCA_SUCCESS;
}
}
