#include <stdio.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#include <chrono>
#include <cstdio>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <iostream>
#include <vector>

#include "MinMax.hh"  // INF
#include "Power.cuh"

namespace sta {

#define NUM_BLOCKS(n, block_size) (((n) + (block_size) - 1) / (block_size))
#define THREAD_PER_BLOCK 64
#define REDUCE_BLOCK_SIZE 256

#define CHECK_CUDA_ERROR(val) check((val), #val, __FILE__, __LINE__)
bool check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Runtime Error at: " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        // We don't exit when we encounter CUDA errors in this example.
        // std::exit(EXIT_FAILURE);
        return false;
    }
    return true;
}

#define CHECK_LAST_CUDA_ERROR() checkLast(__FILE__, __LINE__)
bool checkLast(const char* const file, const int line) {
    cudaError_t const err{cudaGetLastError()};
    if (err != cudaSuccess) {
        std::cerr << "CUDA Runtime Error at: " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << std::endl;
        // We don't exit when we encounter CUDA errors in this example.
        // std::exit(EXIT_FAILURE);
        return false;
    }
    return true;
}

__global__ void reduce(int const* data, int* result, int N) {
    constexpr int block_size = REDUCE_BLOCK_SIZE;
    using BlockReduce = cub::BlockReduce<int, block_size>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int const index = threadIdx.x + blockIdx.x * blockDim.x;
    int sum = 0;
    if (index < N) {
        sum += data[index];
    }
    sum = BlockReduce(temp_storage).Sum(sum);

    if (threadIdx.x == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> atomic_result(*result);
        atomic_result.fetch_add(sum, cuda::memory_order_relaxed);
    }
}

__global__ void updatePinChanged(int* this_changed_levelized, int* next_changed_levelized, int numPins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPins) {
        this_changed_levelized[idx] = next_changed_levelized[idx];
        next_changed_levelized[idx] = 0;
    }
}

__device__ int setActivityCheckDevice(float* pin_activities,
                                      float* pin_duties,
                                      int* pin_origin,
                                      int* pin_changed,
                                      int pin_id,
                                      float new_activities,
                                      float new_duties,
                                      int new_origin) {
    float activity_delta = abs(pin_activities[pin_id] - new_activities);
    float duty_delta = abs(pin_duties[pin_id] - new_duties);
    if (activity_delta > 0.001 || duty_delta > 0.001 || pin_origin[pin_id] != new_origin) {
        pin_activities[pin_id] = new_activities;
        pin_duties[pin_id] = new_duties;
        pin_origin[pin_id] = new_origin;
        pin_changed[pin_id] = 1;
        // if (pin_id == 602) {
        //     printf("%.4f %.4f %d\n", pin_activities[pin_id], pin_duties[pin_id], pin_origin[pin_id]);
        //     printf("%.4f %.4f %d\n", new_activities, new_duties, new_origin);
        // }
        return 1;
    } else {
        return 0;
    }
}

__device__ int evalLibCellFuncDeviceForAct(int* func_seq,
                                           int* func_id_seq,
                                           int* pin_is_constant,
                                           int* pin_is_clock,
                                           float* pin_clock_duty,
                                           float* pin_activities,
                                           float* pin_duties,
                                           int* pin_origins,
                                           int* pin_changed,
                                           float* stack_duties,
                                           float* stack_activities,
                                           int* stack_origin,
                                           int* power_pin_id2pin_id,
                                           int* power_pin_id2seqpin_id,
                                           int powerOffset,
                                           int func_len,
                                           int numPins,
                                           bool cofactor_positive) {
    int stack_ptr = 0;
    for (int idx = 0; idx < func_len; idx++) {
        int op = func_seq[idx];
        int port_id = func_id_seq[idx];
        int power_pinId = powerOffset + port_id;
        if (op == -11) {
            // act_op_cofactor_port
            if (cofactor_positive) {
                // constant 1
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 1.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else {
                // constant 0
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            }
        } else if (op == -13) {
            // act_op_seq_port
            int curr_seqpin_id = power_pin_id2seqpin_id[power_pinId] + numPins;
            int origin = pin_origins[curr_seqpin_id];
            if (pin_changed[curr_seqpin_id] && origin != 0) {
                // seq pin
                stack_activities[stack_ptr] = pin_activities[curr_seqpin_id];
                stack_duties[stack_ptr] = pin_duties[curr_seqpin_id];
                stack_origin[stack_ptr] = origin;
                stack_ptr++;
            } else {
                // unknown
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -12) {
            // act_op_link_port
            int curr_pin_id = power_pin_id2pin_id[power_pinId];
            int origin = pin_origins[curr_pin_id];
            if (pin_is_constant[curr_pin_id]) {
                // constant 0
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else if (pin_is_clock[curr_pin_id]) {
                if (pin_changed[curr_pin_id] && origin != 0) {
                    // pin
                    stack_activities[stack_ptr] = pin_activities[curr_pin_id];
                    stack_duties[stack_ptr] = pin_duties[curr_pin_id];
                    stack_origin[stack_ptr] = 1;  // propagated
                    stack_ptr++;
                } else {
                    // clock pin
                    stack_activities[stack_ptr] = 2.0;
                    stack_duties[stack_ptr] = pin_clock_duty[curr_pin_id];
                    stack_origin[stack_ptr] = 3;  // clock
                    stack_ptr++;
                }
            } else if (pin_changed[curr_pin_id] && origin != 0) {
                // pin
                stack_activities[stack_ptr] = pin_activities[curr_pin_id];
                stack_duties[stack_ptr] = pin_duties[curr_pin_id];
                stack_origin[stack_ptr] = 1;  // propagated
                stack_ptr++;
            } else {
                // unknown
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -1) {
            // Constant One
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 1.0;
            stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -2) {
            // Constant Zero
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -3) {
            // NOT
            stack_ptr--;
            float activity = stack_activities[stack_ptr];
            float duty = stack_duties[stack_ptr];
            // int origin = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity;
            stack_duties[stack_ptr] = 1.0 - duty;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -4) {
            // OR
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            float p1 = 1.0 - duty1;
            float p2 = 1.0 - duty2;
            stack_activities[stack_ptr] = activity1 * p2 + activity2 * p1;
            stack_duties[stack_ptr] = 1.0 - p1 * p2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -5) {
            // AND
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity1 * duty2 + activity2 * duty1;
            stack_duties[stack_ptr] = duty1 * duty2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -6) {
            // XOR
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float d1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float d2 = stack_duties[stack_ptr];
            float p1 = d1 * (1.0 - d2);
            float p2 = (1.0 - d1) * d2;
            // int origin2 = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity1 + activity2;
            stack_duties[stack_ptr] = p1 + p2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -9) {
            // Global
            printf("Global not supported\n");
        } else if (op == -10) {
            // Unknown
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            stack_origin[stack_ptr] = 0;
            stack_ptr++;
            // printf("Unknown not supported\n");
        }
    }
    return stack_ptr;
}

__global__ void visitLevel(int* pin_id2from_pin_id,
                           int* pinIsLoad,
                           int* pinIsDriver,
                           int* pin_id2reg_id,
                           int* pinLevel,
                           int* pinIsConstant,
                           int* pinIsClock,
                           float* pinClockDuty,
                           float* pin_activities,
                           float* pin_duties,
                           int* pin_origin,
                           int* pin_changed,
                           float* stack_activities,
                           float* stack_duties,
                           int* stack_origin,
                           int* pin_adjs,
                           int* pin_adjs_range,
                           int* reg_adjs,
                           int* reg_adjs_range,
                           int* pin_id2power_pin_id,
                           int* power_pin_id2power_inst_id,
                           int* power_pin_ids_range,
                           int* power_pin_id2pin_id,
                           int* power_pin_id2seqpin_id,
                           int* expr_func,
                           int* expr_func_id,
                           int* expr_func_ranges,
                           int* pin_func_idx,
                           int* pin_func_range,
                           int* level_pin_ids,
                           int* level_pin_ids_range,
                           int* pin_id2level_vec_id,
                           int* this_changed_levelized,
                           int* next_changed_levelized,
                           int* reg_changed,
                           int l_offset,
                           int level,
                           int numLevelPins,
                           int numPins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numLevelPins) {
        if (this_changed_levelized[l_offset + idx] != 1) {
            return;
        }
        int pin_id = level_pin_ids[l_offset + idx];
        int changed = 0;
        if (pinIsLoad[pin_id] == 1) {
            int from_pin_id = pin_id2from_pin_id[pin_id];
            changed = setActivityCheckDevice(pin_activities,
                                             pin_duties,
                                             pin_origin,
                                             pin_changed,
                                             pin_id,
                                             pin_activities[from_pin_id],
                                             pin_duties[from_pin_id],
                                             1);
        }
        if (pinIsDriver[pin_id] == 1) {
            int func_start = pin_func_range[pin_id];
            int func_end = pin_func_range[pin_id + 1];
            int func_len = func_end - func_start;
            int exprId = pin_func_idx[pin_id];
            if (exprId != -1 && func_len > 0) {
                int power_pin_id = pin_id2power_pin_id[pin_id];
                int instId = power_pin_id2power_inst_id[power_pin_id];
                int powerOffset = power_pin_ids_range[instId];
                int stack_ptr = evalLibCellFuncDeviceForAct(expr_func + expr_func_ranges[exprId],
                                                            expr_func_id + expr_func_ranges[exprId],
                                                            pinIsConstant,
                                                            pinIsClock,
                                                            pinClockDuty,
                                                            pin_activities,
                                                            pin_duties,
                                                            pin_origin,
                                                            pin_changed,
                                                            stack_duties + func_start,
                                                            stack_activities + func_start,
                                                            stack_origin + func_start,
                                                            power_pin_id2pin_id,
                                                            power_pin_id2seqpin_id,
                                                            powerOffset,
                                                            func_len,
                                                            numPins,
                                                            true);
                if (stack_ptr != 1) {
                    printf("Error: Pin Stack not empty level %d, idx %d, stack_ptr %d func_len %d\n",
                           level,
                           idx,
                           stack_ptr,
                           func_len);
                    for (int func_idx = 0; func_idx < func_len; func_idx++) {
                        printf("%d ", expr_func[expr_func_ranges[exprId] + func_idx]);
                    }
                    printf("\n");
                }
            } else {
                printf("Error: Pin %d has no function, exprId = %d, func_len = %d, func_start %d, func_end %d\n", 
                                pin_id, exprId, func_len, func_start, func_end);
                stack_activities[func_start] = 0.0;
                stack_duties[func_start] = 0.0;
                stack_origin[func_start] = 0;
            }
            changed = setActivityCheckDevice(pin_activities,
                                             pin_duties,
                                             pin_origin,
                                             pin_changed,
                                             pin_id,
                                             stack_activities[func_start],
                                             stack_duties[func_start],
                                             stack_origin[func_start]);
        }
        if (changed == 1) {
            // enqueue reg pin in next pass
            int reg_id = pin_id2reg_id[pin_id];
            if (reg_id != -1) {
                reg_changed[reg_id] = 1;
                int reg_adj_start = reg_adjs_range[reg_id];
                int reg_adj_end = reg_adjs_range[reg_id + 1];
                for (int reg_adj_idx = reg_adj_start; reg_adj_idx < reg_adj_end; reg_adj_idx++) {
                    int reg_adj_pin_id = reg_adjs[reg_adj_idx];
                    int vec_id = pin_id2level_vec_id[reg_adj_pin_id];
                    // always visit reg_adj_pin in next pass
                    next_changed_levelized[vec_id] = 1;
                }
            }
            // enqueue adj pins
            int adj_start = pin_adjs_range[pin_id];
            int adj_end = pin_adjs_range[pin_id + 1];
            for (int adj_idx = adj_start; adj_idx < adj_end; adj_idx++) {
                int adj_pin_id = pin_adjs[adj_idx];
                int vec_id = pin_id2level_vec_id[adj_pin_id];
                if (pinLevel[adj_pin_id] <= level) {
                    // if the level of inserted adj vertices is smaller or equal to current level,
                    //    then we set the next_changed_levelized to 1 instead of this_changed_levelized
                    next_changed_levelized[vec_id] = 1;
                } else {
                    this_changed_levelized[vec_id] = 1;
                }
            }
        }
    }
}

__global__ void visitSeqPin(int* reg_changed,
                            int* pin_id2reg_id,
                            int* pinIsConstant,
                            int* pinIsClock,
                            float* pinClockDuty,
                            int* seq_pins_isreg,
                            int* seq_pin_id2reg_id,
                            float* pin_activities,
                            float* pin_duties,
                            int* pin_origin,
                            int* pin_changed,
                            float* stack_activities,
                            float* stack_duties,
                            int* stack_origin,
                            int* seqpin_id2power_pin_id,
                            int* power_pin_id2power_inst_id,
                            int* power_pin_ids_range,
                            int* power_pin_id2pin_id,
                            int* power_pin_id2seqpin_id,
                            int* seqExpr_func,
                            int* seqExpr_func_id,
                            int* seqExpr_func_ranges,
                            int* pin_func_idx,
                            int* pin_func_range,
                            int numPins,
                            int numSeqPins) {
    int seq_pin_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_pin_id < numSeqPins) {
        int reg_idx = seq_pin_id2reg_id[seq_pin_id];
        if (reg_changed[reg_idx] != 1) {
            return;
        }
        int func_start = pin_func_range[numPins + seq_pin_id];
        int func_end = pin_func_range[numPins + seq_pin_id + 1];
        int func_len = func_end - func_start;
        int seqExprId = pin_func_idx[numPins + seq_pin_id];
        if (seqExprId != -1 && func_len > 0) {
            int power_pin_id = seqpin_id2power_pin_id[seq_pin_id];
            int instId = power_pin_id2power_inst_id[power_pin_id];
            int powerOffset = power_pin_ids_range[instId];

            int stack_ptr = evalLibCellFuncDeviceForAct(seqExpr_func + seqExpr_func_ranges[seqExprId],
                                                        seqExpr_func_id + seqExpr_func_ranges[seqExprId],
                                                        pinIsConstant,
                                                        pinIsClock,
                                                        pinClockDuty,
                                                        pin_activities,
                                                        pin_duties,
                                                        pin_origin,
                                                        pin_changed,
                                                        stack_duties + func_start,
                                                        stack_activities + func_start,
                                                        stack_origin + func_start,
                                                        power_pin_id2pin_id,
                                                        power_pin_id2seqpin_id,
                                                        powerOffset,
                                                        func_len,
                                                        numPins,
                                                        true);
            if (stack_ptr != 1) {
                printf("Error: SeqPin Stack not empty, seq_pin_id %d stack_ptr %d\n", seq_pin_id, stack_ptr);
            }
        } else {
            // printf("Error: SeqPin %d has no function\n", seq_pin_id);
            stack_activities[func_start] = 0.0;
            stack_duties[func_start] = 0.0;
            // stack_origin[func_start] = 0;
        }
        float activity = stack_activities[func_start];
        float duty = stack_duties[func_start];
        int invert = seq_pin_id % 2;
        if (activity > 1.0 && (seq_pins_isreg[seq_pin_id] == 1)) {
            activity = 1.0;
        }
        if (invert == 1) {
            duty = 1.0 - duty;
        }
        pin_activities[numPins + seq_pin_id] = activity;
        pin_duties[numPins + seq_pin_id] = duty;
        pin_origin[numPins + seq_pin_id] = 1;  // propagated
        pin_changed[numPins + seq_pin_id] = 1;
        // printf("SeqPin %.4f %.4f %i\n", pin_activities[602], pin_duties[602], pin_origin[602]);
    }
}

__global__ void findInitialChanged(int* isInputPin,
                                   int* pin_adjs,
                                   int* pin_adjs_range,
                                   int* pin_id2level_vec_id,
                                   int* initial_changed_levelized,
                                   int numPins) {
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid < numPins) {
        int isInput = isInputPin[pid];
        if (isInput == 1) {
            for (int idx = pin_adjs_range[pid]; idx < pin_adjs_range[pid + 1]; idx++) {
                int changed_idx = pin_adjs[idx];
                int vec_id = pin_id2level_vec_id[changed_idx];
                initial_changed_levelized[vec_id] = 1;
            }
        }
    }
}

GPUPowerAnalysis::GPUPowerAnalysis(int device_id_) {
    device_id = device_id_;
    cudaSetDevice(device_id);
    cudaDeviceSynchronize();
}

void GPUPowerAnalysis::initializeGPU(std::vector<int>& h_pin_id2from_pin_id,
                                     std::vector<int>& h_isInputPin,
                                     std::vector<int>& h_pinIsLoad,
                                     std::vector<int>& h_pinIsDriver,
                                     std::vector<int>& h_pin_id2reg_id,
                                     std::vector<int>& h_pinLevel,
                                     std::vector<int>& h_pinIsClock,
                                     std::vector<int>& h_pinIsConstant,
                                     std::vector<float>& h_pinClockDuty,
                                     std::vector<int>& h_pin_adjs,
                                     std::vector<int>& h_pin_adjs_range,
                                     std::vector<int>& h_reg_adjs,
                                     std::vector<int>& h_reg_adjs_range,
                                     std::vector<int>& h_seq_pins_isreg,
                                     std::vector<int>& h_seq_pin_id2reg_id,
                                     std::vector<float>& h_pin_activities,
                                     std::vector<float>& h_pin_duties,
                                     std::vector<int>& h_pin_origin,
                                     std::vector<int>& h_pin_changed,
                                     std::vector<int>& h_pin_id2power_pin_id,
                                     std::vector<int>& h_power_pin_id2pin_id,
                                     std::vector<int>& h_seqpin_id2power_pin_id,
                                     std::vector<int>& h_power_pin_id2seqpin_id,
                                     std::vector<int>& h_power_pin_id2power_inst_id,
                                     std::vector<int>& h_inst_id2cell_id,
                                     std::vector<int>& h_power_pin_ids_range,
                                     std::vector<int>& h_port_ids_range,
                                     std::vector<int>& h_cellId2expr_ranges,
                                     std::vector<int>& h_expr_func,
                                     std::vector<int>& h_expr_func_id,
                                     std::vector<int>& h_expr_func_ranges,
                                     std::vector<int>& h_portHasExpr,
                                     std::vector<int>& h_cellId2seqExpr_ranges,
                                     std::vector<int>& h_seqExpr_func,
                                     std::vector<int>& h_seqExpr_func_id,
                                     std::vector<int>& h_seqExpr_func_ranges,
                                     std::vector<int>& h_portHasSeqExpr,
                                     std::vector<int>& h_level_pin_ids,
                                     std::vector<int>& h_level_pin_ids_range,
                                     std::vector<int>& h_pin_id2level_vec_id,
                                     int numPins_,
                                     int numSeqPins_,
                                     int numRegs_,
                                     int numLevels_,
                                     int device_id_) {
    device_id = device_id_;
    cudaSetDevice(device_id);

    numPins = numPins_;
    numSeqPins = numSeqPins_;
    numRegs = numRegs_;
    numLevels = numLevels_;

    std::vector<int> initial_changed_levelized(numPins, 0);

    level_pin_ids_range_cpu = std::move(h_level_pin_ids_range);

    // Copy data to GPU
    cudaMalloc(&pin_id2from_pin_id, h_pin_id2from_pin_id.size() * sizeof(int));
    cudaMemcpy(pin_id2from_pin_id,
               h_pin_id2from_pin_id.data(),
               h_pin_id2from_pin_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&isInputPin, h_isInputPin.size() * sizeof(int));
    cudaMemcpy(isInputPin, h_isInputPin.data(), h_isInputPin.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinIsLoad, h_pinIsLoad.size() * sizeof(int));
    cudaMemcpy(pinIsLoad, h_pinIsLoad.data(), h_pinIsLoad.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinIsDriver, h_pinIsDriver.size() * sizeof(int));
    cudaMemcpy(pinIsDriver, h_pinIsDriver.data(), h_pinIsDriver.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_id2reg_id, h_pin_id2reg_id.size() * sizeof(int));
    cudaMemcpy(pin_id2reg_id, h_pin_id2reg_id.data(), h_pin_id2reg_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinLevel, h_pinLevel.size() * sizeof(int));
    cudaMemcpy(pinLevel, h_pinLevel.data(), h_pinLevel.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinIsClock, h_pinIsClock.size() * sizeof(int));
    cudaMemcpy(pinIsClock, h_pinIsClock.data(), h_pinIsClock.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinIsConstant, h_pinIsConstant.size() * sizeof(int));
    cudaMemcpy(pinIsConstant, h_pinIsConstant.data(), h_pinIsConstant.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pinClockDuty, h_pinClockDuty.size() * sizeof(float));
    cudaMemcpy(pinClockDuty, h_pinClockDuty.data(), h_pinClockDuty.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_adjs, h_pin_adjs.size() * sizeof(int));
    cudaMemcpy(pin_adjs, h_pin_adjs.data(), h_pin_adjs.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_adjs_range, h_pin_adjs_range.size() * sizeof(int));
    cudaMemcpy(pin_adjs_range, h_pin_adjs_range.data(), h_pin_adjs_range.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&reg_adjs, h_reg_adjs.size() * sizeof(int));
    cudaMemcpy(reg_adjs, h_reg_adjs.data(), h_reg_adjs.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&reg_adjs_range, h_reg_adjs_range.size() * sizeof(int));
    cudaMemcpy(reg_adjs_range, h_reg_adjs_range.data(), h_reg_adjs_range.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&seq_pins_isreg, h_seq_pins_isreg.size() * sizeof(int));
    cudaMemcpy(seq_pins_isreg, h_seq_pins_isreg.data(), h_seq_pins_isreg.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&seq_pin_id2reg_id, h_seq_pin_id2reg_id.size() * sizeof(int));
    cudaMemcpy(seq_pin_id2reg_id,
               h_seq_pin_id2reg_id.data(),
               h_seq_pin_id2reg_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&pin_activities, h_pin_activities.size() * sizeof(float));
    cudaMemcpy(
        pin_activities, h_pin_activities.data(), h_pin_activities.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_duties, h_pin_duties.size() * sizeof(float));
    cudaMemcpy(pin_duties, h_pin_duties.data(), h_pin_duties.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_origin, h_pin_origin.size() * sizeof(int));
    cudaMemcpy(pin_origin, h_pin_origin.data(), h_pin_origin.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_changed, h_pin_changed.size() * sizeof(int));
    cudaMemcpy(pin_changed, h_pin_changed.data(), h_pin_changed.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_id2power_pin_id, h_pin_id2power_pin_id.size() * sizeof(int));
    cudaMemcpy(pin_id2power_pin_id,
               h_pin_id2power_pin_id.data(),
               h_pin_id2power_pin_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&power_pin_id2pin_id, h_power_pin_id2pin_id.size() * sizeof(int));
    cudaMemcpy(power_pin_id2pin_id,
               h_power_pin_id2pin_id.data(),
               h_power_pin_id2pin_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&seqpin_id2power_pin_id, h_seqpin_id2power_pin_id.size() * sizeof(int));
    cudaMemcpy(seqpin_id2power_pin_id,
               h_seqpin_id2power_pin_id.data(),
               h_seqpin_id2power_pin_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&power_pin_id2seqpin_id, h_power_pin_id2seqpin_id.size() * sizeof(int));
    cudaMemcpy(power_pin_id2seqpin_id,
               h_power_pin_id2seqpin_id.data(),
               h_power_pin_id2seqpin_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);

    cudaMalloc(&power_pin_id2power_inst_id, h_power_pin_id2power_inst_id.size() * sizeof(int));
    cudaMemcpy(power_pin_id2power_inst_id,
               h_power_pin_id2power_inst_id.data(),
               h_power_pin_id2power_inst_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&inst_id2cell_id, h_inst_id2cell_id.size() * sizeof(int));
    cudaMemcpy(
        inst_id2cell_id, h_inst_id2cell_id.data(), h_inst_id2cell_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&power_pin_ids_range, h_power_pin_ids_range.size() * sizeof(int));
    cudaMemcpy(power_pin_ids_range,
               h_power_pin_ids_range.data(),
               h_power_pin_ids_range.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&port_ids_range, h_port_ids_range.size() * sizeof(int));
    cudaMemcpy(port_ids_range, h_port_ids_range.data(), h_port_ids_range.size() * sizeof(int), cudaMemcpyHostToDevice);

    cudaMalloc(&cellId2expr_ranges, h_cellId2expr_ranges.size() * sizeof(int));
    cudaMemcpy(cellId2expr_ranges,
               h_cellId2expr_ranges.data(),
               h_cellId2expr_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&expr_func, h_expr_func.size() * sizeof(int));
    cudaMemcpy(expr_func, h_expr_func.data(), h_expr_func.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&expr_func_id, h_expr_func_id.size() * sizeof(int));
    cudaMemcpy(expr_func_id, h_expr_func_id.data(), h_expr_func_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&expr_func_ranges, h_expr_func_ranges.size() * sizeof(int));
    cudaMemcpy(
        expr_func_ranges, h_expr_func_ranges.data(), h_expr_func_ranges.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&portHasExpr, h_portHasExpr.size() * sizeof(int));
    cudaMemcpy(portHasExpr, h_portHasExpr.data(), h_portHasExpr.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&cellId2seqExpr_ranges, h_cellId2seqExpr_ranges.size() * sizeof(int));
    cudaMemcpy(cellId2seqExpr_ranges,
               h_cellId2seqExpr_ranges.data(),
               h_cellId2seqExpr_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&seqExpr_func, h_seqExpr_func.size() * sizeof(int));
    cudaMemcpy(seqExpr_func, h_seqExpr_func.data(), h_seqExpr_func.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&seqExpr_func_id, h_seqExpr_func_id.size() * sizeof(int));
    cudaMemcpy(
        seqExpr_func_id, h_seqExpr_func_id.data(), h_seqExpr_func_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&seqExpr_func_ranges, h_seqExpr_func_ranges.size() * sizeof(int));
    cudaMemcpy(seqExpr_func_ranges,
               h_seqExpr_func_ranges.data(),
               h_seqExpr_func_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&portHasSeqExpr, h_portHasSeqExpr.size() * sizeof(int));
    cudaMemcpy(portHasSeqExpr, h_portHasSeqExpr.data(), h_portHasSeqExpr.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&level_pin_ids, h_level_pin_ids.size() * sizeof(int));
    cudaMemcpy(level_pin_ids, h_level_pin_ids.data(), h_level_pin_ids.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&level_pin_ids_range, h_level_pin_ids_range.size() * sizeof(int));
    cudaMemcpy(level_pin_ids_range,
               h_level_pin_ids_range.data(),
               h_level_pin_ids_range.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&pin_id2level_vec_id, h_pin_id2level_vec_id.size() * sizeof(int));
    cudaMemcpy(pin_id2level_vec_id,
               h_pin_id2level_vec_id.data(),
               h_pin_id2level_vec_id.size() * sizeof(int),
               cudaMemcpyHostToDevice);

    // corresponding to level, ranged by level_pin_ids_range
    cudaMalloc(&this_changed_levelized, sizeof(int) * numPins);
    cudaMalloc(&next_changed_levelized, sizeof(int) * numPins);

    cudaMalloc(&reg_changed, sizeof(int) * numRegs);
    cudaMemset(reg_changed, 0, sizeof(int) * numRegs);
}

GPUPowerAnalysis::~GPUPowerAnalysis() {
    cudaFree(pin_id2from_pin_id);
    cudaFree(isInputPin);
    cudaFree(pinIsLoad);
    cudaFree(pinIsDriver);
    cudaFree(pin_id2reg_id);
    cudaFree(pinLevel);
    cudaFree(pinIsClock);
    cudaFree(pinIsConstant);
    cudaFree(pinClockDuty);
    cudaFree(pin_adjs);
    cudaFree(pin_adjs_range);
    cudaFree(reg_adjs);
    cudaFree(reg_adjs_range);
    cudaFree(seq_pins_isreg);
    cudaFree(seq_pin_id2reg_id);
    cudaFree(pin_activities);
    cudaFree(pin_duties);
    cudaFree(pin_origin);

    cudaFree(pin_id2power_pin_id);
    cudaFree(power_pin_id2pin_id);
    cudaFree(seqpin_id2power_pin_id);
    cudaFree(power_pin_id2seqpin_id);
    cudaFree(power_pin_id2power_inst_id);
    cudaFree(inst_id2cell_id);
    cudaFree(power_pin_ids_range);
    cudaFree(port_ids_range);
    cudaFree(cellId2expr_ranges);
    cudaFree(expr_func);
    cudaFree(expr_func_id);
    cudaFree(expr_func_ranges);
    cudaFree(portHasExpr);
    cudaFree(cellId2seqExpr_ranges);
    cudaFree(seqExpr_func);
    cudaFree(seqExpr_func_id);
    cudaFree(seqExpr_func_ranges);
    cudaFree(portHasSeqExpr);
    cudaFree(level_pin_ids);
    cudaFree(level_pin_ids_range);
    cudaFree(pin_id2level_vec_id);

    cudaFree(this_changed_levelized);
    cudaFree(next_changed_levelized);
    cudaFree(stack_activities);
    cudaFree(stack_duties);
    cudaFree(stack_origin);

    cudaFree(reg_changed);
    cudaFree(pin_changed);

    cudaFree(pin_func_range);
    cudaFree(pin_func_idx);
}

__global__ void assignPinFunclen(int* pin_id2power_pin_id,
                                 int* seqpin_id2power_pin_id,
                                 int* power_pin_id2power_inst_id,
                                 int* inst_id2cell_id,
                                 int* power_pin_ids_range,
                                 int* cellId2expr_ranges,
                                 int* expr_func,
                                 int* expr_func_id,
                                 int* expr_func_ranges,
                                 int* portHasExpr,
                                 int* cellId2seqExpr_ranges,
                                 int* seqExpr_func,
                                 int* seqExpr_func_id,
                                 int* seqExpr_func_ranges,
                                 int* portHasSeqExpr,
                                 int* pin_func_len,
                                 int* pin_func_idx,
                                 int numPins,
                                 int numSeqPins,
                                 int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // int debugg = 0;
    // if(idx==488280) debugg = 1;
    // if(debugg) printf("logging assignPinFunclen. idx = %d\n", idx);
    if (idx < numItems) {
        pin_func_idx[idx] = -1;
        // if(debugg) printf("logging idx = %d, numPins = %d\n", idx, numPins);
        if (idx < numPins) {
            // comb pin
            int pin_id = idx;
            int power_pin_id = pin_id2power_pin_id[pin_id];
            // if(debugg)
            // {
            //     printf("pin id = %d, power_pin_id = %d\n", pin_id, power_pin_id);
            // }
            if (power_pin_id != -1) {
                // power_pin_id == -1 is IOPIN, should not consider cell/inst/port_func
                int instId = power_pin_id2power_inst_id[power_pin_id];
                int cellId = inst_id2cell_id[instId];
                if (cellId2expr_ranges[cellId] != cellId2expr_ranges[cellId + 1]) {
                    // cell has port funcs
                    int portId = power_pin_id - power_pin_ids_range[instId];
                    int exprId = cellId2expr_ranges[cellId] + portId;
                    if (portHasExpr[exprId]) {
                        pin_func_len[idx] = expr_func_ranges[exprId + 1] - expr_func_ranges[exprId];
                        pin_func_idx[idx] = exprId;//@@
                        // if(pin_func_len[idx]==0)
                        // {
                        //     printf("logging normal pin_func_len[%d] = %d, pin_func_idx[%d] = %d\n",
                        //         idx, pin_func_len[idx], idx, pin_func_idx[idx]);
                        // }
                    }
                }
            }
        } else {
            int seqpin_id = idx - numPins;
            int power_pin_id = seqpin_id2power_pin_id[seqpin_id];
            if (power_pin_id != -1) {
                int instId = power_pin_id2power_inst_id[power_pin_id];
                int cellId = inst_id2cell_id[instId];
                if (cellId2seqExpr_ranges[cellId] != cellId2seqExpr_ranges[cellId + 1]) {
                    int seqExprId = cellId2seqExpr_ranges[cellId];
                    if (portHasSeqExpr[seqExprId]) {
                        pin_func_len[idx] = seqExpr_func_ranges[seqExprId + 1] - seqExpr_func_ranges[seqExprId];
                        pin_func_idx[idx] = seqExprId;
                        // if(pin_func_len[idx]==0)
                        // {
                        //     printf("logging seq pin_func_len[%d] = %d, pin_func_idx[%d] = %d\n",
                        //         idx, pin_func_len[idx], idx, pin_func_idx[idx]);
                        // }
                    }
                }
            }
        }
        // if(debugg)
        // printf("returning assignPinFunclen. logging pin_func_len[%d] = %d, pin_func_idx[%d] = %d\n",
        //     idx, pin_func_len[idx], idx, pin_func_idx[idx]);
    }
}

__global__ void exclusiveSumKernel(int* input, int* output, int size) {
    // 一个简单的串行实现
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output[0] = 0;  // 第一个元素为0（排他前缀和）
        for (int i = 1; i <= size; i++) {
            output[i] = output[i-1] + input[i-1];
        }
    }
}

void GPUPowerAnalysis::computeStackSize() {
    int* pin_func_len;

    cudaMalloc(&pin_func_len, sizeof(int) * (numPins + numSeqPins + 1));
    cudaMalloc(&pin_func_range, sizeof(int) * (numPins + numSeqPins + 1));
    cudaMalloc(&pin_func_idx, sizeof(int) * (numPins + numSeqPins));
    // Update Initial Changed Vec
    findInitialChanged<<<NUM_BLOCKS(numPins, THREAD_PER_BLOCK), THREAD_PER_BLOCK>>>(
        isInputPin, pin_adjs, pin_adjs_range, pin_id2level_vec_id, next_changed_levelized, numPins);
    cudaMemsetAsync(pin_func_len, 0, sizeof(int) * (numPins + numSeqPins + 1));
    assignPinFunclen<<<NUM_BLOCKS(numPins + numSeqPins, THREAD_PER_BLOCK), THREAD_PER_BLOCK>>>(
        pin_id2power_pin_id,
        seqpin_id2power_pin_id,
        power_pin_id2power_inst_id,
        inst_id2cell_id,
        power_pin_ids_range,
        cellId2expr_ranges,
        expr_func,
        expr_func_id,
        expr_func_ranges,//expr_func_ranges
        portHasExpr,
        cellId2seqExpr_ranges,
        seqExpr_func,
        seqExpr_func_id,
        seqExpr_func_ranges,
        portHasSeqExpr,
        pin_func_len,
        pin_func_idx,
        numPins,
        numSeqPins,
        numPins + numSeqPins);
    // CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // Add debug print for expr_func_ranges
    // std::vector<int> expr_func_ranges_cpu;
    // size_t expr_func_ranges_size;
    // cudaMemGetInfo(nullptr, &expr_func_ranges_size); // Get total size of GPU memory
    // expr_func_ranges_cpu.resize(expr_func_ranges_size / sizeof(int)); // Temporary large allocation
    // cudaMemcpy(expr_func_ranges_cpu.data(), expr_func_ranges, expr_func_ranges_size, cudaMemcpyDeviceToHost);
    
    // Debug expr_func_ranges
    // printf("expr_func_ranges values:\n");
    // for (int i = 0; i < 1000; i++) { // Print first 100 values for now
    //     printf("expr_func_ranges_cpu[%d] = %d \n", i, expr_func_ranges_cpu[i]);
    // }
    // printf("\n");

    // Determine temporary device storage requirements
    // void* d_temp_storage = nullptr;
    // size_t temp_storage_bytes = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storage, temp_storage_bytes, pin_func_len, pin_func_range, numPins + numSeqPins + 1);

    // // Allocate temporary storage
    // cudaMalloc(&d_temp_storage, temp_storage_bytes);
    // // Run exclusive prefix sum
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storage, temp_storage_bytes, pin_func_len, pin_func_range, numPins + numSeqPins + 1);
    exclusiveSumKernel<<<1, 1>>>(pin_func_len, pin_func_range, numPins + numSeqPins);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    int* totalFuncSize_cpu = new int[1];

    cudaMemcpy(totalFuncSize_cpu, pin_func_range + numPins + numSeqPins, sizeof(int), cudaMemcpyDeviceToHost);

    // Add debug print for pin_func_idx
    // std::vector<int> pin_func_idx_cpu(numPins + numSeqPins);
    // std::vector<int> pin_func_range_cpu(numPins + numSeqPins);
    // std::vector<int> pin_func_len_cpu(numPins + numSeqPins);
    // cudaMemcpy(pin_func_idx_cpu.data(), pin_func_idx, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // cudaMemcpy(pin_func_range_cpu.data(), pin_func_range, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // cudaMemcpy(pin_func_len_cpu.data(), pin_func_len, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // printf("pin_func_idx values:\n");//@@
    // for (int i = 0; i < numPins + numSeqPins; i++) {
    //     printf("pin_func_idx_cpu[%d] %d, pin_func_range_cpu[%d] = %d, pin_func_len_cpu[%d] = %d\n", 
    //         i, pin_func_idx_cpu[i], i, pin_func_range_cpu[i], i, pin_func_len_cpu[i]);
    // }
    // printf("\n");
    // fflush(0);


    cudaMalloc(&stack_activities, sizeof(float) * totalFuncSize_cpu[0]);
    cudaMalloc(&stack_duties, sizeof(float) * totalFuncSize_cpu[0]);
    cudaMalloc(&stack_origin, sizeof(int) * totalFuncSize_cpu[0]);

    // int numItems = numPins + numSeqPins + 1;
    // std::vector<int> pin_func_len_cpu(numPins + numSeqPins + 1);
    // cudaMemcpy(pin_func_len_cpu.data(), pin_func_len, sizeof(float) * numItems, cudaMemcpyDeviceToHost);
    // std::vector<int> pin_func_range_cpu(numPins + numSeqPins + 1);
    // cudaMemcpy(pin_func_range_cpu.data(), pin_func_range, sizeof(float) * numItems, cudaMemcpyDeviceToHost);
    // std::vector<int> pin_func_idx_cpu(numPins + numSeqPins);
    // cudaMemcpy(pin_func_idx_cpu.data(), pin_func_idx, sizeof(float) * numItems, cudaMemcpyDeviceToHost);
    // for (int i = numPins; i < numPins + 20; i++) {
    //     printf("%d ", pin_func_len_cpu[i]);
    // }
    // printf("\n");
    // for (int i = numPins; i < numPins + 20; i++) {
    //     printf("%d ", pin_func_range_cpu[i]);
    // }
    // printf("\n");
    // for (int i = numPins; i < numPins + 20; i++) {
    //     printf("%d ", pin_func_idx_cpu[i]);
    // }
    // printf("\n");

    cudaFree(pin_func_len);
    delete[] totalFuncSize_cpu;
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}

void GPUPowerAnalysis::ensureActivities() {
    // Ensure activities
    computeStackSize();
    constexpr bool debug_pass = false;
    constexpr bool sync_gpu = true;
    constexpr int max_activity_passes_ = 100;
    if (max_activity_passes_ == 0) {
        printf("Max passes must be larger than 0.\n");
    }

    // for reduction
    int* num_reg_changed;
    cudaMalloc(&num_reg_changed, sizeof(int));
    int const num_reduce_blocks = (numRegs + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;

    cudaMemset(num_reg_changed, 0, sizeof(int));
    cudaMemset(reg_changed, 0, sizeof(int) * numRegs);
    for (int pass = 0; pass < max_activity_passes_; pass++) {
        // seedRegOutputActivities
        visitSeqPin<<<NUM_BLOCKS(numSeqPins, THREAD_PER_BLOCK), THREAD_PER_BLOCK>>>(reg_changed,
                                                                                    pin_id2reg_id,
                                                                                    pinIsConstant,
                                                                                    pinIsClock,
                                                                                    pinClockDuty,
                                                                                    seq_pins_isreg,
                                                                                    seq_pin_id2reg_id,
                                                                                    pin_activities,
                                                                                    pin_duties,
                                                                                    pin_origin,
                                                                                    pin_changed,
                                                                                    stack_activities,
                                                                                    stack_duties,
                                                                                    stack_origin,
                                                                                    seqpin_id2power_pin_id,
                                                                                    power_pin_id2power_inst_id,
                                                                                    power_pin_ids_range,
                                                                                    power_pin_id2pin_id,
                                                                                    power_pin_id2seqpin_id,
                                                                                    seqExpr_func,
                                                                                    seqExpr_func_id,
                                                                                    seqExpr_func_ranges,
                                                                                    pin_func_idx,
                                                                                    pin_func_range,
                                                                                    numPins,
                                                                                    numSeqPins);
        cudaMemset(reg_changed, 0, sizeof(int) * numRegs);
        updatePinChanged<<<NUM_BLOCKS(numPins, THREAD_PER_BLOCK), THREAD_PER_BLOCK>>>(
            this_changed_levelized, next_changed_levelized, numPins);
        // bfs.visit()
        for (int level = 0; level < numLevels; level++) {
            int l_offset = level_pin_ids_range_cpu[level];
            int numLevelPins = level_pin_ids_range_cpu[level + 1] - l_offset;
            // printf("entering here. flag3\n");
            // fflush(stdout);
            visitLevel<<<NUM_BLOCKS(numLevelPins, THREAD_PER_BLOCK), THREAD_PER_BLOCK>>>(pin_id2from_pin_id,
                                                                                         pinIsLoad,
                                                                                         pinIsDriver,
                                                                                         pin_id2reg_id,
                                                                                         pinLevel,
                                                                                         pinIsConstant,
                                                                                         pinIsClock,
                                                                                         pinClockDuty,
                                                                                         pin_activities,
                                                                                         pin_duties,
                                                                                         pin_origin,
                                                                                         pin_changed,
                                                                                         stack_activities,
                                                                                         stack_duties,
                                                                                         stack_origin,
                                                                                         pin_adjs,
                                                                                         pin_adjs_range,
                                                                                         reg_adjs,
                                                                                         reg_adjs_range,
                                                                                         pin_id2power_pin_id,
                                                                                         power_pin_id2power_inst_id,
                                                                                         power_pin_ids_range,
                                                                                         power_pin_id2pin_id,
                                                                                         power_pin_id2seqpin_id,
                                                                                         expr_func,
                                                                                         expr_func_id,
                                                                                         expr_func_ranges,
                                                                                         pin_func_idx,
                                                                                         pin_func_range,
                                                                                         level_pin_ids,
                                                                                         level_pin_ids_range,
                                                                                         pin_id2level_vec_id,
                                                                                         this_changed_levelized,
                                                                                         next_changed_levelized,
                                                                                         reg_changed,
                                                                                         l_offset,
                                                                                         level,
                                                                                         numLevelPins,
                                                                                         numPins);
            cudaDeviceSynchronize();
        }
        // ----- debug only -----
        if (sync_gpu) {
            reduce<<<num_reduce_blocks, REDUCE_BLOCK_SIZE>>>(reg_changed, num_reg_changed, numRegs);
            int* num_reg_changed_cpu = new int[1];
            cudaMemcpy(num_reg_changed_cpu, num_reg_changed, sizeof(int), cudaMemcpyDeviceToHost);
            int numRegChanged = num_reg_changed_cpu[0];
            delete[] num_reg_changed_cpu;
            if (debug_pass) {
                printf("Pass: %d #Regs: %d\n", pass, numRegChanged);
            }
            if (numRegChanged == 0) {
                break;
            }
            cudaMemset(num_reg_changed, 0, sizeof(int));
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            // std::vector<int> this_changed_levelized_cpu(numPins);
            // cudaMemcpy(this_changed_levelized_cpu.data(),
            //            this_changed_levelized,
            //            sizeof(int) * numPins,
            //            cudaMemcpyDeviceToHost);
            // int numPinsChanged = 0;
            // for (int i = 0; i < numPins; i++) {
            //     if (this_changed_levelized_cpu[i]) numPinsChanged++;
            // }
            // printf("Pass: %d #Regs: %d #Pins: %d\n", pass, numRegChanged, numPinsChanged);
            // cudaDeviceSynchronize();
            // ----------------------------------
        }
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    CHECK_CUDA_ERROR(cudaFree(num_reg_changed));
}

__global__ void doWhileLoopKernel(int* dPtr, int* num_reg_changed, int max_pass, cudaGraphConditionalHandle handle) {
    if (++(*dPtr) == max_pass || *num_reg_changed == 0) {
        cudaGraphSetConditional(handle, 0);
    }
    printf("GPU: Pass: %d #Regs: %d\n", *dPtr, *num_reg_changed);
    num_reg_changed[0] = 0;
}

__global__ void zeroArray(int* target, int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        target[idx] = 0;
    }
}

__global__ void setIntValue(int* target, int value) { target[0] = value; }

void GPUPowerAnalysis::ensureActivitiesCudaGraph() {
    computeStackSize();
    // Ensure activities
    constexpr int max_activity_passes_ = 100;
    constexpr bool enableSubGraph = true;
    if (max_activity_passes_ == 0) {
        printf("Max passes must be larger than 0.\n");
    }

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;

    constexpr int reduce_block_size = REDUCE_BLOCK_SIZE;
    constexpr int threads = THREAD_PER_BLOCK;

    // Allocate a byte of device memory to use as input
    int* dPtr;
    cudaMalloc(&dPtr, sizeof(int));

    // for reduction
    int* num_reg_changed;
    cudaMalloc(&num_reg_changed, sizeof(int));
    cudaMemset(num_reg_changed, 0, sizeof(int));
    int const num_reduce_blocks = (numRegs + reduce_block_size - 1) / reduce_block_size;

    // Move initlial data to this_vec and clear next_vec
    updatePinChanged<<<NUM_BLOCKS(numPins, threads), threads, 0>>>(
        this_changed_levelized, next_changed_levelized, numPins);

    // printf("simpleDoWhileGraph: Building graph...\n");
    cudaGraphCreate(&graph, 0);

    cudaGraphConditionalHandle handle;
    cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault);

    cudaGraphNodeParams cParams = {cudaGraphNodeTypeConditional};
    cParams.conditional.handle = handle;
    cParams.conditional.type = cudaGraphCondTypeWhile;
    cParams.conditional.size = 1;
    cudaGraphAddNode(&node, graph, NULL, 0, &cParams);

    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];

    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* dependencies;
    size_t numDependencies;

    cudaStream_t captureStream;
    cudaStreamCreate(&captureStream);

    cudaStreamBeginCaptureToGraph(captureStream, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
    // My functions
    // bfs.visit()
    for (int level = 0; level < numLevels; level++) {
        int l_offset = level_pin_ids_range_cpu[level];
        int numLevelPins = level_pin_ids_range_cpu[level + 1] - l_offset;
        // printf("entering here. flag2\n");
        // fflush(stdout);
        visitLevel<<<NUM_BLOCKS(numLevelPins, threads), threads, 0, captureStream>>>(pin_id2from_pin_id,
                                                                                     pinIsLoad,
                                                                                     pinIsDriver,
                                                                                     pin_id2reg_id,
                                                                                     pinLevel,
                                                                                     pinIsConstant,
                                                                                     pinIsClock,
                                                                                     pinClockDuty,
                                                                                     pin_activities,
                                                                                     pin_duties,
                                                                                     pin_origin,
                                                                                     pin_changed,
                                                                                     stack_activities,
                                                                                     stack_duties,
                                                                                     stack_origin,
                                                                                     pin_adjs,
                                                                                     pin_adjs_range,
                                                                                     reg_adjs,
                                                                                     reg_adjs_range,
                                                                                     pin_id2power_pin_id,
                                                                                     power_pin_id2power_inst_id,
                                                                                     power_pin_ids_range,
                                                                                     power_pin_id2pin_id,
                                                                                     power_pin_id2seqpin_id,
                                                                                     expr_func,
                                                                                     expr_func_id,
                                                                                     expr_func_ranges,
                                                                                     pin_func_idx,
                                                                                     pin_func_range,
                                                                                     level_pin_ids,
                                                                                     level_pin_ids_range,
                                                                                     pin_id2level_vec_id,
                                                                                     this_changed_levelized,
                                                                                     next_changed_levelized,
                                                                                     reg_changed,
                                                                                     l_offset,
                                                                                     level,
                                                                                     numLevelPins,
                                                                                     numPins);
    }
    if (enableSubGraph) {
        cudaGraphNode_t reduceNode;
        void* reduceKernelArgs[3];
        cudaGraphNodeParams reduceParams = {cudaGraphNodeTypeKernel};
        reduceParams.kernel.func = (void*)reduce;
        reduceParams.kernel.gridDim = dim3(num_reduce_blocks);
        reduceParams.kernel.blockDim = dim3(reduce_block_size);
        reduceParams.kernel.sharedMemBytes = 0;
        reduceParams.kernel.kernelParams = reduceKernelArgs;
        reduceKernelArgs[0] = &reg_changed;
        reduceKernelArgs[1] = &num_reg_changed;
        reduceKernelArgs[2] = &numRegs;

        cudaGraphNode_t visitSeqNode;
        void* visitSeqKernelArgs[26];
        cudaGraphNodeParams visitParams = {cudaGraphNodeTypeKernel};
        visitParams.kernel.func = (void*)visitSeqPin;
        visitParams.kernel.gridDim = dim3(NUM_BLOCKS(numSeqPins, threads));
        visitParams.kernel.blockDim = dim3(threads);
        visitParams.kernel.sharedMemBytes = 0;
        visitParams.kernel.kernelParams = visitSeqKernelArgs;
        visitSeqKernelArgs[0] = &reg_changed;
        visitSeqKernelArgs[1] = &pin_id2reg_id;
        visitSeqKernelArgs[2] = &pinIsConstant;
        visitSeqKernelArgs[3] = &pinIsClock;
        visitSeqKernelArgs[4] = &pinClockDuty;
        visitSeqKernelArgs[5] = &seq_pins_isreg;
        visitSeqKernelArgs[6] = &seq_pin_id2reg_id;
        visitSeqKernelArgs[7] = &pin_activities;
        visitSeqKernelArgs[8] = &pin_duties;
        visitSeqKernelArgs[9] = &pin_origin;
        visitSeqKernelArgs[10] = &pin_changed;
        visitSeqKernelArgs[11] = &stack_activities;
        visitSeqKernelArgs[12] = &stack_duties;
        visitSeqKernelArgs[13] = &stack_origin;
        visitSeqKernelArgs[14] = &seqpin_id2power_pin_id;
        visitSeqKernelArgs[15] = &power_pin_id2power_inst_id;
        visitSeqKernelArgs[16] = &power_pin_ids_range;
        visitSeqKernelArgs[17] = &power_pin_id2pin_id;
        visitSeqKernelArgs[18] = &power_pin_id2seqpin_id;
        visitSeqKernelArgs[19] = &seqExpr_func;
        visitSeqKernelArgs[20] = &seqExpr_func_id;
        visitSeqKernelArgs[21] = &seqExpr_func_ranges;
        visitSeqKernelArgs[22] = &pin_func_idx;
        visitSeqKernelArgs[23] = &pin_func_range;
        visitSeqKernelArgs[24] = &numPins;
        visitSeqKernelArgs[25] = &numSeqPins;

        cudaGraphNode_t updateNode;
        void* updateKernelArgs[3];
        cudaGraphNodeParams updateParams = {cudaGraphNodeTypeKernel};
        updateParams.kernel.func = (void*)updatePinChanged;
        updateParams.kernel.gridDim = dim3(NUM_BLOCKS(numPins, threads));
        updateParams.kernel.blockDim = dim3(threads);
        updateParams.kernel.sharedMemBytes = 0;
        updateParams.kernel.kernelParams = updateKernelArgs;
        updateKernelArgs[0] = &this_changed_levelized;
        updateKernelArgs[1] = &next_changed_levelized;
        updateKernelArgs[2] = &numPins;

        cudaGraphNode_t zeroNode;
        void* zeroKernelArgs[2];
        cudaGraphNodeParams zeroParams = {cudaGraphNodeTypeKernel};
        zeroParams.kernel.func = (void*)zeroArray;
        zeroParams.kernel.gridDim = dim3(NUM_BLOCKS(numRegs, threads));
        zeroParams.kernel.blockDim = dim3(threads);
        zeroParams.kernel.sharedMemBytes = 0;
        zeroParams.kernel.kernelParams = zeroKernelArgs;
        zeroKernelArgs[0] = &reg_changed;
        zeroKernelArgs[1] = &numRegs;

        CHECK_CUDA_ERROR(
            cudaStreamGetCaptureInfo(captureStream, &status, NULL, &bodyGraph, &dependencies, &numDependencies));
        // std::cout << "ptr " << dependencies[0] << " Depend: " << numDependencies << std::endl;
        // Execute reduce, visit, update in parallel graph node
        cudaGraphAddNode(&reduceNode, bodyGraph, NULL, 0, &reduceParams);
        cudaGraphAddNode(&visitSeqNode, bodyGraph, NULL, 0, &visitParams);
        cudaGraphAddNode(&updateNode, bodyGraph, NULL, 0, &updateParams);
        cudaGraphAddDependencies(bodyGraph, dependencies, &reduceNode, 1);
        cudaGraphAddDependencies(bodyGraph, dependencies, &visitSeqNode, 1);
        cudaGraphAddDependencies(bodyGraph, dependencies, &updateNode, 1);
        // We add zero node instead of set/add dependencies to capture stream for simplication
        // cudaStreamUpdateCaptureDependencies(captureStream, &reduceNode, 1, cudaStreamSetCaptureDependencies);
        // cudaStreamUpdateCaptureDependencies(captureStream, &visitSeqNode, 1, cudaStreamAddCaptureDependencies);
        // cudaStreamUpdateCaptureDependencies(captureStream, &updateNode, 1, cudaStreamAddCaptureDependencies);
        cudaGraphAddNode(&zeroNode, bodyGraph, NULL, 0, &zeroParams);
        cudaGraphAddDependencies(bodyGraph, &reduceNode, &zeroNode, 1);
        cudaGraphAddDependencies(bodyGraph, &visitSeqNode, &zeroNode, 1);
        cudaGraphAddDependencies(bodyGraph, &updateNode, &zeroNode, 1);
        cudaStreamUpdateCaptureDependencies(captureStream, &zeroNode, 1, cudaStreamSetCaptureDependencies);
        CHECK_CUDA_ERROR(
            cudaStreamGetCaptureInfo(captureStream, &status, NULL, &bodyGraph, &dependencies, &numDependencies));
        // std::cout << "ptr " << dependencies[0] << " Depend: " << numDependencies << std::endl;
    } else {
        visitSeqPin<<<NUM_BLOCKS(numSeqPins, threads), threads, 0, captureStream>>>(reg_changed,
                                                                                    pin_id2reg_id,
                                                                                    pinIsConstant,
                                                                                    pinIsClock,
                                                                                    pinClockDuty,
                                                                                    seq_pins_isreg,
                                                                                    seq_pin_id2reg_id,
                                                                                    pin_activities,
                                                                                    pin_duties,
                                                                                    pin_origin,
                                                                                    pin_changed,
                                                                                    stack_activities,
                                                                                    stack_duties,
                                                                                    stack_origin,
                                                                                    seqpin_id2power_pin_id,
                                                                                    power_pin_id2power_inst_id,
                                                                                    power_pin_ids_range,
                                                                                    power_pin_id2pin_id,
                                                                                    power_pin_id2seqpin_id,
                                                                                    seqExpr_func,
                                                                                    seqExpr_func_id,
                                                                                    seqExpr_func_ranges,
                                                                                    pin_func_idx,
                                                                                    pin_func_range,
                                                                                    numPins,
                                                                                    numSeqPins);
        reduce<<<num_reduce_blocks, reduce_block_size, 0, captureStream>>>(reg_changed, num_reg_changed, numRegs);
        updatePinChanged<<<NUM_BLOCKS(numPins, threads), threads, 0, captureStream>>>(
            this_changed_levelized, next_changed_levelized, numPins);
        zeroArray<<<NUM_BLOCKS(numRegs, threads), threads, 0, captureStream>>>(reg_changed, numRegs);
    }

    // CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    doWhileLoopKernel<<<1, 1, 0, captureStream>>>(dPtr, num_reg_changed, max_activity_passes_, handle);
    cudaStreamEndCapture(captureStream, nullptr);
    cudaStreamDestroy(captureStream);

    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Initialize device memory and launch the graph
    cudaMemsetAsync(dPtr, 0, sizeof(int));
    // setIntValue<<<1,1>>>(dPtr, 0);
    // printf("Host: Launching graph with loop counter set to 100\n");
    cudaGraphLaunch(graphExec, 0);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaFree(dPtr);
    cudaFree(num_reg_changed);

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}

void GPUPowerAnalysis::ensureActivitiesCudaGraphNoCondition() {
    computeStackSize();
    // Ensure activities
    constexpr int max_activity_passes_ = 100;
    constexpr bool enableSubGraph = true;
    if (max_activity_passes_ == 0) {
        printf("Max passes must be larger than 0.\n");
    }

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    // cudaGraphNode_t node;

    constexpr int reduce_block_size = REDUCE_BLOCK_SIZE;
    constexpr int threads = THREAD_PER_BLOCK;

    // Allocate a byte of device memory to use as input
    // int* dPtr;
    // cudaMalloc(&dPtr, sizeof(int));

    // for reduction
    int* num_reg_changed;
    cudaMalloc(&num_reg_changed, sizeof(int));
    cudaMemset(num_reg_changed, 0, sizeof(int));
    int const num_reduce_blocks = (numRegs + reduce_block_size - 1) / reduce_block_size;

    // Move initlial data to this_vec and clear next_vec
    updatePinChanged<<<NUM_BLOCKS(numPins, threads), threads, 0>>>(
        this_changed_levelized, next_changed_levelized, numPins);

    // printf("simpleDoWhileGraph: Building graph...\n");
    cudaGraphCreate(&graph, 0);

    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* dependencies;
    size_t numDependencies;

    cudaStream_t captureStream;
    cudaStreamCreate(&captureStream);

    // My functions
    // bfs.visit()
    cudaStreamBeginCapture(captureStream, cudaStreamCaptureModeGlobal);
    for (int level = 0; level < numLevels; level++) {
        int l_offset = level_pin_ids_range_cpu[level];
        int numLevelPins = level_pin_ids_range_cpu[level + 1] - l_offset;
        // printf("entering here. flag1\n");
        // fflush(stdout);
        visitLevel<<<NUM_BLOCKS(numLevelPins, threads), threads, 0, captureStream>>>(pin_id2from_pin_id,
                                                                                     pinIsLoad,
                                                                                     pinIsDriver,
                                                                                     pin_id2reg_id,
                                                                                     pinLevel,
                                                                                     pinIsConstant,
                                                                                     pinIsClock,
                                                                                     pinClockDuty,
                                                                                     pin_activities,
                                                                                     pin_duties,
                                                                                     pin_origin,
                                                                                     pin_changed,
                                                                                     stack_activities,
                                                                                     stack_duties,
                                                                                     stack_origin,
                                                                                     pin_adjs,
                                                                                     pin_adjs_range,
                                                                                     reg_adjs,
                                                                                     reg_adjs_range,
                                                                                     pin_id2power_pin_id,
                                                                                     power_pin_id2power_inst_id,
                                                                                     power_pin_ids_range,
                                                                                     power_pin_id2pin_id,
                                                                                     power_pin_id2seqpin_id,
                                                                                     expr_func,
                                                                                     expr_func_id,
                                                                                     expr_func_ranges,
                                                                                     pin_func_idx,
                                                                                     pin_func_range,
                                                                                     level_pin_ids,
                                                                                     level_pin_ids_range,
                                                                                     pin_id2level_vec_id,
                                                                                     this_changed_levelized,
                                                                                     next_changed_levelized,
                                                                                     reg_changed,
                                                                                     l_offset,
                                                                                     level,
                                                                                     numLevelPins,
                                                                                     numPins);
    }
    if (enableSubGraph) {
        cudaGraphNode_t reduceNode;
        void* reduceKernelArgs[3];
        cudaGraphNodeParams reduceParams = {cudaGraphNodeTypeKernel};
        reduceParams.kernel.func = (void*)reduce;
        reduceParams.kernel.gridDim = dim3(num_reduce_blocks);
        reduceParams.kernel.blockDim = dim3(reduce_block_size);
        reduceParams.kernel.sharedMemBytes = 0;
        reduceParams.kernel.kernelParams = reduceKernelArgs;
        reduceKernelArgs[0] = &reg_changed;
        reduceKernelArgs[1] = &num_reg_changed;
        reduceKernelArgs[2] = &numRegs;

        cudaGraphNode_t visitSeqNode;
        void* visitSeqKernelArgs[26];
        cudaGraphNodeParams visitParams = {cudaGraphNodeTypeKernel};
        visitParams.kernel.func = (void*)visitSeqPin;
        visitParams.kernel.gridDim = dim3(NUM_BLOCKS(numSeqPins, threads));
        visitParams.kernel.blockDim = dim3(threads);
        visitParams.kernel.sharedMemBytes = 0;
        visitParams.kernel.kernelParams = visitSeqKernelArgs;
        visitSeqKernelArgs[0] = &reg_changed;
        visitSeqKernelArgs[1] = &pin_id2reg_id;
        visitSeqKernelArgs[2] = &pinIsConstant;
        visitSeqKernelArgs[3] = &pinIsClock;
        visitSeqKernelArgs[4] = &pinClockDuty;
        visitSeqKernelArgs[5] = &seq_pins_isreg;
        visitSeqKernelArgs[6] = &seq_pin_id2reg_id;
        visitSeqKernelArgs[7] = &pin_activities;
        visitSeqKernelArgs[8] = &pin_duties;
        visitSeqKernelArgs[9] = &pin_origin;
        visitSeqKernelArgs[10] = &pin_changed;
        visitSeqKernelArgs[11] = &stack_activities;
        visitSeqKernelArgs[12] = &stack_duties;
        visitSeqKernelArgs[13] = &stack_origin;
        visitSeqKernelArgs[14] = &seqpin_id2power_pin_id;
        visitSeqKernelArgs[15] = &power_pin_id2power_inst_id;
        visitSeqKernelArgs[16] = &power_pin_ids_range;
        visitSeqKernelArgs[17] = &power_pin_id2pin_id;
        visitSeqKernelArgs[18] = &power_pin_id2seqpin_id;
        visitSeqKernelArgs[19] = &seqExpr_func;
        visitSeqKernelArgs[20] = &seqExpr_func_id;
        visitSeqKernelArgs[21] = &seqExpr_func_ranges;
        visitSeqKernelArgs[22] = &pin_func_idx;
        visitSeqKernelArgs[23] = &pin_func_range;
        visitSeqKernelArgs[24] = &numPins;
        visitSeqKernelArgs[25] = &numSeqPins;

        cudaGraphNode_t updateNode;
        void* updateKernelArgs[3];
        cudaGraphNodeParams updateParams = {cudaGraphNodeTypeKernel};
        updateParams.kernel.func = (void*)updatePinChanged;
        updateParams.kernel.gridDim = dim3(NUM_BLOCKS(numPins, threads));
        updateParams.kernel.blockDim = dim3(threads);
        updateParams.kernel.sharedMemBytes = 0;
        updateParams.kernel.kernelParams = updateKernelArgs;
        updateKernelArgs[0] = &this_changed_levelized;
        updateKernelArgs[1] = &next_changed_levelized;
        updateKernelArgs[2] = &numPins;

        cudaGraphNode_t zeroNode;
        void* zeroKernelArgs[2];
        cudaGraphNodeParams zeroParams = {cudaGraphNodeTypeKernel};
        zeroParams.kernel.func = (void*)zeroArray;
        zeroParams.kernel.gridDim = dim3(NUM_BLOCKS(numRegs, threads));
        zeroParams.kernel.blockDim = dim3(threads);
        zeroParams.kernel.sharedMemBytes = 0;
        zeroParams.kernel.kernelParams = zeroKernelArgs;
        zeroKernelArgs[0] = &reg_changed;
        zeroKernelArgs[1] = &numRegs;

        CHECK_CUDA_ERROR(
            cudaStreamGetCaptureInfo(captureStream, &status, NULL, &graph, &dependencies, &numDependencies));
        // std::cout << "ptr " << dependencies[0] << " Depend: " << numDependencies << std::endl;
        // Execute reduce, visit, update in parallel graph node
        cudaGraphAddNode(&reduceNode, graph, NULL, 0, &reduceParams);
        cudaGraphAddNode(&visitSeqNode, graph, NULL, 0, &visitParams);
        cudaGraphAddNode(&updateNode, graph, NULL, 0, &updateParams);
        cudaGraphAddDependencies(graph, dependencies, &reduceNode, 1);
        cudaGraphAddDependencies(graph, dependencies, &visitSeqNode, 1);
        cudaGraphAddDependencies(graph, dependencies, &updateNode, 1);
        // We add zero node instead of set/add dependencies to capture stream for simplication
        // cudaStreamUpdateCaptureDependencies(captureStream, &reduceNode, 1, cudaStreamSetCaptureDependencies);
        // cudaStreamUpdateCaptureDependencies(captureStream, &visitSeqNode, 1, cudaStreamAddCaptureDependencies);
        // cudaStreamUpdateCaptureDependencies(captureStream, &updateNode, 1, cudaStreamAddCaptureDependencies);
        cudaGraphAddNode(&zeroNode, graph, NULL, 0, &zeroParams);
        cudaGraphAddDependencies(graph, &reduceNode, &zeroNode, 1);
        cudaGraphAddDependencies(graph, &visitSeqNode, &zeroNode, 1);
        cudaGraphAddDependencies(graph, &updateNode, &zeroNode, 1);
        cudaStreamUpdateCaptureDependencies(captureStream, &zeroNode, 1, cudaStreamSetCaptureDependencies);
        CHECK_CUDA_ERROR(
            cudaStreamGetCaptureInfo(captureStream, &status, NULL, &graph, &dependencies, &numDependencies));
        // std::cout << "ptr " << dependencies[0] << " Depend: " << numDependencies << std::endl;
    } else {
        visitSeqPin<<<NUM_BLOCKS(numSeqPins, threads), threads, 0, captureStream>>>(reg_changed,
                                                                                    pin_id2reg_id,
                                                                                    pinIsConstant,
                                                                                    pinIsClock,
                                                                                    pinClockDuty,
                                                                                    seq_pins_isreg,
                                                                                    seq_pin_id2reg_id,
                                                                                    pin_activities,
                                                                                    pin_duties,
                                                                                    pin_origin,
                                                                                    pin_changed,
                                                                                    stack_activities,
                                                                                    stack_duties,
                                                                                    stack_origin,
                                                                                    seqpin_id2power_pin_id,
                                                                                    power_pin_id2power_inst_id,
                                                                                    power_pin_ids_range,
                                                                                    power_pin_id2pin_id,
                                                                                    power_pin_id2seqpin_id,
                                                                                    seqExpr_func,
                                                                                    seqExpr_func_id,
                                                                                    seqExpr_func_ranges,
                                                                                    pin_func_idx,
                                                                                    pin_func_range,
                                                                                    numPins,
                                                                                    numSeqPins);
        reduce<<<num_reduce_blocks, reduce_block_size, 0, captureStream>>>(reg_changed, num_reg_changed, numRegs);
        updatePinChanged<<<NUM_BLOCKS(numPins, threads), threads, 0, captureStream>>>(
            this_changed_levelized, next_changed_levelized, numPins);
        zeroArray<<<NUM_BLOCKS(numRegs, threads), threads, 0, captureStream>>>(reg_changed, numRegs);
    }
    cudaStreamEndCapture(captureStream, &graph);
    cudaStreamDestroy(captureStream);

    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // Initialize device memory and launch the graph
    // cudaMemsetAsync(dPtr, 0, sizeof(int));
    // setIntValue<<<1,1>>>(dPtr, 0);
    // printf("Host: Launching graph with loop counter set to 100\n");
    for (int pass = 0; pass < max_activity_passes_; pass++) {
        cudaGraphLaunch(graphExec, 0);
        cudaDeviceSynchronize();
        int* num_reg_changed_cpu = new int[1];
        cudaMemcpy(num_reg_changed_cpu, num_reg_changed, sizeof(int), cudaMemcpyDeviceToHost);
        int numRegChanged = num_reg_changed_cpu[0];
        delete[] num_reg_changed_cpu;
        // printf("Pass: %d #Regs: %d\n", pass, numRegChanged);
        if (numRegChanged == 0) {
            break;
        }
        cudaMemset(num_reg_changed, 0, sizeof(int));
        cudaDeviceSynchronize();
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    // cudaFree(dPtr);
    cudaFree(num_reg_changed);

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}

void GPUPowerAnalysis::copyToCpu() {
    // float* pin_activities_cpu2 = new float[numPins + numSeqPins];
    // float* pin_duties_cpu2 = new float[numPins + numSeqPins];
    // int* pin_origin_cpu2 = new int[numPins + numSeqPins];
    // cudaMemcpy(pin_activities_cpu2, pin_activities, sizeof(float) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // cudaMemcpy(pin_duties_cpu2, pin_duties, sizeof(float) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // cudaMemcpy(pin_origin_cpu2, pin_origin, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // printf("test %.4f %.4f %d\n", pin_activities_cpu2[602], pin_duties_cpu2[602], pin_origin_cpu2[602]);
    // Copy data back to CPU
    pin_activities_cpu.resize(numPins + numSeqPins);
    pin_duties_cpu.resize(numPins + numSeqPins);
    pin_origin_cpu.resize(numPins + numSeqPins);
    pin_changed_cpu.resize(numPins + numSeqPins);
    cudaMemcpy(
        pin_activities_cpu.data(), pin_activities, sizeof(float) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    cudaMemcpy(pin_duties_cpu.data(), pin_duties, sizeof(float) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    cudaMemcpy(pin_origin_cpu.data(), pin_origin, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    cudaMemcpy(pin_changed_cpu.data(), pin_changed, sizeof(int) * (numPins + numSeqPins), cudaMemcpyDeviceToHost);
    // printf("test2 %.4f %.4f %d\n", pin_activities_cpu[602], pin_duties_cpu[602], pin_origin_cpu[602]);
}

void GPUPowerAnalysisV2::initializeGPU(std::vector<int>& h_inst_id2cell_id,
                                       std::vector<int>& h_port_ids,
                                       std::vector<int>& h_port_ids_range,
                                       std::vector<int>& h_power_pin_ids_range,
                                       std::vector<int>& h_isAnyOutputs,
                                       std::vector<int>& h_isAnyInputs,
                                       std::vector<float>& h_portVolts,
                                       std::vector<float>& h_pin_load_cap,
                                       std::vector<float>& h_pin_clked_activity,
                                       std::vector<float>& h_pin_rise_slew,
                                       std::vector<float>& h_pin_fall_slew,
                                       std::vector<int>& h_pin_is_constant,
                                       std::vector<int>& h_pin_is_clock,
                                       std::vector<int>& h_pin_in_activity_map,
                                       std::vector<int>& h_pin_in_seq_activity_map,
                                       std::vector<float>& h_pin_activities,
                                       std::vector<float>& h_pin_duties,
                                       std::vector<int>& h_pin_origins,
                                       std::vector<float>& h_pin_clock_duty,
                                       int numInsts_,
                                       int numPins_,
                                       int numCells_,
                                       int device_id_,
                                       std::vector<int>& h_inPwrId2cellId,
                                       std::vector<int>& h_inPwrId2portId,
                                       std::vector<int>& h_inPwrType,
                                       std::vector<int>& h_cell2inPwr_range,
                                       std::vector<int>& h_inPwr_ranges,
                                       std::vector<float>& h_inScaleFactors,
                                       std::vector<int>& h_inOrders,
                                       std::vector<int>& h_inRisefalls,
                                       std::vector<int>& h_inPwr_axis_types,
                                       std::vector<int>& h_inPwr_axis_lens,
                                       std::vector<float>& h_inPwr_axis_vals,
                                       std::vector<float>& h_inPwr_table_vals,
                                       std::vector<int>& h_inPwr_axis_val_ranges,
                                       std::vector<int>& h_inPwr_table_val_ranges,
                                       std::vector<int>& h_inPwr_func,
                                       std::vector<int>& h_inPwr_func_id,
                                       std::vector<int>& h_inPwr_func_diff_duty,
                                       std::vector<int>& h_inPwr_func_ranges,
                                       std::vector<int>& h_outPwrId2cellId,
                                       std::vector<int>& h_outPwrId2portId,
                                       std::vector<int>& h_outPwrType,
                                       std::vector<int>& h_cell2outPwr_range,
                                       std::vector<int>& h_outPwr_ranges,
                                       std::vector<float>& h_outScaleFactors,
                                       std::vector<int>& h_outOrders,
                                       std::vector<int>& h_outRisefalls,
                                       std::vector<int>& h_outPwr_axis_types,
                                       std::vector<int>& h_outPwr_axis_lens,
                                       std::vector<float>& h_outPwr_axis_vals,
                                       std::vector<float>& h_outPwr_table_vals,
                                       std::vector<int>& h_outPwr_axis_val_ranges,
                                       std::vector<int>& h_outPwr_table_val_ranges,
                                       std::vector<int>& h_outPwrLinkPortId,
                                       std::vector<int>& h_outPwrRelatedPGPinId,
                                       std::vector<int>& h_outPwrHasRelatedPort,
                                       std::vector<int>& h_outPwr_func,
                                       std::vector<int>& h_outPwr_func_id,
                                       std::vector<int>& h_outPwr_func_diff_duty,
                                       std::vector<int>& h_outPwr_func_ranges,
                                       int numPgPins_,
                                       std::vector<int>& h_cell2leakPwr_range,
                                       std::vector<int>& h_leakPwrId2cellId,
                                       std::vector<float>& h_leakPwr_value,
                                       std::vector<int>& h_leakPwr_found,
                                       std::vector<int>& h_leakPwr_ranges,
                                       std::vector<int>& h_leakPwr_func,
                                       std::vector<int>& h_leakPwr_func_id,
                                       std::vector<int>& h_leakPwr_func_ranges,
                                       std::vector<float>& h_cellLeaks,
                                       std::vector<int>& h_hasCellLeaks) {
    device_id = device_id_;
    cudaSetDevice(device_id);
    numInsts = numInsts_;
    numPins = numPins_;
    numCells = numCells_;
    // Cell and Inst
    cudaMalloc(&inst_id2cell_id, h_inst_id2cell_id.size() * sizeof(int));
    cudaMemcpy(
        inst_id2cell_id, h_inst_id2cell_id.data(), h_inst_id2cell_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&port_ids, h_port_ids.size() * sizeof(int));
    cudaMemcpy(port_ids, h_port_ids.data(), h_port_ids.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&port_ids_range, h_port_ids_range.size() * sizeof(int));
    cudaMemcpy(port_ids_range, h_port_ids_range.data(), h_port_ids_range.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&power_pin_ids_range, h_power_pin_ids_range.size() * sizeof(int));
    cudaMemcpy(power_pin_ids_range,
               h_power_pin_ids_range.data(),
               h_power_pin_ids_range.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&isAnyOutputs, h_isAnyOutputs.size() * sizeof(int));
    cudaMemcpy(isAnyOutputs, h_isAnyOutputs.data(), h_isAnyOutputs.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&isAnyInputs, h_isAnyInputs.size() * sizeof(int));
    cudaMemcpy(isAnyInputs, h_isAnyInputs.data(), h_isAnyInputs.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&portVolts, h_portVolts.size() * sizeof(float));
    cudaMemcpy(portVolts, h_portVolts.data(), h_portVolts.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_load_cap, h_pin_load_cap.size() * sizeof(float));
    cudaMemcpy(pin_load_cap, h_pin_load_cap.data(), h_pin_load_cap.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_clked_activity, h_pin_clked_activity.size() * sizeof(float));
    cudaMemcpy(pin_clked_activity,
               h_pin_clked_activity.data(),
               h_pin_clked_activity.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMalloc(&pin_rise_slew, h_pin_rise_slew.size() * sizeof(float));
    cudaMemcpy(pin_rise_slew, h_pin_rise_slew.data(), h_pin_rise_slew.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_fall_slew, h_pin_fall_slew.size() * sizeof(float));
    cudaMemcpy(pin_fall_slew, h_pin_fall_slew.data(), h_pin_fall_slew.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_is_constant, h_pin_is_constant.size() * sizeof(int));
    cudaMemcpy(
        pin_is_constant, h_pin_is_constant.data(), h_pin_is_constant.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_is_clock, h_pin_is_clock.size() * sizeof(int));
    cudaMemcpy(pin_is_clock, h_pin_is_clock.data(), h_pin_is_clock.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_in_activity_map, h_pin_in_activity_map.size() * sizeof(int));
    cudaMemcpy(pin_in_activity_map,
               h_pin_in_activity_map.data(),
               h_pin_in_activity_map.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&pin_in_seq_activity_map, h_pin_in_seq_activity_map.size() * sizeof(int));
    cudaMemcpy(pin_in_seq_activity_map,
               h_pin_in_seq_activity_map.data(),
               h_pin_in_seq_activity_map.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&pin_activities, h_pin_activities.size() * sizeof(float));
    cudaMemcpy(
        pin_activities, h_pin_activities.data(), h_pin_activities.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_duties, h_pin_duties.size() * sizeof(float));
    cudaMemcpy(pin_duties, h_pin_duties.data(), h_pin_duties.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_origins, h_pin_origins.size() * sizeof(int));
    cudaMemcpy(pin_origins, h_pin_origins.data(), h_pin_origins.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&pin_clock_duty, h_pin_clock_duty.size() * sizeof(float));
    cudaMemcpy(
        pin_clock_duty, h_pin_clock_duty.data(), h_pin_clock_duty.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Pwr Table
    cudaMalloc(&inPwrId2cellId, h_inPwrId2cellId.size() * sizeof(int));
    cudaMemcpy(inPwrId2cellId, h_inPwrId2cellId.data(), h_inPwrId2cellId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwrId2portId, h_inPwrId2portId.size() * sizeof(int));
    cudaMemcpy(inPwrId2portId, h_inPwrId2portId.data(), h_inPwrId2portId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwrType, h_inPwrType.size() * sizeof(int));
    cudaMemcpy(inPwrType, h_inPwrType.data(), h_inPwrType.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&cell2inPwr_range, h_cell2inPwr_range.size() * sizeof(int));
    cudaMemcpy(
        cell2inPwr_range, h_cell2inPwr_range.data(), h_cell2inPwr_range.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_ranges, h_inPwr_ranges.size() * sizeof(int));
    cudaMemcpy(inPwr_ranges, h_inPwr_ranges.data(), h_inPwr_ranges.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inScaleFactors, h_inScaleFactors.size() * sizeof(float));
    cudaMemcpy(
        inScaleFactors, h_inScaleFactors.data(), h_inScaleFactors.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&inOrders, h_inOrders.size() * sizeof(int));
    cudaMemcpy(inOrders, h_inOrders.data(), h_inOrders.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inRisefalls, h_inRisefalls.size() * sizeof(int));
    cudaMemcpy(inRisefalls, h_inRisefalls.data(), h_inRisefalls.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_axis_types, h_inPwr_axis_types.size() * sizeof(int));
    cudaMemcpy(
        inPwr_axis_types, h_inPwr_axis_types.data(), h_inPwr_axis_types.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_axis_lens, h_inPwr_axis_lens.size() * sizeof(int));
    cudaMemcpy(
        inPwr_axis_lens, h_inPwr_axis_lens.data(), h_inPwr_axis_lens.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_axis_vals, h_inPwr_axis_vals.size() * sizeof(float));
    cudaMemcpy(
        inPwr_axis_vals, h_inPwr_axis_vals.data(), h_inPwr_axis_vals.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_table_vals, h_inPwr_table_vals.size() * sizeof(float));
    cudaMemcpy(
        inPwr_table_vals, h_inPwr_table_vals.data(), h_inPwr_table_vals.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_axis_val_ranges, h_inPwr_axis_val_ranges.size() * sizeof(int));
    cudaMemcpy(inPwr_axis_val_ranges,
               h_inPwr_axis_val_ranges.data(),
               h_inPwr_axis_val_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_table_val_ranges, h_inPwr_table_val_ranges.size() * sizeof(int));
    cudaMemcpy(inPwr_table_val_ranges,
               h_inPwr_table_val_ranges.data(),
               h_inPwr_table_val_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_func, h_inPwr_func.size() * sizeof(int));
    cudaMemcpy(inPwr_func, h_inPwr_func.data(), h_inPwr_func.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_func_id, h_inPwr_func_id.size() * sizeof(int));
    cudaMemcpy(inPwr_func_id, h_inPwr_func_id.data(), h_inPwr_func_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_func_diff_duty, h_inPwr_func_diff_duty.size() * sizeof(int));
    cudaMemcpy(inPwr_func_diff_duty,
               h_inPwr_func_diff_duty.data(),
               h_inPwr_func_diff_duty.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&inPwr_func_ranges, h_inPwr_func_ranges.size() * sizeof(int));
    cudaMemcpy(inPwr_func_ranges,
               h_inPwr_func_ranges.data(),
               h_inPwr_func_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrId2cellId, h_outPwrId2cellId.size() * sizeof(int));
    cudaMemcpy(
        outPwrId2cellId, h_outPwrId2cellId.data(), h_outPwrId2cellId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrId2portId, h_outPwrId2portId.size() * sizeof(int));
    cudaMemcpy(
        outPwrId2portId, h_outPwrId2portId.data(), h_outPwrId2portId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrType, h_outPwrType.size() * sizeof(int));
    cudaMemcpy(outPwrType, h_outPwrType.data(), h_outPwrType.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&cell2outPwr_range, h_cell2outPwr_range.size() * sizeof(int));
    cudaMemcpy(cell2outPwr_range,
               h_cell2outPwr_range.data(),
               h_cell2outPwr_range.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_ranges, h_outPwr_ranges.size() * sizeof(int));
    cudaMemcpy(outPwr_ranges, h_outPwr_ranges.data(), h_outPwr_ranges.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outScaleFactors, h_outScaleFactors.size() * sizeof(float));
    cudaMemcpy(
        outScaleFactors, h_outScaleFactors.data(), h_outScaleFactors.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&outOrders, h_outOrders.size() * sizeof(int));
    cudaMemcpy(outOrders, h_outOrders.data(), h_outOrders.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outRisefalls, h_outRisefalls.size() * sizeof(int));
    cudaMemcpy(outRisefalls, h_outRisefalls.data(), h_outRisefalls.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_axis_types, h_outPwr_axis_types.size() * sizeof(int));
    cudaMemcpy(outPwr_axis_types,
               h_outPwr_axis_types.data(),
               h_outPwr_axis_types.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_axis_lens, h_outPwr_axis_lens.size() * sizeof(int));
    cudaMemcpy(
        outPwr_axis_lens, h_outPwr_axis_lens.data(), h_outPwr_axis_lens.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_axis_vals, h_outPwr_axis_vals.size() * sizeof(float));
    cudaMemcpy(
        outPwr_axis_vals, h_outPwr_axis_vals.data(), h_outPwr_axis_vals.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_table_vals, h_outPwr_table_vals.size() * sizeof(float));
    cudaMemcpy(outPwr_table_vals,
               h_outPwr_table_vals.data(),
               h_outPwr_table_vals.size() * sizeof(float),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_axis_val_ranges, h_outPwr_axis_val_ranges.size() * sizeof(int));
    cudaMemcpy(outPwr_axis_val_ranges,
               h_outPwr_axis_val_ranges.data(),
               h_outPwr_axis_val_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_table_val_ranges, h_outPwr_table_val_ranges.size() * sizeof(int));
    cudaMemcpy(outPwr_table_val_ranges,
               h_outPwr_table_val_ranges.data(),
               h_outPwr_table_val_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrLinkPortId, h_outPwrLinkPortId.size() * sizeof(int));
    cudaMemcpy(
        outPwrLinkPortId, h_outPwrLinkPortId.data(), h_outPwrLinkPortId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrRelatedPGPinId, h_outPwrRelatedPGPinId.size() * sizeof(int));
    cudaMemcpy(outPwrRelatedPGPinId,
               h_outPwrRelatedPGPinId.data(),
               h_outPwrRelatedPGPinId.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwrHasRelatedPort, h_outPwrHasRelatedPort.size() * sizeof(int));
    cudaMemcpy(outPwrHasRelatedPort,
               h_outPwrHasRelatedPort.data(),
               h_outPwrHasRelatedPort.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_func, h_outPwr_func.size() * sizeof(int));
    cudaMemcpy(outPwr_func, h_outPwr_func.data(), h_outPwr_func.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_func_id, h_outPwr_func_id.size() * sizeof(int));
    cudaMemcpy(outPwr_func_id, h_outPwr_func_id.data(), h_outPwr_func_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_func_diff_duty, h_outPwr_func_diff_duty.size() * sizeof(int));
    cudaMemcpy(outPwr_func_diff_duty,
               h_outPwr_func_diff_duty.data(),
               h_outPwr_func_diff_duty.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&outPwr_func_ranges, h_outPwr_func_ranges.size() * sizeof(int));
    cudaMemcpy(outPwr_func_ranges,
               h_outPwr_func_ranges.data(),
               h_outPwr_func_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&cell2leakPwr_range, h_cell2leakPwr_range.size() * sizeof(int));
    cudaMemcpy(cell2leakPwr_range,
               h_cell2leakPwr_range.data(),
               h_cell2leakPwr_range.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwrId2cellId, h_leakPwrId2cellId.size() * sizeof(int));
    cudaMemcpy(
        leakPwrId2cellId, h_leakPwrId2cellId.data(), h_leakPwrId2cellId.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_value, h_leakPwr_value.size() * sizeof(float));
    cudaMemcpy(leakPwr_value, h_leakPwr_value.data(), h_leakPwr_value.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_found, h_leakPwr_found.size() * sizeof(int));
    cudaMemcpy(leakPwr_found, h_leakPwr_found.data(), h_leakPwr_found.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_ranges, h_leakPwr_ranges.size() * sizeof(int));
    cudaMemcpy(leakPwr_ranges, h_leakPwr_ranges.data(), h_leakPwr_ranges.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_func, h_leakPwr_func.size() * sizeof(int));
    cudaMemcpy(leakPwr_func, h_leakPwr_func.data(), h_leakPwr_func.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_func_id, h_leakPwr_func_id.size() * sizeof(int));
    cudaMemcpy(
        leakPwr_func_id, h_leakPwr_func_id.data(), h_leakPwr_func_id.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMalloc(&leakPwr_func_ranges, h_leakPwr_func_ranges.size() * sizeof(int));
    cudaMemcpy(leakPwr_func_ranges,
               h_leakPwr_func_ranges.data(),
               h_leakPwr_func_ranges.size() * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMalloc(&cellLeaks, h_cellLeaks.size() * sizeof(float));
    cudaMemcpy(cellLeaks, h_cellLeaks.data(), h_cellLeaks.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&hasCellLeaks, h_hasCellLeaks.size() * sizeof(int));
    cudaMemcpy(hasCellLeaks, h_hasCellLeaks.data(), h_hasCellLeaks.size() * sizeof(int), cudaMemcpyHostToDevice);
    numPgPins = numPgPins_;
}

__device__ bool isEqual(float v1, float v2) {
    if (v1 == v2)
        return true;
    else if (v1 == 0.0)
        return abs(v2) < 1E-15F;
    else if (v2 == 0.0)
        return abs(v1) < 1E-15F;
    else
        return abs(v1 - v2) < 1E-6F * max(abs(v1), abs(v2));
}

__device__ bool isInf(float value) { return isEqual(value, 1E+30F) || isEqual(value, -(1E+30F)); }

__device__ float axisValueKernel(float in_slew, float load_cap, int* axis_types, int idx) {
    int type = axis_types[idx];
    if (type == 1) {
        return in_slew;
    } else if (type == 2) {
        return load_cap;
    } else {
        return 0.0;
    }
}

__device__ int findAxisIndexKernel(float value, float* values_, int size) {
    if (size <= 1 || value <= values_[0]) {
        return 0;
    } else if (value >= values_[size - 1]) {
        return size - 2;
    } else {
        int lower = -1;
        int upper = size;
        while (upper - lower > 1) {
            int mid = (upper + lower) >> 1;
            if (value >= values_[mid]) {
                lower = mid;
            } else {
                upper = mid;
            }
        }
        return lower;
    }
}

__device__ float findTableValue(int i, int j, int k, int* axis_lens, int order, float* table_vals) {
    if (order == 0) {
        return table_vals[0];
    } else if (order == 1 && i < axis_lens[0]) {
        return table_vals[i];
    } else if (order == 2 && i < axis_lens[0] && j < axis_lens[1]) {
        return table_vals[i * axis_lens[1] + j];
    } else if (order == 3 && i < axis_lens[0] && j < axis_lens[1] && k < axis_lens[2]) {
        return table_vals[i * axis_lens[1] * axis_lens[2] + j * axis_lens[2] + k];
    } else {
        return 0.0;
    }
}

__device__ float findAxisValue(int axis_id, int idx, int* axis_lens, float* axis_vals) {
    if (axis_id == 1) {
        return axis_vals[idx];
    } else if (axis_id == 2) {
        return axis_vals[axis_lens[0] + idx];
    } else if (axis_id == 3) {
        return axis_vals[axis_lens[0] + axis_lens[1] + idx];
    } else {
        return axis_vals[0];
    }
}

__device__ float findValue1(int i,
                            int j,
                            int k,
                            float axis_value1,
                            float axis_value2,
                            float axis_value3,
                            int order,
                            int* axis_lens,
                            float* axis_vals,
                            float* table_vals) {
    if (order == 1) {
        if (axis_lens[0] == 1) {
            return table_vals[0];
        } else {
            double x1 = axis_value1;
            double y0 = findTableValue(i, 0, 0, axis_lens, order, table_vals);
            double x1l = axis_vals[i];
            double x1u = axis_vals[i + 1];
            double y1 = findTableValue(i + 1, 0, 0, axis_lens, order, table_vals);
            double dx1 = (x1 - x1l) / (x1u - x1l);
            double tbl_value = (1 - dx1) * y0 + dx1 * y1;
            return tbl_value;
        }
    }
    return 0.0;
}

__device__ float findValue2(int i,
                            int j,
                            int k,
                            float axis_value1,
                            float axis_value2,
                            float axis_value3,
                            int order,
                            int* axis_lens,
                            float* axis_vals,
                            float* table_vals) {
    if (order == 2) {
        if (axis_lens[0] == 1 && axis_lens[1]) {
            return table_vals[0];
        } else if (axis_lens[0] == 1) {
            double x2 = axis_value2;
            double y00 = findTableValue(0, j, 0, axis_lens, order, table_vals);
            double x2l = axis_vals[axis_lens[0] + j];
            double x2u = axis_vals[axis_lens[0] + j + 1];
            double dx2 = (x2 - x2l) / (x2u - x2l);
            double y01 = findTableValue(0, j + 1, 0, axis_lens, order, table_vals);
            double tbl_value = (1 - dx2) * y00 + dx2 * y01;
            return tbl_value;
        } else if (axis_lens[1] == 1) {
            double x1 = axis_value1;
            double y00 = findTableValue(i, 0, 0, axis_lens, order, table_vals);
            double x1l = axis_vals[i];
            double x1u = axis_vals[i + 1];
            double dx1 = (x1 - x1l) / (x1u - x1l);
            double y10 = findTableValue(i + 1, 0, 0, axis_lens, order, table_vals);
            double tbl_value = (1 - dx1) * y00 + dx1 * y10;
            return tbl_value;
        } else {
            double x1 = axis_value1;
            double x2 = axis_value2;
            double y00 = findTableValue(i, j, 0, axis_lens, order, table_vals);
            double x1l = axis_vals[i];
            double x1u = axis_vals[i + 1];
            double dx1 = (x1 - x1l) / (x1u - x1l);
            double y10 = findTableValue(i + 1, j, 0, axis_lens, order, table_vals);
            double y11 = findTableValue(i + 1, j + 1, 0, axis_lens, order, table_vals);
            double x2l = axis_vals[axis_lens[0] + j];
            double x2u = axis_vals[axis_lens[0] + j + 1];
            double dx2 = (x2 - x2l) / (x2u - x2l);
            double y01 = findTableValue(i, j + 1, 0, axis_lens, order, table_vals);
            double tbl_value =
                (1 - dx1) * (1 - dx2) * y00 + dx1 * (1 - dx2) * y10 + dx1 * dx2 * y11 + (1 - dx1) * dx2 * y01;
            return tbl_value;
        }
    }
    return 0.0;
}

__device__ float findValue3(int i,
                            int j,
                            int k,
                            float axis_value1,
                            float axis_value2,
                            float axis_value3,
                            int order,
                            int* axis_lens,
                            float* axis_vals,
                            float* table_vals) {
    if (order == 3) {
        double x1 = axis_value1;
        double x2 = axis_value2;
        double x3 = axis_value3;
        double dx1 = 0.0;
        double dx2 = 0.0;
        double dx3 = 0.0;
        double y000 = findTableValue(i, j, k, axis_lens, order, table_vals);
        double y001 = 0.0;
        double y010 = 0.0;
        double y011 = 0.0;
        double y100 = 0.0;
        double y101 = 0.0;
        double y110 = 0.0;
        double y111 = 0.0;
        if (axis_lens[0] != 1) {
            double x1l = axis_vals[i];
            double x1u = axis_vals[i + 1];
            dx1 = (x1 - x1l) / (x1u - x1l);
            y100 = findTableValue(i + 1, j, k, axis_lens, order, table_vals);
            if (axis_lens[2] != 1) {
                y101 = findTableValue(i + 1, j, k + 1, axis_lens, order, table_vals);
            }
            if (axis_lens[1] != 1) {
                y110 = findTableValue(i + 1, j + 1, k, axis_lens, order, table_vals);
                if (axis_lens[2] != 1) {
                    y111 = findTableValue(i + 1, j + 1, k + 1, axis_lens, order, table_vals);
                }
            }
        }
        if (axis_lens[1] != 1) {
            double x2l = axis_vals[axis_lens[0] + j];
            double x2u = axis_vals[axis_lens[0] + j + 1];
            dx2 = (x2 - x2l) / (x2u - x2l);
            y010 = findTableValue(i, j + 1, k, axis_lens, order, table_vals);
            if (axis_lens[2] != 1) {
                y011 = findTableValue(i, j + 1, k + 1, axis_lens, order, table_vals);
            }
        }
        if (axis_lens[2] != 1) {
            double x3l = axis_vals[axis_lens[0] + axis_lens[1] + k];
            double x3u = axis_vals[axis_lens[0] + axis_lens[1] + k + 1];
            dx3 = (x3 - x3l) / (x3u - x3l);
            y001 = findTableValue(i, j, k + 1, axis_lens, order, table_vals);
        }
        double tbl_value = (1 - dx1) * (1 - dx2) * (1 - dx3) * y000 + (1 - dx1) * (1 - dx2) * dx3 * y001 +
                           (1 - dx1) * dx2 * (1 - dx3) * y010 + (1 - dx1) * dx2 * dx3 * y011 +
                           dx1 * (1 - dx2) * (1 - dx3) * y100 + dx1 * (1 - dx2) * dx3 * y101 +
                           dx1 * dx2 * (1 - dx3) * y110 + dx1 * dx2 * dx3 * y111;
        return tbl_value;
    }
    return 0.0;
}

__device__ float findValue(int i,
                           int j,
                           int k,
                           float axis_value1,
                           float axis_value2,
                           float axis_value3,
                           int order,
                           int* axis_lens,
                           float* axis_vals,
                           float* table_vals) {
    if (order == 1) {
        return findValue1(i, j, k, axis_value1, axis_value2, axis_value3, order, axis_lens, axis_vals, table_vals);
    } else if (order == 2) {
        return findValue2(i, j, k, axis_value1, axis_value2, axis_value3, order, axis_lens, axis_vals, table_vals);
    } else if (order == 3) {
        return findValue3(i, j, k, axis_value1, axis_value2, axis_value3, order, axis_lens, axis_vals, table_vals);
    } else {
        return table_vals[0];
    }
}

__device__ float findPower(float in_slew,
                           float load_cap,
                           int order,
                           float scaleFactors,
                           int* axis_types,
                           int* axis_lens,
                           float* axis_vals,
                           float* table_vals) {
    if (order == 0) {
        return table_vals[0];
    }
    float axis_value1 = 0.0;
    float axis_value2 = 0.0;
    float axis_value3 = 0.0;
    if (order >= 1) {
        axis_value1 = axisValueKernel(in_slew, load_cap, axis_types, 0);
    }
    if (order >= 2) {
        axis_value2 = axisValueKernel(in_slew, load_cap, axis_types, 1);
    }
    if (order == 3) {
        axis_value3 = axisValueKernel(in_slew, load_cap, axis_types, 2);
    }
    int i = findAxisIndexKernel(axis_value1, axis_vals, axis_lens[0]);
    int j = findAxisIndexKernel(axis_value2, axis_vals + axis_lens[0], axis_lens[1]);
    int k = findAxisIndexKernel(axis_value3, axis_vals + axis_lens[0] + axis_lens[1], axis_lens[2]);
    float power = findValue(i, j, k, axis_value1, axis_value2, axis_value3, order, axis_lens, axis_vals, table_vals);
    return power * scaleFactors;
}

__device__ int evalLibCellFuncDevice(int* func_seq,
                                     int* func_id_seq,
                                     int* pin_is_constant,
                                     int* pin_is_clock,
                                     int* pin_in_activity_map,
                                     int* pin_in_seq_activity_map,
                                     float* pin_activities,
                                     float* pin_duties,
                                     int* pin_origins,
                                     float* pin_clock_duty,
                                     float* stack_activities,
                                     float* stack_duties,
                                     int* stack_origin,
                                     int func_len,
                                     bool cofactor_positive) {
    int stack_ptr = 0;
    for (int idx = 0; idx < func_len; idx++) {
        int op = func_seq[idx];
        int port_id = func_id_seq[idx];
        if (op == -11) {
            // act_op_cofactor_port
            if (cofactor_positive) {
                // constant 1
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 1.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else {
                // constant 0
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            }
        } else if (op == -13) {
            // act_op_seq_port
            int origin = pin_origins[port_id];
            if (pin_in_seq_activity_map[port_id] && origin != 0) {
                // seq pin
                stack_activities[stack_ptr] = pin_activities[port_id];
                stack_duties[stack_ptr] = pin_duties[port_id];
                stack_origin[stack_ptr] = origin;
                stack_ptr++;
            } else {
                // unknown
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -12) {
            // act_op_link_port
            int origin = pin_origins[port_id];
            if (pin_is_constant[port_id]) {
                // constant 0
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else if (pin_is_clock[port_id]) {
                if (pin_in_activity_map[port_id] && origin != 0) {
                    // pin
                    stack_activities[stack_ptr] = pin_activities[port_id];
                    stack_duties[stack_ptr] = pin_duties[port_id];
                    stack_origin[stack_ptr] = 1;  // propagated
                    stack_ptr++;
                } else {
                    // clock pin
                    stack_activities[stack_ptr] = 2.0;
                    stack_duties[stack_ptr] = pin_clock_duty[port_id];
                    stack_origin[stack_ptr] = 3;  // clock
                    stack_ptr++;
                }
            } else if (pin_in_activity_map[port_id] && origin != 0) {
                // pin
                stack_activities[stack_ptr] = pin_activities[port_id];
                stack_duties[stack_ptr] = pin_duties[port_id];
                stack_origin[stack_ptr] = 1;  // propagated
                stack_ptr++;
            } else {
                // unknown
                stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -1) {
            // Constant One
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 1.0;
            stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -2) {
            // Constant Zero
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -3) {
            // NOT
            stack_ptr--;
            float activity = stack_activities[stack_ptr];
            float duty = stack_duties[stack_ptr];
            // int origin = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity;
            stack_duties[stack_ptr] = 1.0 - duty;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -4) {
            // OR
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            float p1 = 1.0 - duty1;
            float p2 = 1.0 - duty2;
            stack_activities[stack_ptr] = activity1 * p2 + activity2 * p1;
            stack_duties[stack_ptr] = 1.0 - p1 * p2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -5) {
            // AND
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity1 * duty2 + activity2 * duty1;
            stack_duties[stack_ptr] = duty1 * duty2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -6) {
            // XOR
            stack_ptr--;
            float activity1 = stack_activities[stack_ptr];
            float d1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            float activity2 = stack_activities[stack_ptr];
            float d2 = stack_duties[stack_ptr];
            float p1 = d1 * (1.0 - d2);
            float p2 = (1.0 - d1) * d2;
            // int origin2 = stack_origin[stack_ptr];
            stack_activities[stack_ptr] = activity1 + activity2;
            stack_duties[stack_ptr] = p1 + p2;
            stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -9) {
            // Global
            printf("Global not supported\n");
        } else if (op == -10) {
            // Unknown
            stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            stack_origin[stack_ptr] = 0;
            stack_ptr++;
            // printf("Unknown not supported\n");
        }
    }
    return stack_ptr;
}

__device__ int evalLibCellFuncOnlyDutyDevice(int* func_seq,
                                             int* func_id_seq,
                                             int* pin_is_constant,
                                             int* pin_is_clock,
                                             int* pin_in_activity_map,
                                             int* pin_in_seq_activity_map,
                                             float* pin_activities,
                                             float* pin_duties,
                                             int* pin_origins,
                                             float* pin_clock_duty,
                                             float* stack_duties,
                                             //  float* stack_activities,
                                             //  int* stack_origin,
                                             int func_len,
                                             bool cofactor_positive) {
    int stack_ptr = 0;
    for (int idx = 0; idx < func_len; idx++) {
        int op = func_seq[idx];
        int port_id = func_id_seq[idx];
        if (op == -11) {
            // act_op_cofactor_port
            if (cofactor_positive) {
                // constant 1
                // stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 1.0;
                // stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else {
                // constant 0
                // stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                // stack_origin[stack_ptr] = 2;
                stack_ptr++;
            }
        } else if (op == -13) {
            // act_op_seq_port
            int origin = pin_origins[port_id];
            if (pin_in_seq_activity_map[port_id] && origin != 0) {
                // seq pin
                // stack_activities[stack_ptr] = pin_activities[port_id];
                stack_duties[stack_ptr] = pin_duties[port_id];
                // stack_origin[stack_ptr] = origin;
                stack_ptr++;
            } else {
                // unknown
                // stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                // stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -12) {
            // act_op_link_port
            int origin = pin_origins[port_id];
            if (pin_is_constant[port_id]) {
                // constant 0
                // stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                // stack_origin[stack_ptr] = 2;
                stack_ptr++;
            } else if (pin_is_clock[port_id]) {
                if (pin_in_activity_map[port_id] && origin != 0) {
                    // pin
                    // stack_activities[stack_ptr] = pin_activities[port_id];
                    stack_duties[stack_ptr] = pin_duties[port_id];
                    // stack_origin[stack_ptr] = 1;  // propagated
                    stack_ptr++;
                } else {
                    // clock pin
                    // stack_activities[stack_ptr] = 2.0;
                    stack_duties[stack_ptr] = pin_clock_duty[port_id];
                    // stack_origin[stack_ptr] = 3;  // clock
                    stack_ptr++;
                }
            } else if (pin_in_activity_map[port_id] && origin != 0) {
                // pin
                // stack_activities[stack_ptr] = pin_activities[port_id];
                stack_duties[stack_ptr] = pin_duties[port_id];
                // stack_origin[stack_ptr] = 1;  // propagated
                stack_ptr++;
            } else {
                // unknown
                // stack_activities[stack_ptr] = 0.0;
                stack_duties[stack_ptr] = 0.0;
                // stack_origin[stack_ptr] = 0;
                stack_ptr++;
            }
        } else if (op == -1) {
            // Constant One
            // stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 1.0;
            // stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -2) {
            // Constant Zero
            // stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            // stack_origin[stack_ptr] = 2;  // constant
            stack_ptr++;
        } else if (op == -3) {
            // NOT
            stack_ptr--;
            // float activity = stack_activities[stack_ptr];
            float duty = stack_duties[stack_ptr];
            // int origin = stack_origin[stack_ptr];
            // stack_activities[stack_ptr] = activity;
            stack_duties[stack_ptr] = 1.0 - duty;
            // stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -4) {
            // OR
            stack_ptr--;
            // float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            // float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            float p1 = 1.0 - duty1;
            float p2 = 1.0 - duty2;
            // stack_activities[stack_ptr] = activity1 * p2 + activity2 * p1;
            stack_duties[stack_ptr] = 1.0 - p1 * p2;
            // stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -5) {
            // AND
            stack_ptr--;
            // float activity1 = stack_activities[stack_ptr];
            float duty1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            // float activity2 = stack_activities[stack_ptr];
            float duty2 = stack_duties[stack_ptr];
            // int origin2 = stack_origin[stack_ptr];
            // stack_activities[stack_ptr] = activity1 * duty2 + activity2 * duty1;
            stack_duties[stack_ptr] = duty1 * duty2;
            // stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -6) {
            // XOR
            stack_ptr--;
            // float activity1 = stack_activities[stack_ptr];
            float d1 = stack_duties[stack_ptr];
            // int origin1 = stack_origin[stack_ptr];
            stack_ptr--;
            // float activity2 = stack_activities[stack_ptr];
            float d2 = stack_duties[stack_ptr];
            float p1 = d1 * (1.0 - d2);
            float p2 = (1.0 - d1) * d2;
            // int origin2 = stack_origin[stack_ptr];
            // stack_activities[stack_ptr] = activity1 + activity2;
            stack_duties[stack_ptr] = p1 + p2;
            // stack_origin[stack_ptr] = 1;  // propagated
            stack_ptr++;
        } else if (op == -9) {
            // Global
            printf("Global not supported\n");
        } else if (op == -10) {
            // Unknown
            // stack_activities[stack_ptr] = 0.0;
            stack_duties[stack_ptr] = 0.0;
            // stack_origin[stack_ptr] = 0;
            stack_ptr++;
            // printf("Unknown not supported\n");
        }
    }
    return stack_ptr;
}

__global__ void inputInternalPowerKernel(int* inst_id2cell_id,
                                         int* port_ids,
                                         int* port_ids_range,
                                         int* power_pin_ids_range,
                                         int* isAnyOutputs,
                                         int* isAnyInputs,
                                         float* portVolts,
                                         float* pin_load_cap,
                                         float* pin_clked_activity,
                                         float* pin_rise_slew,
                                         float* pin_fall_slew,
                                         int* pin_is_constant,
                                         int* pin_is_clock,
                                         int* pin_in_activity_map,
                                         int* pin_in_seq_activity_map,
                                         float* pin_activities,
                                         float* pin_duties,
                                         int* pin_origins,
                                         float* pin_clock_duty,
                                         int numInsts,
                                         int numPins,
                                         int numCells,
                                         int* inPwrId2cellId,
                                         int* inPwrId2portId,
                                         int* inPwrType,
                                         int* cell2inPwr_range,
                                         int* inPwr_ranges,
                                         float* inScaleFactors,
                                         int* inOrders,
                                         int* inRisefalls,
                                         int* inPwr_axis_types,
                                         int* inPwr_axis_lens,
                                         float* inPwr_axis_vals,
                                         float* inPwr_table_vals,
                                         int* inPwr_axis_val_ranges,
                                         int* inPwr_table_val_ranges,
                                         int* inPwr_func,
                                         int* inPwr_func_id,
                                         int* inPwr_func_diff_duty,
                                         int* inPwr_func_ranges,
                                         int* scheduleInstVec,
                                         int* schedulePwrVec,
                                         float* schedulePwrValue,
                                         int* scheduleInPwrRange,
                                         float* scheduleInPwrStackDuty,
                                         int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        int instId = scheduleInstVec[idx];
        int inPwr_id = schedulePwrVec[idx];
        // int cellId = inPwrId2cellId[inPwr_id];
        int portId = inPwrId2portId[inPwr_id];
        int pinId = power_pin_ids_range[instId] + portId;
        float* inPwr_axis_vals2 = inPwr_axis_vals + inPwr_axis_val_ranges[inPwr_id];
        float* inPwr_table_vals2 = inPwr_table_vals + inPwr_table_val_ranges[inPwr_id];
        float energy = 0.0;
        float clked_activity = pin_clked_activity[pinId];
        int rf_count = 0;
        // TODO: if (inPwr_ranges[inPwr_id] == inPwr_ranges[inPwr_id + 1]) {return 0.0;}
        for (int i = inPwr_ranges[inPwr_id]; i < inPwr_ranges[inPwr_id + 1]; i++) {
            float in_slew = 0.0;
            if (inRisefalls[i] == 0) {
                in_slew = pin_rise_slew[pinId];
            } else {
                in_slew = pin_fall_slew[pinId];
            }
            // float load_cap = pin_load_cap[pinId];
            // int order = inOrders[i];
            // float scaleFactors = inScaleFactors[i];
            // int* axis_types = inPwr_axis_types + i * 3;
            int* axis_lens = inPwr_axis_lens + i * 3;
            // float* axis_vals = inPwr_axis_vals2;
            // float* table_vals = inPwr_table_vals2;
            if (!isInf(in_slew)) {
                energy += findPower(in_slew,
                                    pin_load_cap[pinId],
                                    inOrders[i],
                                    inScaleFactors[i],
                                    inPwr_axis_types + i * 3,
                                    inPwr_axis_lens + i * 3,
                                    inPwr_axis_vals2,
                                    inPwr_table_vals2);
                rf_count++;
            }
            // post-computation: move ptr to next pwr table
            inPwr_axis_vals2 += axis_lens[0] + axis_lens[1] + axis_lens[2];
            int order = inOrders[i];
            if (order == 0) {
                inPwr_table_vals2++;
            } else if (order == 1) {
                inPwr_table_vals2 += axis_lens[0];
            } else if (order == 2) {
                inPwr_table_vals2 += axis_lens[0] * axis_lens[1];
            } else {
                inPwr_table_vals2 += axis_lens[0] * axis_lens[1] * axis_lens[2];
            }
        }
        if (rf_count) {
            energy /= rf_count;
        }
        int func_len = inPwr_func_ranges[inPwr_id + 1] - inPwr_func_ranges[inPwr_id];
        int isDiffDuty = inPwr_func_diff_duty[inPwr_id];
        float duty = 1.0;
        if (func_len > 0) {
            // float* stack_duties = new float[func_len];
            float* stack_duties = scheduleInPwrStackDuty + scheduleInPwrRange[idx];
            if (isDiffDuty) {
                evalLibCellFuncOnlyDutyDevice(inPwr_func + inPwr_func_ranges[inPwr_id],
                                              inPwr_func_id + inPwr_func_ranges[inPwr_id],
                                              pin_is_constant + power_pin_ids_range[instId],
                                              pin_is_clock + power_pin_ids_range[instId],
                                              pin_in_activity_map + power_pin_ids_range[instId],
                                              pin_in_seq_activity_map + power_pin_ids_range[instId],
                                              pin_activities + power_pin_ids_range[instId],
                                              pin_duties + power_pin_ids_range[instId],
                                              pin_origins + power_pin_ids_range[instId],
                                              pin_clock_duty + power_pin_ids_range[instId],
                                              stack_duties,
                                              func_len,
                                              true);
                float pos_duty = stack_duties[0];
                evalLibCellFuncOnlyDutyDevice(inPwr_func + inPwr_func_ranges[inPwr_id],
                                              inPwr_func_id + inPwr_func_ranges[inPwr_id],
                                              pin_is_constant + power_pin_ids_range[instId],
                                              pin_is_clock + power_pin_ids_range[instId],
                                              pin_in_activity_map + power_pin_ids_range[instId],
                                              pin_in_seq_activity_map + power_pin_ids_range[instId],
                                              pin_activities + power_pin_ids_range[instId],
                                              pin_duties + power_pin_ids_range[instId],
                                              pin_origins + power_pin_ids_range[instId],
                                              pin_clock_duty + power_pin_ids_range[instId],
                                              stack_duties,
                                              func_len,
                                              false);
                float neg_duty = stack_duties[0];
                float p1 = pos_duty * (1.0 - neg_duty);
                float p2 = neg_duty * (1.0 - pos_duty);
                duty = p1 + p2;
            } else {
                evalLibCellFuncOnlyDutyDevice(inPwr_func + inPwr_func_ranges[inPwr_id],
                                              inPwr_func_id + inPwr_func_ranges[inPwr_id],
                                              pin_is_constant + power_pin_ids_range[instId],
                                              pin_is_clock + power_pin_ids_range[instId],
                                              pin_in_activity_map + power_pin_ids_range[instId],
                                              pin_in_seq_activity_map + power_pin_ids_range[instId],
                                              pin_activities + power_pin_ids_range[instId],
                                              pin_duties + power_pin_ids_range[instId],
                                              pin_origins + power_pin_ids_range[instId],
                                              pin_clock_duty + power_pin_ids_range[instId],
                                              stack_duties,
                                              func_len,
                                              false);
                duty = stack_duties[0];
            }
            // delete[] stack_duties;
        }
        // This should be the results of one CUDA thread
        schedulePwrValue[idx] = energy * duty * clked_activity;
    }
}

__global__ void aggregateInternalPowerValue(int* scheduleInst_range,
                                            float* schedulePwrValue,
                                            float* instPwrValue,
                                            int numInsts) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int start_idx = scheduleInst_range[instId];
        int end_idx = scheduleInst_range[instId + 1];
        float instPwr = 0.0;
        for (int i = start_idx; i < end_idx; i++) {
            instPwr += schedulePwrValue[i];
        }
        instPwrValue[instId] = instPwr;
    }
}

__global__ void outputInternalPowerKernel(int* inst_id2cell_id,
                                          int* port_ids,
                                          int* port_ids_range,
                                          int* power_pin_ids_range,
                                          int* isAnyOutputs,
                                          int* isAnyInputs,
                                          float* portVolts,
                                          float* pin_load_cap,
                                          float* pin_clked_activity,
                                          float* pin_rise_slew,
                                          float* pin_fall_slew,
                                          int* pin_is_constant,
                                          int* pin_is_clock,
                                          int* pin_in_activity_map,
                                          int* pin_in_seq_activity_map,
                                          float* pin_activities,
                                          float* pin_duties,
                                          int* pin_origins,
                                          float* pin_clock_duty,
                                          int numInsts,
                                          int numPins,
                                          int numCells,
                                          int* outPwrId2cellId,
                                          int* outPwrId2portId,
                                          int* outPwrType,
                                          int* cell2outPwr_range,
                                          int* outPwr_ranges,
                                          float* outScaleFactors,
                                          int* outOrders,
                                          int* outRisefalls,
                                          int* outPwr_axis_types,
                                          int* outPwr_axis_lens,
                                          float* outPwr_axis_vals,
                                          float* outPwr_table_vals,
                                          int* outPwr_axis_val_ranges,
                                          int* outPwr_table_val_ranges,
                                          int* outPwrLinkPortId,
                                          int* outPwrRelatedPGPinId,
                                          int* outPwrHasRelatedPort,
                                          int* outPwr_func,
                                          int* outPwr_func_id,
                                          int* outPwr_func_diff_duty,
                                          int* outPwr_func_ranges,
                                          int* scheduleOutInstVec,
                                          int* scheduleOutPwrVec,
                                          float* scheduleOutFromActivityValue,
                                          float* scheduleOutDutyValue,
                                          float* scheduleOutEnergyValue,
                                          int* scheduleOutPwrRange,
                                          float* scheduleOutPwrStackDuty,
                                          int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        int instId = scheduleOutInstVec[idx];
        int outPwr_id = scheduleOutPwrVec[idx];
        // int cellId = outPwrId2cellId[outPwr_id];
        int portId = outPwrId2portId[outPwr_id];
        int pinId = power_pin_ids_range[instId] + portId;
        float* outPwr_axis_vals2 = outPwr_axis_vals + outPwr_axis_val_ranges[outPwr_id];
        float* outPwr_table_vals2 = outPwr_table_vals + outPwr_table_val_ranges[outPwr_id];

        int hasRelatedPort = outPwrHasRelatedPort[outPwr_id];
        float from_activity = 0.0;
        float duty = 0.0;
        if (hasRelatedPort == 1) {
            // int relatedPGPinId = outPwrRelatedPGPinId[outPwr_id];
            // findLinkPin
            int linkPortId = outPwrLinkPortId[outPwr_id];
            // findActivity
            if (linkPortId != -1) {
                // vertex exists
                int linkPinId = power_pin_ids_range[instId] + linkPortId;
                if (pin_is_constant[linkPinId]) {
                    from_activity = 0.0;
                } else if (pin_is_clock[linkPinId]) {
                    if (pin_in_activity_map[linkPinId] && pin_origins[linkPinId] != 0) {
                        from_activity = pin_activities[linkPinId];
                    } else {
                        // clock
                        from_activity = 2.0;
                    }
                } else if (pin_in_activity_map[linkPinId] && pin_origins[linkPinId] != 0) {
                    from_activity = pin_activities[linkPinId];
                }
                // TODO: findInputDuty
                int func_len = outPwr_func_ranges[outPwr_id + 1] - outPwr_func_ranges[outPwr_id];
                int isDiffDuty = outPwr_func_diff_duty[outPwr_id];
                duty = 0.5;
                if (func_len > 0) {
                    // float* stack_duties = new float[func_len];
                    float* stack_duties = scheduleOutPwrStackDuty + scheduleOutPwrRange[idx];
                    if (isDiffDuty == 1) {
                        evalLibCellFuncOnlyDutyDevice(outPwr_func + outPwr_func_ranges[outPwr_id],
                                                      outPwr_func_id + outPwr_func_ranges[outPwr_id],
                                                      pin_is_constant + power_pin_ids_range[instId],
                                                      pin_is_clock + power_pin_ids_range[instId],
                                                      pin_in_activity_map + power_pin_ids_range[instId],
                                                      pin_in_seq_activity_map + power_pin_ids_range[instId],
                                                      pin_activities + power_pin_ids_range[instId],
                                                      pin_duties + power_pin_ids_range[instId],
                                                      pin_origins + power_pin_ids_range[instId],
                                                      pin_clock_duty + power_pin_ids_range[instId],
                                                      stack_duties,
                                                      func_len,
                                                      true);
                        float pos_duty = stack_duties[0];
                        evalLibCellFuncOnlyDutyDevice(outPwr_func + outPwr_func_ranges[outPwr_id],
                                                      outPwr_func_id + outPwr_func_ranges[outPwr_id],
                                                      pin_is_constant + power_pin_ids_range[instId],
                                                      pin_is_clock + power_pin_ids_range[instId],
                                                      pin_in_activity_map + power_pin_ids_range[instId],
                                                      pin_in_seq_activity_map + power_pin_ids_range[instId],
                                                      pin_activities + power_pin_ids_range[instId],
                                                      pin_duties + power_pin_ids_range[instId],
                                                      pin_origins + power_pin_ids_range[instId],
                                                      pin_clock_duty + power_pin_ids_range[instId],
                                                      stack_duties,
                                                      func_len,
                                                      false);
                        float neg_duty = stack_duties[0];
                        float p1 = pos_duty * (1.0 - neg_duty);
                        float p2 = neg_duty * (1.0 - pos_duty);
                        duty = p1 + p2;
                    } else if (isDiffDuty == 0) {
                        evalLibCellFuncOnlyDutyDevice(outPwr_func + outPwr_func_ranges[outPwr_id],
                                                      outPwr_func_id + outPwr_func_ranges[outPwr_id],
                                                      pin_is_constant + power_pin_ids_range[instId],
                                                      pin_is_clock + power_pin_ids_range[instId],
                                                      pin_in_activity_map + power_pin_ids_range[instId],
                                                      pin_in_seq_activity_map + power_pin_ids_range[instId],
                                                      pin_activities + power_pin_ids_range[instId],
                                                      pin_duties + power_pin_ids_range[instId],
                                                      pin_origins + power_pin_ids_range[instId],
                                                      pin_clock_duty + power_pin_ids_range[instId],
                                                      stack_duties,
                                                      func_len,
                                                      false);
                        duty = stack_duties[0];
                    } else if (isDiffDuty == -1 && pin_is_clock[linkPinId]) {
                        duty = 1.0;
                    } else {
                        duty = 0.5;
                    }
                    // delete[] stack_duties;
                } else {
                    if (isDiffDuty != -1) {
                        printf("Error in outPwr diffDuty\n");
                    }
                    if (pin_is_clock[linkPinId]) {
                        duty = 1.0;
                    } else {
                        duty = 0.5;
                    }
                }
            }
        }
        float energy = 0.0;
        int rf_count = 0;
        for (int i = outPwr_ranges[outPwr_id]; i < outPwr_ranges[outPwr_id + 1]; i++) {
            float slew = 0.0;
            if (hasRelatedPort == 1) {
                int linkPortId = outPwrLinkPortId[outPwr_id];
                if (linkPortId != -1) {
                    // vertex exists
                    int linkPinId = power_pin_ids_range[instId] + linkPortId;
                    if (outRisefalls[i] == 0) {
                        slew = pin_rise_slew[linkPinId];
                    } else {
                        slew = pin_fall_slew[linkPinId];
                    }
                }
            }
            int* axis_lens = outPwr_axis_lens + i * 3;
            if (!isInf(slew)) {
                energy += findPower(slew,
                                    pin_load_cap[pinId],
                                    outOrders[i],
                                    outScaleFactors[i],
                                    outPwr_axis_types + i * 3,
                                    outPwr_axis_lens + i * 3,
                                    outPwr_axis_vals2,
                                    outPwr_table_vals2);
                rf_count++;
            }
            // if (idx == 0) {
            //     printf("GPU idx: %d %.8e %.8e %d %.8e\n", idx, slew, pin_load_cap[pinId], rf_count, energy);
            // }
            // post-computation: move ptr to next pwr table
            outPwr_axis_vals2 += axis_lens[0] + axis_lens[1] + axis_lens[2];
            int order = outOrders[i];
            if (order == 0) {
                outPwr_table_vals2++;
            } else if (order == 1) {
                outPwr_table_vals2 += axis_lens[0];
            } else if (order == 2) {
                outPwr_table_vals2 += axis_lens[0] * axis_lens[1];
            } else {
                outPwr_table_vals2 += axis_lens[0] * axis_lens[1] * axis_lens[2];
            }
        }
        if (rf_count) {
            energy /= rf_count;
        }
        scheduleOutFromActivityValue[idx] = from_activity;
        scheduleOutDutyValue[idx] = duty;
        scheduleOutEnergyValue[idx] = energy;
    }
}

__global__ void computePgDutySum(int* power_pin_ids_range,
                                 int* outPwrId2portId,
                                 int* outPwrRelatedPGPinId,
                                 int* outPwrHasRelatedPort,
                                 int* scheduleOutInst_range,
                                 int* scheduleOutPwrVec,
                                 float* scheduleOutFromActivityValue,
                                 float* scheduleOutDutyValue,
                                 float* pg_duty_sum_for_pins,
                                 int numPgPins,
                                 int numInsts) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int start_idx = scheduleOutInst_range[instId];
        int end_idx = scheduleOutInst_range[instId + 1];
        for (int idx = start_idx; idx < end_idx; idx++) {
            int outPwr_id = scheduleOutPwrVec[idx];
            int portId = outPwrId2portId[outPwr_id];
            int pinId = power_pin_ids_range[instId] + portId;
            int hasRelatedPort = outPwrHasRelatedPort[outPwr_id];
            float from_activity = scheduleOutFromActivityValue[idx];
            float duty = scheduleOutDutyValue[idx];
            if (hasRelatedPort == 1) {
                int relatedPGPinId = outPwrRelatedPGPinId[outPwr_id];
                int related_pg_pin_idx = pinId * numPgPins + relatedPGPinId;
                pg_duty_sum_for_pins[related_pg_pin_idx] += from_activity * duty;
            }
        }
    }
}

__global__ void outputInternalPowerFinalKernel(int* power_pin_ids_range,
                                               float* pin_clked_activity,
                                               int* outPwrId2portId,
                                               int* outPwrLinkPortId,
                                               int* outPwrRelatedPGPinId,
                                               int* outPwrHasRelatedPort,
                                               int* scheduleOutInstVec,
                                               int* scheduleOutPwrVec,
                                               float* scheduleOutFromActivityValue,
                                               float* scheduleOutDutyValue,
                                               float* scheduleOutEnergyValue,
                                               float* scheduleOutWeightValue,
                                               float* scheduleOutPwrValue,
                                               float* pg_duty_sum_for_pins,
                                               int numPgPins,
                                               int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        int instId = scheduleOutInstVec[idx];
        int outPwr_id = scheduleOutPwrVec[idx];
        // int cellId = outPwrId2cellId[outPwr_id];
        int portId = outPwrId2portId[outPwr_id];
        int pinId = power_pin_ids_range[instId] + portId;
        int hasRelatedPort = outPwrHasRelatedPort[outPwr_id];
        float weight = 0.0;
        if (hasRelatedPort == 1) {
            int linkPortId = outPwrLinkPortId[outPwr_id];
            int relatedPGPinId = outPwrRelatedPGPinId[outPwr_id];
            int related_pg_pin_idx = pinId * numPgPins + relatedPGPinId;
            float duty_sum = pg_duty_sum_for_pins[related_pg_pin_idx];
            if (duty_sum != 0.0 && linkPortId != -1) {
                float from_activity = scheduleOutFromActivityValue[idx];
                float duty = scheduleOutDutyValue[idx];
                weight = from_activity * duty / duty_sum;
            }
        }
        float clked_activity = pin_clked_activity[pinId];
        float energy = scheduleOutEnergyValue[idx];
        scheduleOutWeightValue[idx] = weight;
        scheduleOutPwrValue[idx] = weight * energy * clked_activity;
    }
}

__global__ void leakagePowerKernel(int* inst_id2cell_id,
                                   int* power_pin_ids_range,
                                   int* pin_is_constant,
                                   int* pin_is_clock,
                                   int* pin_in_activity_map,
                                   int* pin_in_seq_activity_map,
                                   float* pin_activities,
                                   float* pin_duties,
                                   int* pin_origins,
                                   float* pin_clock_duty,
                                   int numInsts,
                                   int numPins,
                                   int numCells,
                                   int* cell2leakPwr_range,
                                   int* leakPwrId2cellId,
                                   float* leakPwr_value,
                                   int* leakPwr_found,
                                   int* leakPwr_ranges,
                                   int* leakPwr_func,
                                   int* leakPwr_func_id,
                                   int* leakPwr_func_ranges,
                                   float* cellLeaks,
                                   int* hasCellLeaks,
                                   int* scheduleLeakInstVec,
                                   int* scheduleLeakPwrVec,
                                   float* scheduleCondDutyValue,
                                   int* scheduleLeakPwrRange,
                                   float* scheduleLeakPwrStackDuty,
                                   int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        int instId = scheduleLeakInstVec[idx];
        int leakPwr_id = scheduleLeakPwrVec[idx];
        int found_cond = leakPwr_found[leakPwr_id];
        float cond_duty = 0.0;
        if (found_cond) {
            int func_len = leakPwr_func_ranges[leakPwr_id + 1] - leakPwr_func_ranges[leakPwr_id];
            // float* stack_duties = new float[func_len];
            float* stack_duties = scheduleLeakPwrStackDuty + scheduleLeakPwrRange[idx];
            evalLibCellFuncOnlyDutyDevice(leakPwr_func + leakPwr_func_ranges[leakPwr_id],
                                          leakPwr_func_id + leakPwr_func_ranges[leakPwr_id],
                                          pin_is_constant + power_pin_ids_range[instId],
                                          pin_is_clock + power_pin_ids_range[instId],
                                          pin_in_activity_map + power_pin_ids_range[instId],
                                          pin_in_seq_activity_map + power_pin_ids_range[instId],
                                          pin_activities + power_pin_ids_range[instId],
                                          pin_duties + power_pin_ids_range[instId],
                                          pin_origins + power_pin_ids_range[instId],
                                          pin_clock_duty + power_pin_ids_range[instId],
                                          stack_duties,
                                          func_len,
                                          false);
            cond_duty = stack_duties[0];
            // delete[] stack_duties;
        }
        scheduleCondDutyValue[idx] = cond_duty;
    }
}

__global__ void computeLeakagePwrSum(int* inst_id2cell_id,
                                     int* power_pin_ids_range,
                                     int numInsts,
                                     int numPins,
                                     int numCells,
                                     int* cell2leakPwr_range,
                                     int* leakPwrId2cellId,
                                     float* leakPwr_value,
                                     int* leakPwr_found,
                                     int* leakPwr_ranges,
                                     int* leakPwr_func,
                                     int* leakPwr_func_id,
                                     int* leakPwr_func_ranges,
                                     float* cellLeaks,
                                     int* hasCellLeaks,
                                     int* scheduleLeakInst_range,
                                     int* scheduleLeakPwrVec,
                                     float* scheduleCondDutyValue,
                                     float* instLeakPwrValue) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int cellId = inst_id2cell_id[instId];
        int start_idx = scheduleLeakInst_range[instId];
        int end_idx = scheduleLeakInst_range[instId + 1];
        float cond_leakage = 0.0;
        bool found_cond = false;
        float uncond_leakage = 0.0;
        bool found_uncond = false;
        float cond_duty_sum = 0.0;
        for (int idx = start_idx; idx < end_idx; idx++) {
            int leakPwr_id = scheduleLeakPwrVec[idx];
            float cond_duty = scheduleCondDutyValue[idx];
            float leak_pwr = leakPwr_value[leakPwr_id];
            int this_found_cond = leakPwr_found[leakPwr_id];
            if (this_found_cond == 1) {
                cond_leakage += leak_pwr * cond_duty;
                if (leak_pwr > 0.0) {
                    cond_duty_sum += cond_duty;
                }
                found_cond = true;
            } else {
                uncond_leakage += leak_pwr;
                found_uncond = true;
            }
        }
        float leakage = 0.0;
        float cell_leakage = cellLeaks[cellId];
        int cell_leakage_exists = hasCellLeaks[cellId];
        if (cell_leakage_exists == 1) {
            float duty = 1.0 - cond_duty_sum;
            cell_leakage *= duty;
        }
        if (found_cond) {
            leakage = cond_leakage;
        } else if (found_uncond) {
            leakage = uncond_leakage;
        }
        if (cell_leakage_exists) {
            leakage += cell_leakage;
        }
        instLeakPwrValue[instId] = leakage;
    }
}

__global__ void computeSwitchPwrSum(int* inst_id2cell_id,
                                    int* port_ids_range,
                                    int* power_pin_ids_range,
                                    int* isAnyOutputs,
                                    float* portVolts,
                                    float* pin_load_cap,
                                    float* pin_clked_activity,
                                    float* instSwitchPwrValue,
                                    int numInsts) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int cellId = inst_id2cell_id[instId];
        // int numInstPins = power_pin_ids_range[instId + 1] - power_pin_ids_range[instId];
        float switch_pwr = 0.0;
        for (int pinId = power_pin_ids_range[instId]; pinId < power_pin_ids_range[instId + 1]; pinId++) {
            float load_cap = pin_load_cap[pinId];
            float clked_activity = pin_clked_activity[pinId];
            int portId = pinId - power_pin_ids_range[instId];
            int portVecIdx = port_ids_range[cellId] + portId;
            if (isAnyOutputs[portVecIdx] == 1) {
                float volt = portVolts[portVecIdx];
                float switching = 0.5 * load_cap * volt * volt * clked_activity;
                switch_pwr += switching;
            }
        }
        instSwitchPwrValue[instId] = switch_pwr;
    }
}

__global__ void allocateNumPwr(int* inst_id2cell_id, int* cell2Pwr_range, int* scheduleInst2NumPwr, int numInsts) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int cellId = inst_id2cell_id[instId];
        int numPwrs = cell2Pwr_range[cellId + 1] - cell2Pwr_range[cellId];
        scheduleInst2NumPwr[instId] = numPwrs;
    }
}

__global__ void allocateScheduleInstPwrVec(int* inst_id2cell_id,
                                           int* cell2Pwr_range,
                                           int* scheduleInst_range,
                                           int* scheduleInstVec,
                                           int* schedulePwrVec,
                                           int numInsts) {
    int instId = blockIdx.x * blockDim.x + threadIdx.x;
    if (instId < numInsts) {
        int cellId = inst_id2cell_id[instId];
        int ptr = scheduleInst_range[instId];
        int pwr_offset = cell2Pwr_range[cellId];
        int numPwrs = cell2Pwr_range[cellId + 1] - pwr_offset;
        for (int pwr_id = pwr_offset; pwr_id < pwr_offset + numPwrs; pwr_id++) {
            scheduleInstVec[ptr] = instId;
            schedulePwrVec[ptr] = pwr_id;
            ptr++;
        }
    }
}

__global__ void allocateSchedulePwrLen(int* schedulePwrVec, int* pwr_func_ranges, int* schedulePwrLen, int numItems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numItems) {
        int pwr_id = schedulePwrVec[idx];
        int func_len = pwr_func_ranges[pwr_id + 1] - pwr_func_ranges[pwr_id];
        schedulePwrLen[idx] = func_len;
    }
}

__global__ void finalAggregate(float* instInPwrValue,
                               float* instOutPwrValue,
                               float* instLeakPwrValue,
                               float* instSwitchPwrValue,
                               float* instInternalPwrValue,
                               float* instTotalPwrValue,
                               int numInsts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numInsts) {
        instInternalPwrValue[idx] = instInPwrValue[idx] + instOutPwrValue[idx];
        instTotalPwrValue[idx] = instInternalPwrValue[idx] + instLeakPwrValue[idx] + instSwitchPwrValue[idx];
    }
}

void GPUPowerAnalysisV2::ComputeAllPower() {
    int threads_al = 512;

    // -----------------------------------------
    int* scheduleInst2NumInPwr;
    int* scheduleInst2NumOutPwr;
    int* scheduleInst2NumLeakPwr;
    int* scheduleInInst_range;
    int* scheduleOutInst_range;
    int* scheduleLeakInst_range;
    cudaMalloc(&scheduleInst2NumInPwr, (numInsts + 1) * sizeof(float));
    cudaMalloc(&scheduleInst2NumOutPwr, (numInsts + 1) * sizeof(float));
    cudaMalloc(&scheduleInst2NumLeakPwr, (numInsts + 1) * sizeof(float));
    cudaMalloc(&scheduleInInst_range, (numInsts + 1) * sizeof(int));
    cudaMalloc(&scheduleOutInst_range, (numInsts + 1) * sizeof(int));
    cudaMalloc(&scheduleLeakInst_range, (numInsts + 1) * sizeof(int));

    // --- Get instance to number of power models and corresponding range table ---
    cudaMemsetAsync(scheduleInst2NumInPwr, 0, sizeof(int) * (numInsts + 1));
    cudaMemsetAsync(scheduleInst2NumOutPwr, 0, sizeof(int) * (numInsts + 1));
    cudaMemsetAsync(scheduleInst2NumLeakPwr, 0, sizeof(int) * (numInsts + 1));

    allocateNumPwr<<<NUM_BLOCKS(numInsts, threads_al), threads_al>>>(
        inst_id2cell_id, cell2inPwr_range, scheduleInst2NumInPwr, numInsts);
    allocateNumPwr<<<NUM_BLOCKS(numInsts, threads_al), threads_al>>>(
        inst_id2cell_id, cell2outPwr_range, scheduleInst2NumOutPwr, numInsts);
    allocateNumPwr<<<NUM_BLOCKS(numInsts, threads_al), threads_al>>>(
        inst_id2cell_id, cell2leakPwr_range, scheduleInst2NumLeakPwr, numInsts);

    // Determine temporary device storage requirements
    // void* d_temp_storageNumIn = nullptr;
    // size_t temp_storage_bytesNumIn = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageNumIn, temp_storage_bytesNumIn, scheduleInst2NumInPwr, scheduleInInst_range, numInsts + 1);
    // void* d_temp_storageNumOut = nullptr;
    // size_t temp_storage_bytesNumOut = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageNumOut, temp_storage_bytesNumOut, scheduleInst2NumOutPwr, scheduleOutInst_range, numInsts + 1);
    // void* d_temp_storageNumLeak = nullptr;
    // size_t temp_storage_bytesNumLeak = 0;
    // cub::DeviceScan::ExclusiveSum(d_temp_storageNumLeak,
    //                               temp_storage_bytesNumLeak,
    //                               scheduleInst2NumLeakPwr,
    //                               scheduleLeakInst_range,
    //                               numInsts + 1);

    // // Allocate temporary storage
    // cudaMalloc(&d_temp_storageNumIn, temp_storage_bytesNumIn);
    // cudaMalloc(&d_temp_storageNumOut, temp_storage_bytesNumOut);
    // cudaMalloc(&d_temp_storageNumLeak, temp_storage_bytesNumLeak);

    // // Run exclusive prefix sum
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageNumIn, temp_storage_bytesNumIn, scheduleInst2NumInPwr, scheduleInInst_range, numInsts + 1);
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageNumOut, temp_storage_bytesNumOut, scheduleInst2NumOutPwr, scheduleOutInst_range, numInsts + 1);
    // cub::DeviceScan::ExclusiveSum(d_temp_storageNumLeak,
    //                               temp_storage_bytesNumLeak,
    //                               scheduleInst2NumLeakPwr,
    //                               scheduleLeakInst_range,
    //                               numInsts + 1);
    exclusiveSumKernel<<<1, 1>>>(scheduleInst2NumInPwr, scheduleInInst_range, numInsts);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    exclusiveSumKernel<<<1, 1>>>(scheduleInst2NumOutPwr, scheduleOutInst_range, numInsts);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    
    exclusiveSumKernel<<<1, 1>>>(scheduleInst2NumLeakPwr, scheduleLeakInst_range, numInsts);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // --- Get the number of tasks ---
    int* numInItems0 = new int[1];
    cudaMemcpy(numInItems0, scheduleInInst_range + numInsts, sizeof(int), cudaMemcpyDeviceToHost);
    int numInItems = numInItems0[0];
    delete[] numInItems0;

    int* numOutItems0 = new int[1];
    cudaMemcpy(numOutItems0, scheduleOutInst_range + numInsts, sizeof(int), cudaMemcpyDeviceToHost);
    int numOutItems = numOutItems0[0];
    delete[] numOutItems0;

    int* numLeakItems0 = new int[1];
    cudaMemcpy(numLeakItems0, scheduleLeakInst_range + numInsts, sizeof(int), cudaMemcpyDeviceToHost);
    int numLeakItems = numLeakItems0[0];
    delete[] numLeakItems0;

    // --- Init cache/result CUDA arrays ---
    // Input Internal Vector
    float* scheduleInPwrValue;
    cudaMalloc(&scheduleInPwrValue, numInItems * sizeof(float));

    // Output Internal Vector
    float* pg_duty_sum_for_pins;
    float* scheduleOutPwrValue;
    float* scheduleOutEnergyValue;
    float* scheduleOutWeightValue;
    float* scheduleOutDutyValue;
    float* scheduleOutFromActivityValue;
    cudaMalloc(&pg_duty_sum_for_pins, numPgPins * numPins * sizeof(float));
    cudaMalloc(&scheduleOutPwrValue, numOutItems * sizeof(float));
    cudaMalloc(&scheduleOutEnergyValue, numOutItems * sizeof(float));
    cudaMalloc(&scheduleOutWeightValue, numOutItems * sizeof(float));
    cudaMalloc(&scheduleOutDutyValue, numOutItems * sizeof(float));
    cudaMalloc(&scheduleOutFromActivityValue, numOutItems * sizeof(float));

    // Leakage and Switching Vector
    float* scheduleCondDutyValue;
    cudaMalloc(&scheduleCondDutyValue, numLeakItems * sizeof(float));

    float* instInPwrValue;
    float* instOutPwrValue;
    float* instLeakPwrValue;
    float* instSwitchPwrValue;
    float* instInternalPwrValue;
    float* instTotalPwrValue;
    cudaMalloc(&instInPwrValue, numInsts * sizeof(float));
    cudaMalloc(&instOutPwrValue, numInsts * sizeof(float));
    cudaMalloc(&instLeakPwrValue, numInsts * sizeof(float));
    cudaMalloc(&instSwitchPwrValue, numInsts * sizeof(float));
    cudaMalloc(&instInternalPwrValue, numInsts * sizeof(float));
    cudaMalloc(&instTotalPwrValue, numInsts * sizeof(float));

    // --- Init function expression stacks ---
    int* scheduleInPwrLen;
    int* scheduleInPwrRange;
    float* scheduleInPwrStackDuty;
    int* scheduleOutPwrLen;
    int* scheduleOutPwrRange;
    float* scheduleOutPwrStackDuty;
    int* scheduleLeakPwrLen;
    int* scheduleLeakPwrRange;
    float* scheduleLeakPwrStackDuty;

    cudaMalloc(&scheduleInPwrLen, (numInItems + 1) * sizeof(int));
    cudaMalloc(&scheduleInPwrRange, (numInItems + 1) * sizeof(int));
    cudaMalloc(&scheduleOutPwrLen, (numOutItems + 1) * sizeof(int));
    cudaMalloc(&scheduleOutPwrRange, (numOutItems + 1) * sizeof(int));
    cudaMalloc(&scheduleLeakPwrLen, (numLeakItems + 1) * sizeof(int));
    cudaMalloc(&scheduleLeakPwrRange, (numLeakItems + 1) * sizeof(int));

    // --- Task Id to inst/model id ---
    int* scheduleInInstVec;
    int* scheduleInPwrVec;
    cudaMalloc(&scheduleInInstVec, numInItems * sizeof(int));
    cudaMalloc(&scheduleInPwrVec, numInItems * sizeof(int));
    int* scheduleOutInstVec;
    int* scheduleOutPwrVec;
    cudaMalloc(&scheduleOutInstVec, numOutItems * sizeof(int));
    cudaMalloc(&scheduleOutPwrVec, numOutItems * sizeof(int));
    int* scheduleLeakInstVec;
    int* scheduleLeakPwrVec;
    cudaMalloc(&scheduleLeakInstVec, numLeakItems * sizeof(int));
    cudaMalloc(&scheduleLeakPwrVec, numLeakItems * sizeof(int));

    cudaStream_t inPwrStream, outPwrStream, leakPwrStream, switchPwrStream;
    cudaEvent_t finishInEvent, finishOutEvent, finishLeakEvent, finishSwitchEvent;
    cudaStreamCreate(&inPwrStream);
    cudaStreamCreate(&outPwrStream);
    cudaStreamCreate(&leakPwrStream);
    cudaStreamCreate(&switchPwrStream);
    cudaEventCreate(&finishInEvent);
    cudaEventCreate(&finishOutEvent);
    cudaEventCreate(&finishLeakEvent);
    cudaEventCreate(&finishSwitchEvent);

    allocateScheduleInstPwrVec<<<NUM_BLOCKS(numInsts, threads_al), threads_al, 0, inPwrStream>>>(
        inst_id2cell_id, cell2inPwr_range, scheduleInInst_range, scheduleInInstVec, scheduleInPwrVec, numInsts);
    allocateScheduleInstPwrVec<<<NUM_BLOCKS(numInsts, threads_al), threads_al, 0, outPwrStream>>>(
        inst_id2cell_id, cell2outPwr_range, scheduleOutInst_range, scheduleOutInstVec, scheduleOutPwrVec, numInsts);
    allocateScheduleInstPwrVec<<<NUM_BLOCKS(numInsts, threads_al), threads_al, 0, leakPwrStream>>>(
        inst_id2cell_id, cell2leakPwr_range, scheduleLeakInst_range, scheduleLeakInstVec, scheduleLeakPwrVec, numInsts);

    cudaMemsetAsync(scheduleInPwrLen, 0, sizeof(int) * (numInItems + 1), inPwrStream);
    cudaMemsetAsync(scheduleOutPwrLen, 0, sizeof(int) * (numOutItems + 1), outPwrStream);
    cudaMemsetAsync(scheduleLeakPwrLen, 0, sizeof(int) * (numLeakItems + 1), leakPwrStream);

    allocateSchedulePwrLen<<<NUM_BLOCKS(numInItems, threads_al), threads_al, 0, inPwrStream>>>(
        scheduleInPwrVec, inPwr_func_ranges, scheduleInPwrLen, numInItems);
    allocateSchedulePwrLen<<<NUM_BLOCKS(numOutItems, threads_al), threads_al, 0, outPwrStream>>>(
        scheduleOutPwrVec, outPwr_func_ranges, scheduleOutPwrLen, numOutItems);
    allocateSchedulePwrLen<<<NUM_BLOCKS(numLeakItems, threads_al), threads_al, 0, leakPwrStream>>>(
        scheduleLeakPwrVec, leakPwr_func_ranges, scheduleLeakPwrLen, numLeakItems);

    // Determine temporary device storage requirements
    // void* d_temp_storageIn = nullptr;
    // size_t temp_storage_bytesIn = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageIn, temp_storage_bytesIn, scheduleInPwrLen, scheduleInPwrRange, numInItems + 1, inPwrStream);
    // void* d_temp_storageOut = nullptr;
    // size_t temp_storage_bytesOut = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageOut, temp_storage_bytesOut, scheduleOutPwrLen, scheduleOutPwrRange, numOutItems + 1, outPwrStream);
    // void* d_temp_storageLeak = nullptr;
    // size_t temp_storage_bytesLeak = 0;
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageLeak, temp_storage_bytesLeak, scheduleLeakPwrLen, scheduleLeakPwrRange, numLeakItems + 1, leakPwrStream);

    // cudaDeviceSynchronize();
    // // Allocate temporary storage
    // cudaMalloc(&d_temp_storageIn, temp_storage_bytesIn);
    // cudaMalloc(&d_temp_storageOut, temp_storage_bytesOut);
    // cudaMalloc(&d_temp_storageLeak, temp_storage_bytesLeak);

    // // Run exclusive prefix sum
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageIn, temp_storage_bytesIn, scheduleInPwrLen, scheduleInPwrRange, numInItems + 1);
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageOut, temp_storage_bytesOut, scheduleOutPwrLen, scheduleOutPwrRange, numOutItems + 1);
    // cub::DeviceScan::ExclusiveSum(
    //     d_temp_storageLeak, temp_storage_bytesLeak, scheduleLeakPwrLen, scheduleLeakPwrRange, numLeakItems + 1);

    exclusiveSumKernel<<<1, 1, 0, inPwrStream>>>(scheduleInPwrLen, scheduleInPwrRange, numInItems);
    exclusiveSumKernel<<<1, 1, 0, outPwrStream>>>(scheduleOutPwrLen, scheduleOutPwrRange, numOutItems);
    exclusiveSumKernel<<<1, 1, 0, leakPwrStream>>>(scheduleLeakPwrLen, scheduleLeakPwrRange, numLeakItems);

    // CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    int* totalInPwrFuncSize_cpu = new int[1];
    cudaMemcpy(totalInPwrFuncSize_cpu, scheduleInPwrRange + numInItems, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMalloc(&scheduleInPwrStackDuty, sizeof(float) * totalInPwrFuncSize_cpu[0]);
    delete[] totalInPwrFuncSize_cpu;

    int* totalOutPwrFuncSize_cpu = new int[1];
    cudaMemcpy(totalOutPwrFuncSize_cpu, scheduleOutPwrRange + numOutItems, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMalloc(&scheduleOutPwrStackDuty, sizeof(float) * totalOutPwrFuncSize_cpu[0]);
    delete[] totalOutPwrFuncSize_cpu;

    int* totalLeakPwrFuncSize_cpu = new int[1];
    cudaMemcpy(totalLeakPwrFuncSize_cpu, scheduleLeakPwrRange + numLeakItems, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMalloc(&scheduleLeakPwrStackDuty, sizeof(float) * totalLeakPwrFuncSize_cpu[0]);
    delete[] totalLeakPwrFuncSize_cpu;

    // -------------------------------

    // size_t limit = 83886080;  // 80 MB
    // cudaDeviceGetLimit(&limit, cudaLimitMallocHeapSize);
    // printf("Set cudaLimitStackSize: %u\n", (unsigned)limit);
    // cudaDeviceSetLimit(cudaLimitMallocHeapSize, limit);

    
    // CHECK_CUDA_ERROR(cudaDeviceSynchronize());

    // --- Start power computation ---

    cudaMemsetAsync(pg_duty_sum_for_pins, 0.0, numPgPins * numPins * sizeof(float), outPwrStream);
    cudaMemsetAsync(instOutPwrValue, 0.0, numInsts * sizeof(float), outPwrStream);
    cudaMemsetAsync(instInPwrValue, 0.0, numInsts * sizeof(float), inPwrStream);
    cudaMemsetAsync(instLeakPwrValue, 0.0, numInsts * sizeof(float), leakPwrStream);
    cudaMemsetAsync(instSwitchPwrValue, 0.0, numInsts * sizeof(float), switchPwrStream);

    int threads = 64;

    leakagePowerKernel<<<NUM_BLOCKS(numLeakItems, threads), threads, 0, leakPwrStream>>>(inst_id2cell_id,
                                                                       power_pin_ids_range,
                                                                       pin_is_constant,
                                                                       pin_is_clock,
                                                                       pin_in_activity_map,
                                                                       pin_in_seq_activity_map,
                                                                       pin_activities,
                                                                       pin_duties,
                                                                       pin_origins,
                                                                       pin_clock_duty,
                                                                       numInsts,
                                                                       numPins,
                                                                       numCells,
                                                                       cell2leakPwr_range,
                                                                       leakPwrId2cellId,
                                                                       leakPwr_value,
                                                                       leakPwr_found,
                                                                       leakPwr_ranges,
                                                                       leakPwr_func,
                                                                       leakPwr_func_id,
                                                                       leakPwr_func_ranges,
                                                                       cellLeaks,
                                                                       hasCellLeaks,
                                                                       scheduleLeakInstVec,
                                                                       scheduleLeakPwrVec,
                                                                       scheduleCondDutyValue,
                                                                       scheduleLeakPwrRange,
                                                                       scheduleLeakPwrStackDuty,
                                                                       numLeakItems);

    computeLeakagePwrSum<<<NUM_BLOCKS(numInsts, THREAD_PER_BLOCK), THREAD_PER_BLOCK, 0, leakPwrStream>>>(inst_id2cell_id,
                                                                                       power_pin_ids_range,
                                                                                       numInsts,
                                                                                       numPins,
                                                                                       numCells,
                                                                                       cell2leakPwr_range,
                                                                                       leakPwrId2cellId,
                                                                                       leakPwr_value,
                                                                                       leakPwr_found,
                                                                                       leakPwr_ranges,
                                                                                       leakPwr_func,
                                                                                       leakPwr_func_id,
                                                                                       leakPwr_func_ranges,
                                                                                       cellLeaks,
                                                                                       hasCellLeaks,
                                                                                       scheduleLeakInst_range,
                                                                                       scheduleLeakPwrVec,
                                                                                       scheduleCondDutyValue,
                                                                                       instLeakPwrValue);
    cudaEventRecord(finishLeakEvent, leakPwrStream);

    computeSwitchPwrSum<<<NUM_BLOCKS(numInsts, THREAD_PER_BLOCK), THREAD_PER_BLOCK, 0, switchPwrStream>>>(inst_id2cell_id,
                                                                                      port_ids_range,
                                                                                      power_pin_ids_range,
                                                                                      isAnyOutputs,
                                                                                      portVolts,
                                                                                      pin_load_cap,
                                                                                      pin_clked_activity,
                                                                                      instSwitchPwrValue,
                                                                                      numInsts);
    instSwitchPwrValue_cpu.resize(numInsts);
    cudaMemcpyAsync(instSwitchPwrValue_cpu.data(), instSwitchPwrValue, sizeof(float) * numInsts, cudaMemcpyDeviceToHost, switchPwrStream);
    cudaEventRecord(finishSwitchEvent, switchPwrStream);

    inputInternalPowerKernel<<<NUM_BLOCKS(numInItems, threads), threads, 0, inPwrStream>>>(inst_id2cell_id,
                                                                           port_ids,
                                                                           port_ids_range,
                                                                           power_pin_ids_range,
                                                                           isAnyOutputs,
                                                                           isAnyInputs,
                                                                           portVolts,
                                                                           pin_load_cap,
                                                                           pin_clked_activity,
                                                                           pin_rise_slew,
                                                                           pin_fall_slew,
                                                                           pin_is_constant,
                                                                           pin_is_clock,
                                                                           pin_in_activity_map,
                                                                           pin_in_seq_activity_map,
                                                                           pin_activities,
                                                                           pin_duties,
                                                                           pin_origins,
                                                                           pin_clock_duty,
                                                                           numInsts,
                                                                           numPins,
                                                                           numCells,
                                                                           inPwrId2cellId,
                                                                           inPwrId2portId,
                                                                           inPwrType,
                                                                           cell2inPwr_range,
                                                                           inPwr_ranges,
                                                                           inScaleFactors,
                                                                           inOrders,
                                                                           inRisefalls,
                                                                           inPwr_axis_types,
                                                                           inPwr_axis_lens,
                                                                           inPwr_axis_vals,
                                                                           inPwr_table_vals,
                                                                           inPwr_axis_val_ranges,
                                                                           inPwr_table_val_ranges,
                                                                           inPwr_func,
                                                                           inPwr_func_id,
                                                                           inPwr_func_diff_duty,
                                                                           inPwr_func_ranges,
                                                                           scheduleInInstVec,
                                                                           scheduleInPwrVec,
                                                                           scheduleInPwrValue,
                                                                           scheduleInPwrRange,
                                                                           scheduleInPwrStackDuty,
                                                                           numInItems);
    aggregateInternalPowerValue<<<NUM_BLOCKS(numInsts, THREAD_PER_BLOCK), THREAD_PER_BLOCK, 0, inPwrStream>>>(
        scheduleInInst_range, scheduleInPwrValue, instInPwrValue, numInsts);
    cudaEventRecord(finishInEvent, inPwrStream);

    outputInternalPowerKernel<<<NUM_BLOCKS(numOutItems, threads), threads, 0, outPwrStream>>>(inst_id2cell_id,
                                                                             port_ids,
                                                                             port_ids_range,
                                                                             power_pin_ids_range,
                                                                             isAnyOutputs,
                                                                             isAnyInputs,
                                                                             portVolts,
                                                                             pin_load_cap,
                                                                             pin_clked_activity,
                                                                             pin_rise_slew,
                                                                             pin_fall_slew,
                                                                             pin_is_constant,
                                                                             pin_is_clock,
                                                                             pin_in_activity_map,
                                                                             pin_in_seq_activity_map,
                                                                             pin_activities,
                                                                             pin_duties,
                                                                             pin_origins,
                                                                             pin_clock_duty,
                                                                             numInsts,
                                                                             numPins,
                                                                             numCells,
                                                                             outPwrId2cellId,
                                                                             outPwrId2portId,
                                                                             outPwrType,
                                                                             cell2outPwr_range,
                                                                             outPwr_ranges,
                                                                             outScaleFactors,
                                                                             outOrders,
                                                                             outRisefalls,
                                                                             outPwr_axis_types,
                                                                             outPwr_axis_lens,
                                                                             outPwr_axis_vals,
                                                                             outPwr_table_vals,
                                                                             outPwr_axis_val_ranges,
                                                                             outPwr_table_val_ranges,
                                                                             outPwrLinkPortId,
                                                                             outPwrRelatedPGPinId,
                                                                             outPwrHasRelatedPort,
                                                                             outPwr_func,
                                                                             outPwr_func_id,
                                                                             outPwr_func_diff_duty,
                                                                             outPwr_func_ranges,
                                                                             scheduleOutInstVec,
                                                                             scheduleOutPwrVec,
                                                                             scheduleOutFromActivityValue,
                                                                             scheduleOutDutyValue,
                                                                             scheduleOutEnergyValue,
                                                                             scheduleOutPwrRange,
                                                                             scheduleOutPwrStackDuty,
                                                                             numOutItems);
    computePgDutySum<<<NUM_BLOCKS(numInsts, threads), threads, 0, outPwrStream>>>(power_pin_ids_range,
                                                                 outPwrId2portId,
                                                                 outPwrRelatedPGPinId,
                                                                 outPwrHasRelatedPort,
                                                                 scheduleOutInst_range,
                                                                 scheduleOutPwrVec,
                                                                 scheduleOutFromActivityValue,
                                                                 scheduleOutDutyValue,
                                                                 pg_duty_sum_for_pins,
                                                                 numPgPins,
                                                                 numInsts);
    outputInternalPowerFinalKernel<<<NUM_BLOCKS(numOutItems, threads), threads, 0, outPwrStream>>>(power_pin_ids_range,
                                                                                  pin_clked_activity,
                                                                                  outPwrId2portId,
                                                                                  outPwrLinkPortId,
                                                                                  outPwrRelatedPGPinId,
                                                                                  outPwrHasRelatedPort,
                                                                                  scheduleOutInstVec,
                                                                                  scheduleOutPwrVec,
                                                                                  scheduleOutFromActivityValue,
                                                                                  scheduleOutDutyValue,
                                                                                  scheduleOutEnergyValue,
                                                                                  scheduleOutWeightValue,
                                                                                  scheduleOutPwrValue,
                                                                                  pg_duty_sum_for_pins,
                                                                                  numPgPins,
                                                                                  numOutItems);
    aggregateInternalPowerValue<<<NUM_BLOCKS(numInsts, THREAD_PER_BLOCK), THREAD_PER_BLOCK, 0, outPwrStream>>>(
        scheduleOutInst_range, scheduleOutPwrValue, instOutPwrValue, numInsts);
    cudaEventRecord(finishOutEvent, outPwrStream);

    cudaStreamWaitEvent(inPwrStream, finishInEvent);
    cudaStreamWaitEvent(inPwrStream, finishOutEvent);
    cudaStreamWaitEvent(inPwrStream, finishLeakEvent);
    cudaStreamWaitEvent(inPwrStream, finishSwitchEvent);

    finalAggregate<<<NUM_BLOCKS(numInsts, THREAD_PER_BLOCK), THREAD_PER_BLOCK, 0, inPwrStream>>>(instInPwrValue,
                                                                                 instOutPwrValue,
                                                                                 instLeakPwrValue,
                                                                                 instSwitchPwrValue,
                                                                                 instInternalPwrValue,
                                                                                 instTotalPwrValue,
                                                                                 numInsts);
    instLeakPwrValue_cpu.resize(numInsts);
    instInternalPwrValue_cpu.resize(numInsts);
    // Sync
    // CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    // printf("- GPU: Finish Compute All Power. Runtime: %.4fs\n", duration());
    cudaMemcpyAsync(instLeakPwrValue_cpu.data(), instLeakPwrValue, sizeof(float) * numInsts, cudaMemcpyDeviceToHost, inPwrStream);
    cudaMemcpyAsync(instInternalPwrValue_cpu.data(), instInternalPwrValue, sizeof(float) * numInsts, cudaMemcpyDeviceToHost, inPwrStream);

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    // printf("- GPU: Finish Copy back to cpu. Runtime: %.4fs\n", duration());
}

}  // namespace sta