#include "graph.hpp"
#include <omp.h>
#include <atomic>
#include <unistd.h>
#include <queue>
#define INF_LAYER 20
#define MAX_LAYER 10
#define MIN_ROUTE_LAYER 1
#define MAX_DEPTH 5000
// node_cnt per edge compact entries: max(even-even 5x5=25, odd-odd 4x4=16) = 25
__managed__ double *cost_edges;
__managed__ int *best_change;
__managed__ int edge_cnt;

namespace Lshape_route_detour {

//declaration
void Lshape_route_detour(vector<int> &nets2route);
__managed__ int *macroBorder;
int *macroBorder_cpu;
int cntCongested = 0;
int totalEdgeNum = 0;

__managed__ int *node_cnt_sum, *nodes, *par_nodes, *from, *layer_range;
int node_cnt_estimate;
int parent_cnt_estimate;
__managed__ int *child_num; 
__managed__ int *child_num_sum; 
__managed__ int *in_degree;
__managed__ int *currentChildIDX;

__managed__ int *par_num;
__managed__ int *par_num_sum;
__managed__ int *locks;
__managed__ double *childCosts;
__managed__ int *childCosts_road;
__managed__ unsigned long long *packed_information;

__managed__ unsigned long long *best_path;

__managed__ int *layer_output;
__managed__ int *overlap_flag;
__managed__ double *costs;
__managed__ int *fixed_layers;
__managed__ int *node_net_idx;
__managed__ int *node_net_idx2;

__managed__ int *lock_gpu;

__managed__ int *node_depth;
__managed__ int *net_depth;

__managed__ int *batch_depth;
__managed__ int *depth_node;
__managed__ int *depth_node_per_net;  // per-net sorted depth_node for persistent kernel
__managed__ int *net_depth_start;     // per-net start index in depth_node_per_net
__managed__ int log;
double g_t_commit_demand, g_t_update_wv, g_t_presum, g_t_precompute, g_t_persistent, g_t_presum_general, g_t_commit_edge, g_t_cpu_preprocess;
double time_mark_overlap;
double g_t_cpu_step3, g_t_cpu_step4;
bool *congestionView_cpu;
float *congestionView_xsum_cpu;
float *congestionView_ysum_cpu;
int *node_cnt_sum_cpu, *node_depth_cpu, *net_depth_cpu,
    *nodes_cpu, *node_net_idx_cpu, *node_net_idx2_cpu, *child_num_cpu, *child_num_sum_cpu, *par_num_cpu, *par_num_sum_cpu,
    *par_nodes_cpu, *currentChildIDX_cpu;
int *depth_node_per_net_cpu, *net_depth_start_cpu;

__device__ void atomicMinDouble(double *address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) <= val) {
            break;
        }
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
}

__global__ void init_min_child_costs(int limit) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    childCosts[index] = INF;
}

#define COST_BITS 32
#define COST_SHIFT (64 - COST_BITS)

__device__ int32_t float_to_ordered_int32(float f)
{
    int32_t i = __float_as_int(f);
    return (i >= 0) ? i : i ^ 0x7FFFFFFF;
}

__device__ float ordered_int32_to_float(int32_t i)
{
    return __int_as_float((i >= 0) ? i : i ^ 0x7FFFFFFF);
}

__device__ unsigned long long packCostAndNodeId(float cost, int node_id) {
    int32_t cost_int = float_to_ordered_int32(cost);
    unsigned long long packed = ((unsigned long long)cost_int << COST_SHIFT) | (unsigned int)node_id;
    return packed;
}

__device__ void unpackCostAndNodeId(unsigned long long packed, double* cost, int* node_id) {
    int32_t cost_int = (int32_t)(packed >> COST_SHIFT);
    *cost = (double)ordered_int32_to_float(cost_int);
    *node_id = (int)(packed & ((1ULL << COST_SHIFT) - 1));
}

__device__ const unsigned long long init_cost_with_road = 7208259049189261824;

__global__ void init_road(int limit) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    childCosts_road[index] = 200000000;
    packed_information[index] = init_cost_with_road;
}

__global__ void init_costs(int limit) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index>limit)
    {
        return;
    }
    costs[index] = INF;
}

__device__ int compact_edge_idx(int from_layer, int to_layer) {
    int nL = (from_layer & 1) ? 4 : 5;  // odd→4, even→5 layers per parity class
    return (from_layer >> 1) * nL + (to_layer >> 1);
}

__global__ void precompute_cost_edge(int par_sum)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int edge_id = index / 9;
    if(edge_id>=par_sum) return;
    int target_node_idx = par_nodes[edge_id];
    int from_layer = index%9;
    int from_node_idx = currentChildIDX[edge_id] / 10;
    int tox = nodes[target_node_idx] / Y % X, toy = nodes[target_node_idx] % Y;
    int fromx = nodes[from_node_idx] / Y % X, fromy = nodes[from_node_idx] % Y;
    if(((from_layer & 1 ^ DIR) == 0 && fromy != toy)||((from_layer & 1 ^ DIR) == 1 && fromx != tox))
    {
        for(int to_layer = 0; to_layer < 9; to_layer++) {
            if((to_layer & 1) != (from_layer & 1)) continue;
            cost_edges[edge_id * 25 + compact_edge_idx(from_layer, to_layer)] = INF;
        }
        return;
    }
    assert(fromx == tox || fromy == toy);
    int distance = abs(tox - fromx) + abs(toy - fromy);
    if(distance==0) return;
    int dd=distance / min(distance, 20);
    bool isVertical = (fromx == tox);
    int start_search_pos = isVertical?min(fromy, toy):min(fromx, tox);
    int end_search_pos = isVertical?max(fromy, toy):max(fromx, tox);
    for(int to_layer = 0; to_layer < 9; to_layer++)
    {
        if((to_layer%2)!=(from_layer%2)) continue;
        double min_costt = INF;
        int decide_pos = -1;
        assert(start_search_pos >= 0);
        assert(end_search_pos >= 0);
        assert(dd>0);
        for(int search_pos = start_search_pos+dd; ; search_pos+=dd)
        {
            if(search_pos >= end_search_pos)
            {
                break;
            }
            int search_x, search_y;
            if(isVertical)
            {
                search_x = fromx;
                search_y = search_pos;
            }
            else{
                search_x = search_pos;
                search_y = fromy;
            }
            assert(search_x>=0);
            assert(search_y>=0);
            double via_cost_tmp = 0;
            for(int ll = min(from_layer, to_layer); ll < max(from_layer, to_layer); ll++)
            {
                via_cost_tmp += vcost[demand_idx(ll, search_x, search_y)];
            }
            double cost_tmp = via_cost_tmp;
            if(isVertical)
            {
                cost_tmp += (graph::wire_segment_cost(from_layer, fromx, fromx, min(fromy, search_y), max(fromy, search_y))
                            + graph::wire_segment_cost(to_layer, tox, tox, min(toy, search_y), max(toy, search_y)));
            }else{
                cost_tmp += (graph::wire_segment_cost(from_layer, min(fromx, search_x), max(fromx, search_x), fromy, fromy)
                            + graph::wire_segment_cost(to_layer, min(tox, search_x), max(tox, search_x), toy, toy));
            }
            if(cost_tmp < min_costt)
            {
                min_costt = cost_tmp;
                decide_pos = search_pos;
            }
        }
        int cidx = compact_edge_idx(from_layer, to_layer);
        cost_edges[edge_id * 25 + cidx] = min_costt;
        best_change[edge_id * 25 + cidx] = decide_pos;
    }
}

// Flat version: 1 warp (32 threads) per edge.  At most 25 active threads, each handles
// exactly 1 (from,to) pair.  X-dir edges use only even layers, Y-dir edges only odd layers
// (or vice versa depending on DIR), so max pairs = 5x5 = 25.
// vcost / from_cost / to_cost loaded cooperatively into SMEM, zero inner loops.
__global__ void precompute_cost_edge_flat(int par_sum) {
    __shared__ float smem_via_cum[16][10];
    __shared__ double smem_from_cost[16][10];
    __shared__ double smem_to_cost[16][10];

    int edge_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x / 32;

    if(edge_id >= par_sum) return;

    int target_node_idx = par_nodes[edge_id];
    int from_node_idx = currentChildIDX[edge_id] / 10;
    int tox = nodes[target_node_idx] / Y % X, toy = nodes[target_node_idx] % Y;
    int fromx = nodes[from_node_idx] / Y % X, fromy = nodes[from_node_idx] % Y;

    int distance = abs(tox - fromx) + abs(toy - fromy);
    if(distance == 0) return;

    bool isVertical = (fromx == tox);
    int dd = distance / min(distance, 20);
    int start = isVertical ? min(fromy, toy) : min(fromx, tox);
    int end   = isVertical ? max(fromy, toy) : max(fromx, tox);

    // Determine parity class: vertical edge uses Y-dir layers, horizontal uses X-dir layers.
    bool use_even = isVertical ? (DIR == 1) : (DIR == 0);
    int base_parity = use_even ? 0 : 1;
    int nL = use_even ? 5 : 4;          // number of layers in this parity class
    int n_pairs = nL * nL;              // 16 or 25, both ≤ 25 < 32

    int fl_pair = 0, tl_pair = 0;
    double min_costt = INF;
    int decide_pos = -1;
    bool active = (lane < n_pairs);

    // Each active thread owns exactly 1 (from_layer, to_layer) pair
    if(active) {
        fl_pair = base_parity + (lane / nL) * 2;
        tl_pair = base_parity + (lane % nL) * 2;
    }

    for(int sp = start + dd; sp < end; sp += dd) {
        int sx, sy;
        if(isVertical) { sx = fromx; sy = sp; }
        else           { sx = sp;   sy = fromy; }

        // Phase A: cooperative load — vcost (lane 0..L-1) + from_cost (lane 8..8+nL) + to_cost (lane 8+nL..8+2nL)
        if(lane == 0) smem_via_cum[warp_id][0] = 0;
        if(lane < L)  smem_via_cum[warp_id][lane + 1] = vcost[demand_idx(lane, sx, sy)];
        if(lane >= 8 && lane < 8 + nL) {
            int fl = base_parity + (lane - 8) * 2;
            if(isVertical)
                smem_from_cost[warp_id][fl] = graph::wire_segment_cost(fl, fromx, fromx, min(fromy, sp), max(fromy, sp));
            else
                smem_from_cost[warp_id][fl] = graph::wire_segment_cost(fl, min(fromx, sp), max(fromx, sp), fromy, fromy);
        }
        if(lane >= 8 + nL && lane < 8 + 2 * nL) {
            int tl = base_parity + (lane - 8 - nL) * 2;
            if(isVertical)
                smem_to_cost[warp_id][tl] = graph::wire_segment_cost(tl, tox, tox, min(toy, sp), max(toy, sp));
            else
                smem_to_cost[warp_id][tl] = graph::wire_segment_cost(tl, min(tox, sp), max(tox, sp), toy, toy);
        }
        __syncwarp();

        // Phase B: lane 0 computes prefix sum of vcost
        if(lane == 0) {
            for(int ll = 0; ll < L; ll++)
                smem_via_cum[warp_id][ll + 1] += smem_via_cum[warp_id][ll];
        }
        __syncwarp();

        // Phase C: each active thread computes its single pair
        if(active) {
            float via = fabsf(smem_via_cum[warp_id][tl_pair] - smem_via_cum[warp_id][fl_pair]);
            double total = (double)via + smem_from_cost[warp_id][fl_pair] + smem_to_cost[warp_id][tl_pair];
            if(total < min_costt) {
                min_costt = total;
                decide_pos = sp;
            }
        }
    }

    // Write back
    if(active) {
        int cidx = compact_edge_idx(fl_pair, tl_pair);
        cost_edges[edge_id * 25 + cidx] = min_costt;
        best_change[edge_id * 25 + cidx] = decide_pos;
    }
}

__global__ void Lshape_route_node_cuda(int shift, int end_shift) {
    int node_sequence = blockIdx.x * blockDim.x + threadIdx.x + shift;
    if(node_sequence>=end_shift)
    {
        return;
    }
    int node_idx = depth_node[node_sequence];
    int parent_num_cur = par_num_sum[node_idx+1]-par_num_sum[node_idx];
    int fixed_layer_low = 1 + nodes[node_idx] / X / Y;
    int x = nodes[node_idx] / Y % X, y = nodes[node_idx] % Y;
    int fixed_layer_high = fixed_layer_low==10?0:fixed_layer_low;
    int cur_child_num = child_num_sum[node_idx+1]-child_num_sum[node_idx];

    unsigned long long *cur_best_path = best_path + child_num_sum[node_idx] * MAX_LAYER;
    double *cur_childCosts = childCosts + child_num_sum[node_idx] * MAX_LAYER;
    int *cur_childCosts_road = childCosts_road + child_num_sum[node_idx] * MAX_LAYER;
    unsigned long long *cur_packed_information = packed_information + child_num_sum[node_idx] * MAX_LAYER;
    double minChildCosts[6];
    int bestPaths[6];
    for (int lowLayerIndex = MIN_ROUTE_LAYER; lowLayerIndex <= fixed_layer_low; lowLayerIndex++) {
        for(int cid = 0; cid < cur_child_num; cid++)
        {
            minChildCosts[cid] = INF;
        }
        double via_cost = 0;
        for (int layerIndex = lowLayerIndex; layerIndex < (L+1); layerIndex++) {
            if(layerIndex>lowLayerIndex)
            {   
                via_cost += vcost[demand_idx(layerIndex - 2, x, y)];
            }
            for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                double cost;
                int nodeddd;
                unpackCostAndNodeId(cur_packed_information[childIndex * MAX_LAYER + layerIndex], &cost, &nodeddd);
                assert(nodeddd>=0);
                double cur_child_cost = cost;
                if (cur_child_cost < minChildCosts[childIndex]) {
                    minChildCosts[childIndex] = cur_child_cost;
                    bestPaths[childIndex] = nodeddd * MAX_LAYER + layerIndex;
                }
            }
            if (layerIndex >= fixed_layer_high) {
                double cost = via_cost;
                for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                {
                    cost += minChildCosts[childIndex];
                }
                if (cost<INF && cost < costs[node_idx*MAX_LAYER+layerIndex]) {
                    costs[node_idx*MAX_LAYER+layerIndex] = cost;
                    for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                    {
                        cur_best_path[childIndex * MAX_LAYER + layerIndex] = bestPaths[childIndex];
                    }
                }
            }
        }
        for (int layerIndex = (L+1) - 2; layerIndex >= lowLayerIndex; layerIndex--) {//
            if (costs[node_idx*MAX_LAYER+layerIndex + 1] < costs[node_idx*MAX_LAYER+layerIndex]) {
                costs[node_idx*MAX_LAYER+layerIndex] = costs[node_idx*MAX_LAYER+layerIndex + 1];
                for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                {
                    cur_best_path[childIndex * MAX_LAYER + layerIndex] = cur_best_path[childIndex * MAX_LAYER + layerIndex+1];
                }
            }
        }
    }
    int node_x = nodes[node_idx] / Y % X, node_y = nodes[node_idx] % Y; 

    for(int par_id = 0; par_id < parent_num_cur; par_id++)
    {
        int parent_IDX = par_nodes[par_num_sum[node_idx] + par_id];
        int child_index_of_current_node = currentChildIDX[par_num_sum[node_idx] + par_id]%10;
        double *parent_childCosts = childCosts + child_num_sum[parent_IDX] * MAX_LAYER;
        int *parent_childCosts_road = childCosts_road + child_num_sum[parent_IDX] * MAX_LAYER;
        unsigned long long *parent_packed_information = packed_information + child_num_sum[parent_IDX] * MAX_LAYER;
        int px = nodes[parent_IDX] / Y % X, py = nodes[parent_IDX] % Y; 
        assert(px==node_x||py==node_y);
        for(int layer = MIN_ROUTE_LAYER; layer<MAX_LAYER; layer++)
        {
            if((layer & 1 ^ DIR) == 1 && node_y != py) continue;
            if((layer & 1 ^ DIR) == 0 && node_x != px) continue;
            int index_ = child_index_of_current_node * MAX_LAYER + layer;
            double cost = costs[node_idx * MAX_LAYER + layer] + graph::wire_segment_cost(layer-1, min(node_x, px), max(node_x, px), min(node_y, py), max(node_y, py));
            atomicMin(parent_packed_information + index_, packCostAndNodeId(cost, node_idx));
        }
    }
}

__global__ void Lshape_route_node_layer_change_cuda(int shift, int end_shift) {
    int node_sequence = blockIdx.x * blockDim.x + threadIdx.x + shift;
    if(node_sequence>=end_shift)
    {
        return;
    }
    int node_idx = depth_node[node_sequence];
    int parent_num_cur = par_num_sum[node_idx+1]-par_num_sum[node_idx];
    int fixed_layer_low = 1 + nodes[node_idx] / X / Y;
    int x = nodes[node_idx] / Y % X, y = nodes[node_idx] % Y;
    int fixed_layer_high = fixed_layer_low==10?0:fixed_layer_low;
    int cur_child_num = child_num_sum[node_idx+1]-child_num_sum[node_idx];

    unsigned long long *cur_best_path = best_path + child_num_sum[node_idx] * MAX_LAYER;
    double *cur_childCosts = childCosts + child_num_sum[node_idx] * MAX_LAYER;
    int *cur_childCosts_road = childCosts_road + child_num_sum[node_idx] * MAX_LAYER;
    unsigned long long *cur_packed_information = packed_information + child_num_sum[node_idx] * MAX_LAYER;
    double minChildCosts[5];
    unsigned long long bestPaths[5];
    for (int lowLayerIndex = MIN_ROUTE_LAYER; lowLayerIndex <= fixed_layer_low; lowLayerIndex++) {
        for(int cid = 0; cid<cur_child_num; cid++)
        {
            minChildCosts[cid] = INF;
        }
        double via_cost = 0;
        for (int layerIndex = lowLayerIndex; layerIndex < (L+1); layerIndex++) {
            if(layerIndex>lowLayerIndex)
            {   
                via_cost += vcost[demand_idx(layerIndex - 2, x, y)];
            }
            for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                double cost;
                int nodeddd;
                unpackCostAndNodeId(cur_packed_information[childIndex * MAX_LAYER + layerIndex], &cost, &nodeddd);
                double cur_child_cost = cost;
                assert(nodeddd >= 0);
                if (cur_child_cost < minChildCosts[childIndex]) {
                    minChildCosts[childIndex] = cur_child_cost;
                    bestPaths[childIndex] = (unsigned long long)nodeddd * MAX_LAYER + layerIndex;
                }
            }
            if (layerIndex >= fixed_layer_high) {
                double cost = via_cost;
                for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                {
                    cost += minChildCosts[childIndex];
                }
                if (cost<INF && cost < costs[node_idx * MAX_LAYER+layerIndex]) {
                    costs[node_idx * MAX_LAYER + layerIndex] = cost;
                    for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                    {
                        cur_best_path[childIndex * MAX_LAYER + layerIndex] = bestPaths[childIndex];
                    }
                }
            }
        }
        for (int layerIndex = (L+1) - 2; layerIndex >= lowLayerIndex; layerIndex--) {//
            if (costs[node_idx*MAX_LAYER+layerIndex + 1] < costs[node_idx*MAX_LAYER+layerIndex]) {
                costs[node_idx*MAX_LAYER+layerIndex] = costs[node_idx*MAX_LAYER+layerIndex + 1];
                for (int childIndex = 0; childIndex < cur_child_num; childIndex++)
                {
                    cur_best_path[childIndex * MAX_LAYER + layerIndex] = cur_best_path[childIndex * MAX_LAYER + layerIndex+1];
                }
            }
        }
    }
    int node_x = nodes[node_idx] / Y % X, node_y = nodes[node_idx] % Y; 
    unsigned long long packed_information_cache[11];
    for(int par_id = 0; par_id < parent_num_cur; par_id++)
    {
        int parent_IDX = par_nodes[par_num_sum[node_idx] + par_id];
        int child_index_of_current_node = currentChildIDX[par_num_sum[node_idx] + par_id] % 10;
        int parent_shift_base = child_num_sum[parent_IDX] * MAX_LAYER;
        double *parent_childCosts = childCosts + parent_shift_base;
        int *parent_childCosts_road = childCosts_road + parent_shift_base;
        unsigned long long *parent_packed_information = packed_information + parent_shift_base;
        int px = nodes[parent_IDX] / Y % X, py = nodes[parent_IDX] % Y;
        int minx = min(node_x, px), maxx = max(node_x, px), miny = min(node_y, py), maxy = max(node_y, py);
        assert(px == node_x || py == node_y);
        
        for(int target_layer=0; target_layer<MAX_LAYER; target_layer++)
        {
            if((target_layer<MIN_ROUTE_LAYER)||(target_layer>=MAX_LAYER)) continue;
            int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
            packed_information_cache[target_layer] = *(parent_packed_information + index_);
        }
        for(int layer = MIN_ROUTE_LAYER; layer < MAX_LAYER; layer++) // output=1-9
        {
            if((layer & 1 ^ DIR) == 1 && node_y != py) continue;
            if((layer & 1 ^ DIR) == 0 && node_x != px) continue;
            double cost_base = costs[node_idx * MAX_LAYER + layer];
            assert(cost_base<INF);
            for(int target_layer = MIN_ROUTE_LAYER + (1 - layer%2); target_layer< MAX_LAYER; target_layer+=2)
            {
                if((target_layer<MIN_ROUTE_LAYER)||(target_layer>=MAX_LAYER)) continue;
                int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
                double cost2 = INF;
                int shift_modify = parent_shift_base + index_;
                int possibility_choosed = 82;
                if((target_layer == layer))
                {
                    cost2 = cost_base + graph::wire_segment_cost(layer-1, minx, maxx, miny, maxy);
                }
                else if(abs(node_x-px)+abs(node_y-py)>4){
                    int possibility_sequence = (layer-1) * 9 + (target_layer-1);
                    double c_e = cost_edges[(par_num_sum[node_idx] + par_id) * 25 + compact_edge_idx(layer-1, target_layer-1)];
                    if(c_e < INF){
                        cost2 = cost_base + c_e;
                        possibility_choosed = possibility_sequence;
                    } else{
                        continue;
                    }
                }
                else{
                    continue;
                }
                volatile unsigned long long new_value = packCostAndNodeId(cost2, node_idx * 100 + possibility_choosed);
                if(new_value<packed_information_cache[target_layer])
                {
                    packed_information_cache[target_layer] = new_value;
                }
            }
        }
        
        for(int target_layer = MIN_ROUTE_LAYER; target_layer< MAX_LAYER; target_layer++)
        {
            if((target_layer<MIN_ROUTE_LAYER)||(target_layer>=MAX_LAYER)) continue;
            int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
            atomicMin(parent_packed_information + index_, packed_information_cache[target_layer]);//@@
        }   
    }
}

__global__ void get_routing_tree_cuda(int shift, int end_shift, int depth, int stamp) {
    int node_sequence = blockIdx.x * blockDim.x + threadIdx.x + shift;
    if(node_sequence>=end_shift)
    {
        return;
    }
    int node_id = depth_node[node_sequence];
    int net_id = node_net_idx[node_id];
    assert(net_id<NET_NUM);
    assert(pin_acc_num_phase2[net_id]>=0);
    int *net_routes = routes_phase2 + pin_acc_num_phase2[net_id] * ROUTE_PER_PIN_PHASE2;
    unsigned long long *cur_best_path = best_path + child_num_sum[node_id] * MAX_LAYER;

    int l = nodes[node_id] / Y / X;
    int cur_x = nodes[node_id] / Y % X, cur_y = nodes[node_id] % Y;
    if(par_num_sum[node_id+1]-par_num_sum[node_id]==0)
    {
        int min_layer = 0;
        double min_cost = costs[node_id * MAX_LAYER];
        for(int layer = 1; layer < MAX_LAYER; layer++)
        {
            if(costs[node_id * MAX_LAYER + layer] < min_cost)
            {
                min_cost = costs[ node_id * MAX_LAYER + layer];
                min_layer = layer;
            }
        }
        layer_output[node_id] = min_layer;
        net_routes[0] = 1;
    } else{
        int par_layer = -1;
        int par_idx = -1;
        int par_sequence = -1;
        for(int par_id = 0; par_id< par_num_sum[node_id+1]-par_num_sum[node_id]; par_id++)
        {
            int par_node = par_nodes[par_num_sum[node_id]+par_id];
            if(layer_output[par_node]>=0)
            {
                par_idx = par_node;
                par_sequence = par_id;
                par_layer = layer_output[par_node];
                int child_index_of_current_node = currentChildIDX[par_num_sum[node_id]+par_sequence]%10;
                unsigned long long *par_best_path = best_path + child_num_sum[par_idx] * MAX_LAYER;
                unsigned long long path = par_best_path[child_index_of_current_node * MAX_LAYER + par_layer];
                int child_idx = path / MAX_LAYER;
                assert(child_idx>=0);
                if(child_idx == node_id)
                {
                    layer_output[node_id] = path % MAX_LAYER;
                    int px = nodes[par_idx] / Y % X, py = nodes[par_idx] % Y;
                    assert(px==cur_x||py==cur_y); 
                    if(px==cur_x && cur_y!=py)
                    {
                        graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, px, px, min(py,cur_y), max(py,cur_y), stamp);
                        int idd1 = atomicAdd(net_routes,2);
                        net_routes[idd1] = IDX(layer_output[node_id] - 1, px, min(py,cur_y));
                        net_routes[idd1+1] = IDX(layer_output[node_id] - 1, px, max(py,cur_y));
                        assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                    }
                    else if(py==cur_y && cur_x != px)
                    {
                        graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, min(px,cur_x), max(px,cur_x), py, py, stamp);
                        int idd1 = atomicAdd(net_routes,2);
                        net_routes[idd1] = IDX(layer_output[node_id] - 1, min(px,cur_x), py);
                        net_routes[idd1+1] = IDX(layer_output[node_id] - 1, max(px,cur_x), py);
                        assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                    }
                    break;
                }else{
                    layer_output[node_id] = -1;
                }
            }
        }
        if(par_layer==-1)
        {
            layer_output[node_id] = -1;
            return;
        }
        int child_index_of_current_node = currentChildIDX[par_num_sum[node_id]+par_sequence]%10;
        unsigned long long *par_best_path = best_path + child_num_sum[par_idx] * MAX_LAYER;
        unsigned long long path = par_best_path[child_index_of_current_node * MAX_LAYER + par_layer];
        unsigned long long child_idx = path / MAX_LAYER;
        assert(child_idx>=0);
        if( child_idx != node_id)
        {
            layer_output[node_id] = -1;
            return;
        }
    }
    int num_child = child_num_sum[node_id+1] - child_num_sum[node_id];
    int minl = l+1;
    int maxl = (l+1)==MAX_LAYER?1:minl;
    minl = min(minl,layer_output[node_id]);
    maxl = max(maxl,layer_output[node_id]);
    assert(num_child>=0);
    if(num_child>0)
    {
        for(int child_id=0; child_id<num_child; child_id++)
        {
            int layer_of_child = cur_best_path[child_id * MAX_LAYER + layer_output[node_id]] % MAX_LAYER;
            assert(layer_of_child!=0);
            minl = min(layer_of_child, minl);
            maxl = max(layer_of_child, maxl);
        }
    }
    if(minl<maxl)
    {
        int idd1 = atomicAdd(net_routes,2);
        net_routes[idd1] = IDX(minl - 1, cur_x, cur_y);
        net_routes[idd1+1] = IDX(maxl - 1, cur_x, cur_y);
        assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
    }
}


__global__ void get_routing_tree_layer_change_cuda(int shift, int end_shift, int depth, int stamp) {
    int node_sequence = blockIdx.x * blockDim.x + threadIdx.x + shift;
    if(node_sequence>=end_shift)
    {
        return;
    }
    int node_id = depth_node[node_sequence];
    int net_id = node_net_idx[node_id];
    assert(net_id<NET_NUM);
    assert(pin_acc_num_phase2[net_id]>=0);
    int *net_routes = routes_phase2 + pin_acc_num_phase2[net_id] * ROUTE_PER_PIN_PHASE2;

    unsigned long long *cur_best_path = best_path + child_num_sum[node_id] * MAX_LAYER;

    int l = nodes[node_id] / Y / X;
    int cur_x = nodes[node_id] / Y % X, cur_y = nodes[node_id] % Y;
    if(par_num_sum[node_id+1]-par_num_sum[node_id]==0)
    {
        int min_layer = 0;
        double min_cost = costs[node_id * MAX_LAYER];
        for(int layer = 1; layer < MAX_LAYER; layer++)
        {
            if(costs[node_id * MAX_LAYER + layer] < min_cost)
            {
                min_cost = costs[ node_id * MAX_LAYER + layer];
                min_layer = layer;
            }
        }
        layer_output[node_id] = min_layer;
        net_routes[0] = 1;
    } else{
        int par_layer = -1;
        int par_idx = -1;
        int par_sequence = -1;
        for(int par_id = 0; par_id< par_num_sum[node_id+1]-par_num_sum[node_id]; par_id++)
        {
            int edge_id = par_num_sum[node_id]+par_id;
            int par_node = par_nodes[par_num_sum[node_id]+par_id];
            if(layer_output[par_node]>0)
            {
                par_idx = par_node;
                par_sequence = par_id;
                par_layer = layer_output[par_node];
                int child_index_of_current_node = currentChildIDX[par_num_sum[node_id]+par_sequence]%10;
                unsigned long long *par_best_path = best_path + child_num_sum[par_idx] * MAX_LAYER;
                unsigned long long path = par_best_path[child_index_of_current_node * MAX_LAYER + par_layer];
                assert(path>=0);
                unsigned long long child_idx = path / MAX_LAYER / 100;
                assert(child_idx>=0);
                unsigned long long possibility_choosed = (path / MAX_LAYER) % 100;
                if(child_idx == node_id)
                {
                    if(possibility_choosed==82)
                    {
                        layer_output[node_id] = path % MAX_LAYER;
                    }
                    else{
                        layer_output[node_id] = possibility_choosed / 9 + 1;
                    }
                    int px = nodes[par_idx] / Y % X, py = nodes[par_idx] % Y;
                    assert(px==cur_x||py==cur_y); 
                    if(px==cur_x && cur_y!=py)
                    {
                        if(possibility_choosed==82)
                        {
                            graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, px, px, min(py,cur_y), max(py,cur_y), stamp);
                            int idd1 = atomicAdd(net_routes,2);
                            assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                            net_routes[idd1] = IDX(layer_output[node_id] - 1, px, min(py,cur_y));
                            net_routes[idd1+1] = IDX(layer_output[node_id] - 1, px, max(py,cur_y));
                            assert(IDX(layer_output[node_id] - 1, px, min(py,cur_y))>=0);
                            assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                        }
                        else{
                            assert(possibility_choosed<81);
                            int from_layer = possibility_choosed / 9;
                            int to_layer = possibility_choosed % 9;
                            assert((path % MAX_LAYER)==(to_layer + 1));
                            int change_pos = best_change[edge_id * 25 + compact_edge_idx(from_layer, to_layer)];

                            assert(change_pos>min(cur_y, py));
                            assert(change_pos<max(cur_y, py));
                            assert((from_layer%2)==(to_layer%2));
                            assert((from_layer%2)==0);// vertical
                            graph::atomic_add_unit_demand_wire_segment(from_layer, cur_x, cur_x, min(cur_y,change_pos), max(cur_y,change_pos), stamp);
                            graph::atomic_add_unit_demand_wire_segment(to_layer, cur_x, cur_x, min(py,change_pos), max(py,change_pos), stamp);
                            int idd1 = atomicAdd(net_routes,6);
                            net_routes[idd1] = IDX(from_layer, cur_x, min(cur_y,change_pos));
                            net_routes[idd1+1] = IDX(from_layer, cur_x,  max(cur_y,change_pos));
                            assert(from_layer!=to_layer);
                            net_routes[idd1+2] = IDX(min(from_layer, to_layer), cur_x, change_pos);
                            net_routes[idd1+3] = IDX(max(from_layer, to_layer), cur_x, change_pos);
                            net_routes[idd1+4] = IDX(to_layer, cur_x, min(py,change_pos));
                            net_routes[idd1+5] = IDX(to_layer, cur_x,  max(py,change_pos));
                            assert(idd1+5<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                        }
                    }
                    else if(py==cur_y && cur_x != px)
                    {
                        if(possibility_choosed==82)
                        {
                            graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, min(px,cur_x), max(px,cur_x), py, py, stamp);
                            int idd1 = atomicAdd(net_routes,2);
                            net_routes[idd1] = IDX(layer_output[node_id] - 1, min(px,cur_x), py);
                            net_routes[idd1+1] = IDX(layer_output[node_id] - 1, max(px,cur_x), py);
                            assert(IDX(layer_output[node_id] - 1, min(px,cur_x), py)>=0);
                            assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                        }
                        else{
                            assert(possibility_choosed<81);
                            int from_layer = possibility_choosed / 9;
                            int to_layer = possibility_choosed % 9;
                            assert((path % MAX_LAYER)==(to_layer + 1));
                            int change_pos = best_change[edge_id * 25 + compact_edge_idx(from_layer, to_layer)];
                            assert(change_pos>min(cur_x, px));
                            assert(change_pos<max(cur_x, px));
                            assert((from_layer%2)==(to_layer%2));
                            assert((from_layer%2)==1);
                            graph::atomic_add_unit_demand_wire_segment(from_layer, min(cur_x,change_pos), max(cur_x,change_pos), cur_y, cur_y, stamp);
                            graph::atomic_add_unit_demand_wire_segment(to_layer, min(px,change_pos), max(px,change_pos), cur_y, cur_y, stamp);
                            int idd1 = atomicAdd(net_routes,6);
                            net_routes[idd1] = IDX(from_layer, min(cur_x,change_pos), cur_y);
                            net_routes[idd1+1] = IDX(from_layer, max(cur_x,change_pos), cur_y);
                            assert(from_layer!=to_layer);
                            net_routes[idd1+2] = IDX(min(from_layer, to_layer), change_pos, cur_y);
                            net_routes[idd1+3] = IDX(max(from_layer, to_layer), change_pos, cur_y);
                            net_routes[idd1+4] = IDX(to_layer, min(px,change_pos), cur_y);
                            net_routes[idd1+5] = IDX(to_layer, max(px,change_pos), cur_y);
                            assert(idd1+5<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
                        }
                    }
                    break;
                }else{
                    layer_output[node_id] = -1;
                }
            }
        }
        if(par_layer==-1)
        {
            layer_output[node_id] = -1;
            return;
        }
        int child_index_of_current_node = currentChildIDX[par_num_sum[node_id]+par_sequence]%10;
        unsigned long long *par_best_path = best_path + child_num_sum[par_idx] * MAX_LAYER;
        unsigned long long path = par_best_path[child_index_of_current_node * MAX_LAYER + par_layer];
        unsigned long long child_idx = path / MAX_LAYER / 100;
        if( child_idx != node_id)
        {
            layer_output[node_id] = -1;
            return;
        }
    }
    int num_child = child_num_sum[node_id+1] - child_num_sum[node_id];
    int minl = l+1; //l:0-8-->2nd - 10th layers
    int maxl = (l+1)==MAX_LAYER?1:minl;
    minl = min(minl,layer_output[node_id]);
    maxl = max(maxl,layer_output[node_id]);
    assert(num_child>=0);
    if(num_child>0)
    {
        for(int child_id=0; child_id<num_child; child_id++)
        {
            int layer_of_child = cur_best_path[child_id * MAX_LAYER + layer_output[node_id]] % MAX_LAYER;
            assert(layer_of_child!=0);
            minl = min(layer_of_child, minl);
            maxl = max(layer_of_child, maxl);
        }
    }
    if(minl<maxl)
    {
        int idd1 = atomicAdd(net_routes,2);
        net_routes[idd1] = IDX(minl - 1, cur_x, cur_y);
        net_routes[idd1+1] = IDX(maxl - 1, cur_x, cur_y);
        assert(IDX(minl - 1, cur_x, cur_y)>=0);
        assert(idd1+1<ROUTE_PER_PIN_PHASE2*(pin_acc_num[net_id+1]-pin_acc_num[net_id]));
    }
}

__global__ void initWithLargeValue(int* data, int value, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        data[index] = value;
    }
}
// ====================================================================
// Persistent kernel: one block per net. Processes DP bottom-up then TR top-down.
// Uses depth_node_per_net (sorted by net, depth) with net_depth_start for indexing.
// Identical logic to Lshape_route_node_layer_change_cuda + get_routing_tree_layer_change_cuda,
// but with __syncthreads() between depth levels instead of per-depth kernel launches.
// Keeps atomicMin for write-back (same as original kernel).
// ====================================================================
#define MAX_NET_DEPTH 128
__launch_bounds__(128, 1)
__global__ void Lshape_route_net_persistent_cuda(int batch_offset, int batch_net_count, int stamp, int *pass_net_map = nullptr) {
    int local_idx = blockIdx.x;
    if (local_idx >= batch_net_count) return;
    int global_net_id = pass_net_map ? pass_net_map[local_idx] : (batch_offset + local_idx);

    int start = net_depth_start[global_net_id];
    int end   = net_depth_start[global_net_id + 1];
    int total = end - start;
    if (total == 0) return;

    // --- Phase 0: Find depth boundaries within this net's range ---
    __shared__ int depth_boundary[MAX_NET_DEPTH];
    __shared__ int num_depth_levels;

    if (threadIdx.x == 0) {
        int cur_d = -1, b = 0;
        for (int i = 0; i < total; i++) {
            int node = depth_node_per_net[start + i];
            int d = node_depth[node];
            if (d != cur_d) {
                depth_boundary[b++] = i;
                cur_d = d;
            }
        }
        depth_boundary[b++] = total;
        num_depth_levels = b;  // distinct depth levels + 1 sentinel
    }
    __syncthreads();

    // ============================================================
    // Phase A: DP BOTTOM-UP (deepest depth → shallowest = root)
    // ============================================================
    for (int d_idx = num_depth_levels - 2; d_idx >= 0; d_idx--) {
        int d_start = depth_boundary[d_idx];
        int d_end   = depth_boundary[d_idx + 1];
        int count   = d_end - d_start;

        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            int node_idx = depth_node_per_net[start + d_start + i];

            // ---- Phase A.1: Child cost aggregation (identical to original DP kernel) ----
            int parent_num_cur = par_num_sum[node_idx + 1] - par_num_sum[node_idx];
            int fixed_layer_low = 1 + nodes[node_idx] / X / Y;
            int x = nodes[node_idx] / Y % X, y = nodes[node_idx] % Y;
            int fixed_layer_high = fixed_layer_low == 10 ? 0 : fixed_layer_low;
            int cur_child_num = child_num_sum[node_idx + 1] - child_num_sum[node_idx];

            unsigned long long *cur_best_path = best_path + child_num_sum[node_idx] * MAX_LAYER;
            double *cur_childCosts = childCosts + child_num_sum[node_idx] * MAX_LAYER;
            int *cur_childCosts_road = childCosts_road + child_num_sum[node_idx] * MAX_LAYER;
            unsigned long long *cur_packed_information = packed_information + child_num_sum[node_idx] * MAX_LAYER;

            double via_prefix[MAX_LAYER + 1];
            via_prefix[0] = 0.0;
            for (int l = 0; l < L; l++) {
                via_prefix[l + 1] = via_prefix[l] + vcost[demand_idx(l, x, y)];
            }

            double minChildCosts[5];
            unsigned long long bestPaths[5];
            for (int lowLayerIndex = MIN_ROUTE_LAYER; lowLayerIndex <= fixed_layer_low; lowLayerIndex++) {
                for (int cid = 0; cid < cur_child_num; cid++) {
                    minChildCosts[cid] = INF;
                }
                for (int layerIndex = lowLayerIndex; layerIndex < (L + 1); layerIndex++) {
                    double via_cost = via_prefix[layerIndex - 1] - via_prefix[lowLayerIndex - 1];
                    for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                        double cost;
                        int nodeddd;
                        unpackCostAndNodeId(cur_packed_information[childIndex * MAX_LAYER + layerIndex], &cost, &nodeddd);
                        if (cost < minChildCosts[childIndex]) {
                            minChildCosts[childIndex] = cost;
                            bestPaths[childIndex] = (unsigned long long)nodeddd * MAX_LAYER + layerIndex;
                        }
                    }
                    if (layerIndex >= fixed_layer_high) {
                        double cost = via_cost;
                        for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                            cost += minChildCosts[childIndex];
                        }
                        if (cost < INF && cost < costs[node_idx * MAX_LAYER + layerIndex]) {
                            costs[node_idx * MAX_LAYER + layerIndex] = cost;
                            for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                                cur_best_path[childIndex * MAX_LAYER + layerIndex] = bestPaths[childIndex];
                            }
                        }
                    }
                }
                for (int layerIndex = (L + 1) - 2; layerIndex >= lowLayerIndex; layerIndex--) {
                    if (costs[node_idx * MAX_LAYER + layerIndex + 1] < costs[node_idx * MAX_LAYER + layerIndex]) {
                        costs[node_idx * MAX_LAYER + layerIndex] = costs[node_idx * MAX_LAYER + layerIndex + 1];
                        for (int childIndex = 0; childIndex < cur_child_num; childIndex++) {
                            cur_best_path[childIndex * MAX_LAYER + layerIndex] = cur_best_path[childIndex * MAX_LAYER + layerIndex + 1];
                        }
                    }
                }
            }

            // ---- Phase A.2: Propagate to parents (same as original, with atomicMin) ----
            int node_x = nodes[node_idx] / Y % X, node_y = nodes[node_idx] % Y;
            unsigned long long packed_information_cache[11];
            for (int par_id = 0; par_id < parent_num_cur; par_id++) {
                int parent_IDX = par_nodes[par_num_sum[node_idx] + par_id];
                int child_index_of_current_node = currentChildIDX[par_num_sum[node_idx] + par_id] % 10;
                int parent_shift_base = child_num_sum[parent_IDX] * MAX_LAYER;
                double *parent_childCosts = childCosts + parent_shift_base;
                int *parent_childCosts_road = childCosts_road + parent_shift_base;
                unsigned long long *parent_packed_information = packed_information + parent_shift_base;
                int px = nodes[parent_IDX] / Y % X, py = nodes[parent_IDX] % Y;
                int minx = min(node_x, px), maxx = max(node_x, px), miny = min(node_y, py), maxy = max(node_y, py);

                for (int target_layer = 0; target_layer < MAX_LAYER; target_layer++) {
                    if ((target_layer < MIN_ROUTE_LAYER) || (target_layer >= MAX_LAYER)) continue;
                    int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
                    packed_information_cache[target_layer] = *(parent_packed_information + index_);
                }
                for (int layer = MIN_ROUTE_LAYER; layer < MAX_LAYER; layer++) {
                    if ((layer & 1 ^ DIR) == 1 && node_y != py) continue;
                    if ((layer & 1 ^ DIR) == 0 && node_x != px) continue;
                    double cost_base = costs[node_idx * MAX_LAYER + layer];
                    for (int target_layer = MIN_ROUTE_LAYER + (1 - layer % 2); target_layer < MAX_LAYER; target_layer += 2) {
                        if ((target_layer < MIN_ROUTE_LAYER) || (target_layer >= MAX_LAYER)) continue;
                        int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
                        double cost2 = INF;
                        int possibility_choosed = 82;
                        if ((target_layer == layer)) {
                            cost2 = cost_base + graph::wire_segment_cost(layer - 1, minx, maxx, miny, maxy);
                        } else if (abs(node_x - px) + abs(node_y - py) > 4) {
                            int possibility_sequence = (layer - 1) * 9 + (target_layer - 1);
                            double c_e = cost_edges[(par_num_sum[node_idx] + par_id) * 25 + compact_edge_idx(layer-1, target_layer-1)];
                            if (c_e < INF) {
                                cost2 = cost_base + c_e;
                                possibility_choosed = possibility_sequence;
                            } else { continue; }
                        } else { continue; }
                        unsigned long long new_value = packCostAndNodeId(cost2, node_idx * 100 + possibility_choosed);
                        if (new_value < packed_information_cache[target_layer]) {
                            packed_information_cache[target_layer] = new_value;
                        }
                    }
                }
                // Write-back with atomicMin (same as original)
                for (int target_layer = MIN_ROUTE_LAYER; target_layer < MAX_LAYER; target_layer++) {
                    if ((target_layer < MIN_ROUTE_LAYER) || (target_layer >= MAX_LAYER)) continue;
                    int index_ = child_index_of_current_node * MAX_LAYER + target_layer;
                    unsigned long long cur = __ldg(parent_packed_information + index_);
                    if (packed_information_cache[target_layer] < cur) {
                        atomicMin(parent_packed_information + index_, packed_information_cache[target_layer]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ============================================================
    // Phase B: TR TOP-DOWN (shallowest = root → deepest)
    // ============================================================
    int net_id_for_routes = node_net_idx[depth_node_per_net[start]];

    for (int d_idx = 0; d_idx < num_depth_levels - 1; d_idx++) {
        int d_start = depth_boundary[d_idx];
        int d_end   = depth_boundary[d_idx + 1];
        int count   = d_end - d_start;

        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            int node_id = depth_node_per_net[start + d_start + i];

            unsigned long long *cur_best_path = best_path + child_num_sum[node_id] * MAX_LAYER;
            int *net_routes = routes_phase2 + pin_acc_num_phase2[net_id_for_routes] * ROUTE_PER_PIN_PHASE2;

            int l = nodes[node_id] / Y / X;
            int cur_x = nodes[node_id] / Y % X, cur_y = nodes[node_id] % Y;

            if (par_num_sum[node_id + 1] - par_num_sum[node_id] == 0) {
                // Root: pick min-cost layer
                int min_layer = 0;
                double min_cost = costs[node_id * MAX_LAYER];
                for (int layer = 1; layer < MAX_LAYER; layer++) {
                    if (costs[node_id * MAX_LAYER + layer] < min_cost) {
                        min_cost = costs[node_id * MAX_LAYER + layer];
                        min_layer = layer;
                    }
                }
                layer_output[node_id] = min_layer;
                net_routes[0] = 1;
            } else {
                int par_layer = -1, par_idx = -1, par_sequence = -1;
                for (int par_id = 0; par_id < par_num_sum[node_id + 1] - par_num_sum[node_id]; par_id++) {
                    int edge_id = par_num_sum[node_id] + par_id;
                    int par_node = par_nodes[par_num_sum[node_id] + par_id];
                    if (layer_output[par_node] > 0) {
                        par_idx = par_node;
                        par_sequence = par_id;
                        par_layer = layer_output[par_node];
                        int child_index_of_current_node = currentChildIDX[par_num_sum[node_id] + par_sequence] % 10;
                        unsigned long long *par_best_path = best_path + child_num_sum[par_idx] * MAX_LAYER;
                        unsigned long long path = par_best_path[child_index_of_current_node * MAX_LAYER + par_layer];
                        unsigned long long child_idx = path / MAX_LAYER / 100;
                        unsigned long long possibility_choosed = (path / MAX_LAYER) % 100;
                        if (child_idx == node_id) {
                            if (possibility_choosed == 82) {
                                layer_output[node_id] = path % MAX_LAYER;
                            } else {
                                layer_output[node_id] = possibility_choosed / 9 + 1;
                            }
                            int px = nodes[par_idx] / Y % X, py = nodes[par_idx] % Y;
                            if (px == cur_x && cur_y != py) {
                                if (possibility_choosed == 82) {
                                    graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, px, px, min(py, cur_y), max(py, cur_y), stamp);
                                    int idd1 = atomicAdd(net_routes, 2);
                                    net_routes[idd1] = IDX(layer_output[node_id] - 1, px, min(py, cur_y));
                                    net_routes[idd1 + 1] = IDX(layer_output[node_id] - 1, px, max(py, cur_y));
                                } else {
                                    int from_layer = possibility_choosed / 9;
                                    int to_layer = possibility_choosed % 9;
                                    int change_pos = best_change[edge_id * 25 + compact_edge_idx(from_layer, to_layer)];
                                    graph::atomic_add_unit_demand_wire_segment(from_layer, cur_x, cur_x, min(cur_y, change_pos), max(cur_y, change_pos), stamp);
                                    graph::atomic_add_unit_demand_wire_segment(to_layer, cur_x, cur_x, min(py, change_pos), max(py, change_pos), stamp);
                                    int idd1 = atomicAdd(net_routes, 6);
                                    net_routes[idd1] = IDX(from_layer, cur_x, min(cur_y, change_pos));
                                    net_routes[idd1 + 1] = IDX(from_layer, cur_x, max(cur_y, change_pos));
                                    net_routes[idd1 + 2] = IDX(min(from_layer, to_layer), cur_x, change_pos);
                                    net_routes[idd1 + 3] = IDX(max(from_layer, to_layer), cur_x, change_pos);
                                    net_routes[idd1 + 4] = IDX(to_layer, cur_x, min(py, change_pos));
                                    net_routes[idd1 + 5] = IDX(to_layer, cur_x, max(py, change_pos));
                                }
                            } else if (py == cur_y && cur_x != px) {
                                if (possibility_choosed == 82) {
                                    graph::atomic_add_unit_demand_wire_segment(layer_output[node_id] - 1, min(px, cur_x), max(px, cur_x), py, py, stamp);
                                    int idd1 = atomicAdd(net_routes, 2);
                                    net_routes[idd1] = IDX(layer_output[node_id] - 1, min(px, cur_x), py);
                                    net_routes[idd1 + 1] = IDX(layer_output[node_id] - 1, max(px, cur_x), py);
                                } else {
                                    int from_layer = possibility_choosed / 9;
                                    int to_layer = possibility_choosed % 9;
                                    int change_pos = best_change[edge_id * 25 + compact_edge_idx(from_layer, to_layer)];
                                    graph::atomic_add_unit_demand_wire_segment(from_layer, min(cur_x, change_pos), max(cur_x, change_pos), cur_y, cur_y, stamp);
                                    graph::atomic_add_unit_demand_wire_segment(to_layer, min(px, change_pos), max(px, change_pos), cur_y, cur_y, stamp);
                                    int idd1 = atomicAdd(net_routes, 6);
                                    net_routes[idd1] = IDX(from_layer, min(cur_x, change_pos), cur_y);
                                    net_routes[idd1 + 1] = IDX(from_layer, max(cur_x, change_pos), cur_y);
                                    net_routes[idd1 + 2] = IDX(min(from_layer, to_layer), change_pos, cur_y);
                                    net_routes[idd1 + 3] = IDX(max(from_layer, to_layer), change_pos, cur_y);
                                    net_routes[idd1 + 4] = IDX(to_layer, min(px, change_pos), cur_y);
                                    net_routes[idd1 + 5] = IDX(to_layer, max(px, change_pos), cur_y);
                                }
                            }
                            break;
                        } else {
                            layer_output[node_id] = -1;
                        }
                    }
                }
                if (par_layer == -1) {
                    layer_output[node_id] = -1;
                    continue;
                }
                int child_index_verify = currentChildIDX[par_num_sum[node_id] + par_sequence] % 10;
                unsigned long long *par_best_path2 = best_path + child_num_sum[par_idx] * MAX_LAYER;
                unsigned long long path2 = par_best_path2[child_index_verify * MAX_LAYER + par_layer];
                unsigned long long child_idx2 = path2 / MAX_LAYER / 100;
                if (child_idx2 != node_id) {
                    layer_output[node_id] = -1;
                    continue;
                }
            }

            // Via layer transitions (identical to original)
            int num_child = child_num_sum[node_id + 1] - child_num_sum[node_id];
            int minl = l + 1;
            int maxl = (l + 1) == MAX_LAYER ? 1 : minl;
            minl = min(minl, layer_output[node_id]);
            maxl = max(maxl, layer_output[node_id]);
            if (num_child > 0) {
                for (int child_id = 0; child_id < num_child; child_id++) {
                    int layer_of_child = cur_best_path[child_id * MAX_LAYER + layer_output[node_id]] % MAX_LAYER;
                    minl = min(layer_of_child, minl);
                    maxl = max(layer_of_child, maxl);
                }
            }
            if (minl < maxl) {
                int idd1 = atomicAdd(net_routes, 2);
                net_routes[idd1] = IDX(minl - 1, cur_x, cur_y);
                net_routes[idd1 + 1] = IDX(maxl - 1, cur_x, cur_y);
            }
        }
        __syncthreads();
    }
}
#undef MAX_NET_DEPTH

void process_net(int thread_idx, vector<int> &nets2route, int thread_num, std::atomic<int>& currentNetId) {
    int is_show = false;
    while (true) {
        int netId = currentNetId.fetch_add(1);
        if (netId >= nets2route.size()) {
            break;
        }
        nets[nets2route[netId]].generate_detours_reconstruct(congestionView_cpu, congestionView_xsum_cpu, congestionView_ysum_cpu, false, is_show);
    }
}

void multithreaded_processing(vector<int> &nets2route) {
    std::vector<std::thread> threads;
    int max_threads = 8;
    threads.reserve(max_threads);
    std::atomic<int> currentNetId(0);
    for (int i = 0; i < max_threads; ++i) {
        threads.emplace_back(process_net, i, std::ref(nets2route), max_threads, std::ref(currentNetId));
    }
    for (auto& t : threads) {
        t.join();
    }
}

void Lshape_route_detour_wrap(vector<int> &nets2route) {
    // auto batches2 = generate_batches_rsmt_gpu(nets2route, 300000);
    double DAG_start_time = elapsed_time();
    if(nets2route.size()==0)
    {
        return;
    }
    sort(nets2route.begin(), nets2route.end(), [] (int l, int r) {
        return nets[l].hpwl > nets[r].hpwl;
    });
    congestionView_cpu = new bool[X * Y * sizeof(bool)];
    congestionView_xsum_cpu = new float[X * Y * sizeof(float)];
    congestionView_ysum_cpu = new float[X * Y * sizeof(float)];
    cudaMemcpy(congestionView_cpu, congestion, X * Y * sizeof(bool), cudaMemcpyDeviceToHost);
    cudaMemcpy(congestionView_xsum_cpu, congestion_xsum, X * Y * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(congestionView_ysum_cpu, congestion_ysum, X * Y * sizeof(float), cudaMemcpyDeviceToHost);
    if(LOG) printf("[%5.1f] Generating h,v segments Starts\n", elapsed_time());
    for(int i = 0; i < nets2route.size(); i++) {
        if(nets[nets2route[i]].rsmt.size()<1)
        {
            printf("???\n");
            nets[nets2route[i]].construct_rsmt();
        }
        int is_show = false;
    }
    // auto batches = generate_batches_rsmt_gpu(nets2route, 300000);
    multithreaded_processing(nets2route);
    if(LOG) printf("[%5.1f] Generating h,v segments Ends\n", elapsed_time());
    if(LOG) printf("[%5.1f] Generating batches Starts\n", elapsed_time());
    // auto batches_cmp_time = generate_batches_rsmt_gpu(nets2route, 300000);
    auto batches = generate_batches_rsmt_gpu(nets2route, 300000);
    if(LOG) printf("[%5.1f] Generating batches Ends\n", elapsed_time());
    int net_cnt_estimate=0;
    int node_num_max=0;
    int par_num_max=0;
    print_GPU_memory_usage();
    for(int ii=0; ii<batches.size(); ii++)
    {
        int tmp = 0;
        int tmp2 = 0;
        if(batches[ii].size() > net_cnt_estimate)
        {
            net_cnt_estimate = batches[ii].size();
        }
        for(int j=0; j<batches[ii].size(); j++)
        {
            auto &graph_x = nets[batches[ii][j]].rsmt;
            tmp+=nets[batches[ii][j]].node_index_cnt;
            tmp2+=nets[batches[ii][j]].par_num_sum_cpu[nets[batches[ii][j]].node_index_cnt];
        }
        if(tmp>node_num_max)
        {
            node_num_max =tmp;
        }
        if(tmp2>par_num_max)
        {
            par_num_max =tmp2;
        }
    }

    net_cnt_estimate += 5;
    node_cnt_estimate = node_num_max + 10;
    parent_cnt_estimate = par_num_max + 10;
    if(LOG) printf("[%5.1f] Lshape_route Starts\n", elapsed_time());
    cudaMalloc(&node_cnt_sum, net_cnt_estimate * sizeof(int));
    cudaMalloc(&nodes, node_cnt_estimate * sizeof(int));
    cudaMalloc(&net_depth, net_cnt_estimate * sizeof(int));
    cudaMalloc(&batch_depth, (batches.size()+1) * sizeof(int));
    cudaMalloc(&child_num_sum, node_cnt_estimate * sizeof(int));
    cudaMalloc(&par_num_sum, node_cnt_estimate * sizeof(int));
    cudaMalloc(&node_net_idx, node_cnt_estimate * sizeof(int));
    cudaMalloc(&node_net_idx2, node_cnt_estimate * sizeof(int));
    cudaMalloc(&node_depth, node_cnt_estimate * sizeof(int));
    cudaMalloc(&depth_node, node_cnt_estimate * sizeof(int));
    cudaMalloc(&depth_node_per_net, node_cnt_estimate * sizeof(int));
    cudaMalloc(&net_depth_start, (net_cnt_estimate + 1) * sizeof(int));
    cudaMalloc(&layer_range, node_cnt_estimate * sizeof(int));
    cudaMalloc(&costs, node_cnt_estimate* MAX_LAYER * sizeof(double));
    cudaMalloc(&locks, parent_cnt_estimate* MAX_LAYER * sizeof(int));
    cudaMemset(locks, 0, sizeof(int) * parent_cnt_estimate* MAX_LAYER);
    cudaMalloc(&layer_output, node_cnt_estimate * sizeof(int));
    cudaMalloc(&par_nodes, parent_cnt_estimate * sizeof(int));
    cudaMalloc(&cost_edges, parent_cnt_estimate * 25 * sizeof(double));
    cudaMalloc(&best_change, parent_cnt_estimate * 25 * sizeof(int));
    cudaMalloc(&best_path, parent_cnt_estimate*MAX_LAYER * sizeof(unsigned long long));
    cudaMalloc(&childCosts, parent_cnt_estimate*MAX_LAYER * sizeof(double));
    cudaMalloc(&childCosts_road, parent_cnt_estimate*MAX_LAYER * sizeof(int));
    cudaMalloc(&packed_information, parent_cnt_estimate*MAX_LAYER * sizeof(unsigned long long));
    cudaMalloc(&currentChildIDX, parent_cnt_estimate * sizeof(int));
    cudaMalloc(&overlap_flag, net_cnt_estimate * sizeof(int));
    ///////////////////////////////////  cpu arrays init starts  ////////////////////////////////////////
    node_cnt_sum_cpu = new int[net_cnt_estimate]();
    int reserve_node_num = node_cnt_estimate;
    node_depth_cpu = new int[reserve_node_num]();
    net_depth_cpu = new int[net_cnt_estimate]();
    nodes_cpu = new int[reserve_node_num]();
    node_net_idx_cpu = new int[reserve_node_num]();
    node_net_idx2_cpu = new int[reserve_node_num]();
    child_num_cpu = new int[reserve_node_num]();
    child_num_sum_cpu = new int[reserve_node_num]();
    par_num_cpu = new int[reserve_node_num]();
    par_num_sum_cpu = new int[reserve_node_num]();
    par_nodes_cpu = new int[parent_cnt_estimate]();
    currentChildIDX_cpu = new int[parent_cnt_estimate]();
    depth_node_per_net_cpu = new int[reserve_node_num]();
    net_depth_start_cpu = new int[net_cnt_estimate + 1]();
    ///////////////////////////////////  cpu arrays init ends  ////////////////////////////////////////
    // for(int ii = 0; ii < batches.size(); ii++)
    g_t_commit_demand = g_t_update_wv = g_t_presum = g_t_precompute = g_t_persistent = g_t_presum_general = g_t_commit_edge = g_t_cpu_preprocess = g_t_cpu_step3 = g_t_cpu_step4 = 0;
    time_mark_overlap = 0;
    for(int ii = batches.size()-1; ii >=0; ii--)
    {
        Lshape_route_detour(batches[ii]);
    }
    fprintf(stderr, "  [Phase2 breakdown] cpu_preprocess=%.4fs(copy=%.4fs prefix=%.4fs) commit_demand=%.4fs update_wcost_vcost=%.4fs presum=%.4fs precompute_edge=%.4fs persistent=%.4fs presum_general=%.4fs commit_edge=%.4fs\n",
        g_t_cpu_preprocess, g_t_cpu_step3, g_t_cpu_step4,
        g_t_commit_demand, g_t_update_wv, g_t_presum, g_t_precompute, g_t_persistent, g_t_presum_general, g_t_commit_edge);
    printf("time_mark_overlap = %.4fs\n", time_mark_overlap);
    

    cudaFree(node_cnt_sum);
    cudaFree(par_nodes);
    cudaFree(nodes);
    cudaFree(from);
    cudaFree(layer_range);
    cudaFree(in_degree);
    cudaFree(currentChildIDX);
    cudaFree(par_num_sum);
    cudaFree(locks);
    cudaFree(layer_output);
    cudaFree(overlap_flag);
    cudaFree(fixed_layers);
    cudaFree(node_net_idx);
    cudaFree(node_net_idx2);
    cudaFree(lock_gpu);
    cudaFree(node_depth);
    cudaFree(net_depth);
    cudaFree(batch_depth);
    cudaFree(depth_node);
    cudaFree(depth_node_per_net);
    cudaFree(net_depth_start);
    cudaFree(childCosts);
    cudaFree(childCosts_road);
    cudaFree(packed_information);
    cudaFree(best_path);
    delete[] congestionView_cpu;
    delete[] node_cnt_sum_cpu;
    delete[] node_depth_cpu;
    delete[] net_depth_cpu;
    delete[] depth_node_per_net_cpu;
    delete[] net_depth_start_cpu;
    delete[] nodes_cpu;
    delete[] node_net_idx_cpu;
    delete[] node_net_idx2_cpu;
    delete[] child_num_cpu;
    delete[] child_num_sum_cpu;
    delete[] par_num_cpu;
    delete[] par_num_sum_cpu;
    delete[] par_nodes_cpu;
    delete[] currentChildIDX_cpu;
    if(LOG) printf("[%5.1f] Lshape_route Ends\n", elapsed_time());
    DAG_time = elapsed_time() - DAG_start_time;
}


void Lshape_route_detour(vector<int> &nets2route) {
    vector<vector<int>> batches;
    batches.push_back(nets2route);
    vector<int> batch_cnt_sum(batches.size() + 1, 0);
    for(int i = 0; i < batches.size(); i++) {
        batch_cnt_sum[i + 1] = batch_cnt_sum[i] + batches[i].size();
        for(int j = 0; j < batches[i].size(); j++)
        {
            int net_id = batch_cnt_sum[i] + j;
            nets2route[net_id] = batches[i][j];
        }
    }
    int net_cnt = nets2route.size();
    int node_cnt = 0;
    int par_cnt = 0;
    for(auto net_id : nets2route)
    {
        node_cnt += nets[net_id].node_index_cnt;
        par_cnt += nets[net_id].par_num_sum_cpu[nets[net_id].node_index_cnt];
    }
    memset(node_cnt_sum_cpu, 0, (net_cnt + 1) * sizeof(int));
    int batch_reserve_node = node_cnt + 10;
    int reserve_node_num = min(node_cnt_estimate, batch_reserve_node);//to be optimized
    int reserve_par_num = min(parent_cnt_estimate, par_cnt+10);
    memset(net_depth_cpu, 0, net_cnt * sizeof(int));
    memset(child_num_sum_cpu, 0, reserve_node_num * sizeof(int));
    memset(par_num_cpu, 0, reserve_node_num * sizeof(int));
    memset(par_num_sum_cpu, 0, reserve_node_num * sizeof(int));
    ////////////////////////////////////////////// cpu array memset ends //////////////////////////////////////////////////
    double t_cpu_start = elapsed_time();

    // Step 1: pre-compute node_cnt_sum_cpu as global prefix sum (serial, O(N_nets))
    for(int b_id=0; b_id<batches.size(); b_id++)
    for(int j=0; j<batches[b_id].size(); j++){
        int id = batch_cnt_sum[b_id] + j;
        node_cnt_sum_cpu[id+1] = nets[batches[b_id][j]].node_index_cnt;
    }
    for(int id = 1; id <= net_cnt; id++)
        node_cnt_sum_cpu[id] += node_cnt_sum_cpu[id-1];
    node_cnt_sum_cpu[0] = 0;

    // Step 2: pre-compute per-net parent offset (global index into par_nodes/currentChildIDX)
    int *par_offset_per_net = new int[net_cnt + 1]();
    for(int b_id=0; b_id<batches.size(); b_id++)
    for(int j=0; j<batches[b_id].size(); j++){
        int id = batch_cnt_sum[b_id] + j;
        int net_idx = batches[b_id][j];
        par_offset_per_net[id+1] = par_offset_per_net[id] + nets[net_idx].par_num_sum_cpu[nets[net_idx].node_index_cnt];
    }

    // Step 3: parallel copy of per-net data into flat CPU arrays
    // Each net writes to a disjoint flat-array region -> no data races between threads.
    // batches always has size 1 (single batch), so we parallelize over nets directly.
    double t_step3 = elapsed_time();
    #pragma omp parallel for schedule(static) num_threads(8)
    for(int j=0; j<batches[0].size(); j++){
        int net_idx = batches[0][j];
        int id = batch_cnt_sum[0] + j;
        int net_num_nodes = nets[net_idx].node_index_cnt;
        int node_start = node_cnt_sum_cpu[id];

        memcpy(nodes_cpu + node_start, nets[net_idx].nodes_cpu.data(), net_num_nodes * sizeof(int));
        memcpy(child_num_cpu + node_start, nets[net_idx].child_num_cpu.data(), net_num_nodes * sizeof(int));
        memcpy(node_depth_cpu + node_start, nets[net_idx].node_depth_cpu.data(), net_num_nodes * sizeof(int));
        memcpy(par_num_cpu + node_start, nets[net_idx].par_num_cpu.data(), net_num_nodes * sizeof(int));

        for(int n_i = 0; n_i < net_num_nodes; n_i++){
            int node_id = node_start + n_i;
            node_net_idx_cpu[node_id] = net_idx;
            node_net_idx2_cpu[node_id] = id;
            int d = node_depth_cpu[node_id];
            if(d > net_depth_cpu[id]) net_depth_cpu[id] = d;
        }

        int par_total = nets[net_idx].par_num_sum_cpu[net_num_nodes];
        int par_off = par_offset_per_net[id];
        int p = 0;
        for(int n_i = 0; n_i < net_num_nodes; n_i++){
            int node_id = node_start + n_i;
            for(int n_pid = 0; n_pid < par_num_cpu[node_id]; n_pid++){
                par_nodes_cpu[par_off + p] = nets[net_idx].par_nodes_cpu[p] + node_start;
                currentChildIDX_cpu[par_off + p] = nets[net_idx].currentChildIDX_cpu[p] + node_id * 10;
                p++;
            }
        }
    }
    delete[] par_offset_per_net;
    g_t_cpu_step3 += elapsed_time() - t_step3;

    // Step 4: compute par_num_sum_cpu and child_num_sum_cpu as global prefix sums.
    double t_step4 = elapsed_time();
    int node_total = node_cnt_sum_cpu[net_cnt];
    par_num_sum_cpu[0] = 0;
    child_num_sum_cpu[0] = 0;
    for(int node_id = 0; node_id < node_total; node_id++){
        par_num_sum_cpu[node_id + 1] = par_num_sum_cpu[node_id] + par_num_cpu[node_id];
        child_num_sum_cpu[node_id + 1] = child_num_sum_cpu[node_id] + child_num_cpu[node_id];
    }

    g_t_cpu_step4 += elapsed_time() - t_step4;

    // Per-net depth sort for persistent kernel (one block per net)
    net_depth_start_cpu[0] = 0;
    for(int id = 0; id < net_cnt; id++) {
        net_depth_start_cpu[id + 1] = net_depth_start_cpu[id]
            + node_cnt_sum_cpu[id + 1] - node_cnt_sum_cpu[id];
    }
    #pragma omp parallel for schedule(static) num_threads(8)
    for(int id = 0; id < net_cnt; id++) {
        int node_start = node_cnt_sum_cpu[id];
        int net_nodes = node_cnt_sum_cpu[id + 1] - node_start;
        int max_d = net_depth_cpu[id];
        if (net_nodes == 0) continue;
        int hist[MAX_DEPTH] = {0};
        for(int ni = 0; ni < net_nodes; ni++) {
            int node_i = node_start + ni;
            hist[node_depth_cpu[node_i]]++;
        }
        int offset = net_depth_start_cpu[id];
        for(int d = 0; d <= max_d; d++) {
            int c = hist[d];
            hist[d] = offset;
            offset += c;
        }
        for(int ni = 0; ni < net_nodes; ni++) {
            int node_i = node_start + ni;
            depth_node_per_net_cpu[hist[node_depth_cpu[node_i]]++] = node_i;
        }
    }

    g_t_cpu_preprocess += elapsed_time() - t_cpu_start;
    cudaMemcpy(net_ids, nets2route.data(), net_cnt * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(layer_output, 0xFF, reserve_node_num * sizeof(int));
    cudaMemcpy(node_cnt_sum, node_cnt_sum_cpu, (net_cnt + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(nodes, nodes_cpu, node_cnt_sum_cpu[net_cnt] * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(net_depth, net_depth_cpu, net_cnt * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(child_num_sum, child_num_sum_cpu, (node_cnt_sum_cpu[net_cnt]+1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(par_num_sum, par_num_sum_cpu, (node_total+1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(node_net_idx, node_net_idx_cpu, node_total * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(node_depth, node_depth_cpu, node_total * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(depth_node_per_net, depth_node_per_net_cpu, node_total * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(net_depth_start, net_depth_start_cpu, (net_cnt + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(par_nodes, par_nodes_cpu, par_num_sum_cpu[node_total] * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(currentChildIDX, currentChildIDX_cpu, par_num_sum_cpu[node_total] * sizeof(int), cudaMemcpyHostToDevice);
    // int sequence_end;
    {
        cudaDeviceSynchronize();
        auto t = cudaGetLastError();
        if (t != cudaSuccess) {
            fprintf(stderr, "cudaMemcpy Error: %s\n", cudaGetErrorString(t));
            exit(EXIT_FAILURE);
        }
    }
    for(int i = 0; i < batches.size(); i++) {
        int total_node_num = batch_cnt_sum[i+1] - batch_cnt_sum[i];
        int net_offset = batch_cnt_sum[i];
        int next_net_offset = batch_cnt_sum[i+1];
        int batch_size = batches[i].size();

        // allocate pass_net_map GPU array for this batch
        int *pass_net_map_gpu;
        cudaMalloc(&pass_net_map_gpu, batch_size * sizeof(int));
        int *pass_net_map_cpu = new int[batch_size];

        // pass 0 nets = all batch nets
        vector<int> pass_nets = batches[i];

        // pre-build identity map for pass 0
        for(int j = 0; j < batch_size; j++)
            pass_net_map_cpu[j] = net_offset + j;

        for(int pass = 0; pass < 1; pass++) {
            // update pass_net_map for current pass (subset)
            if(pass > 0) {
                auto &all_nets = batches[i];
                for(int j = 0; j < (int)pass_nets.size(); j++) {
                    int net_id = pass_nets[j];
                    // find its position in all_nets
                    int pos = -1;
                    for(int k = 0; k < (int)all_nets.size(); k++) {
                        if(all_nets[k] == net_id) { pos = k; break; }
                    }
                    pass_net_map_cpu[j] = net_offset + pos;
                }
            }

            cudaMemcpy(pass_net_map_gpu, pass_net_map_cpu, pass_nets.size() * sizeof(int), cudaMemcpyHostToDevice);

            int need_wd_clear = (pass == 0) ? 0 : -1;

            // Section A: clear wire/via demand for current pass nets
            double ta = elapsed_time();
            graph::commit_wire_demand<<<BLOCK_NUM(pass_nets.size()), THREAD_NUM>>> (pass_nets.size(), 0, ++global_timestamp, -1, need_wd_clear, pass_net_map_gpu);
            graph::commit_via_demand<<<BLOCK_NUM(pass_nets.size()), THREAD_NUM>>> (pass_nets.size(), 0, global_timestamp, -1, need_wd_clear, pass_net_map_gpu);
            cudaDeviceSynchronize();
            {
                cudaDeviceSynchronize();
                auto t = cudaGetLastError();
                if (t != cudaSuccess) {
                    fprintf(stderr, "commit_via_demand CUDA Error: %s\n", cudaGetErrorString(t));
                    fprintf(stderr, "pass %d\n", pass);
                    exit(EXIT_FAILURE);
                }
            }
            cudaMemset(pre_demand, 0, sizeof(int) * L * X * Y);  // clear negative via residues to avoid corrupting wire prefix sum
            g_t_commit_demand += elapsed_time() - ta;

            // Section B: update wire + via costs on full grid
            double tb = elapsed_time();
            global_timestamp++;
            graph::update_cost();
            {
                cudaDeviceSynchronize();
                auto t = cudaGetLastError();
                if (t != cudaSuccess) {
                    fprintf(stderr, "update_cost CUDA Error: %s\n", cudaGetErrorString(t));
                    fprintf(stderr, "pass %d\n", pass);
                    exit(EXIT_FAILURE);
                }
            }
            g_t_update_wv += elapsed_time() - tb;
            double t1 = elapsed_time();
            graph::compute_presum<<<all_track_cnt, THREAD_NUM, sizeof(double) * XY>>> ();
            {
                cudaDeviceSynchronize();
                auto t = cudaGetLastError();
                if (t != cudaSuccess) {
                    fprintf(stderr, "compute_presum Error: %s\n", cudaGetErrorString(t));
                    exit(EXIT_FAILURE);
                }
            }
            g_t_presum += elapsed_time() - t1;

            double t2 = elapsed_time();
            precompute_cost_edge_flat<<<BLOCK_NUM(par_num_sum_cpu[node_total] * 32), THREAD_NUM>>>(par_num_sum_cpu[node_total]);
            {
                cudaDeviceSynchronize();
                auto t = cudaGetLastError();
                if (t != cudaSuccess) {
                    fprintf(stderr, "precompute_cost_edge Error: %s\n", cudaGetErrorString(t));
                    exit(EXIT_FAILURE);
                }
            }
            g_t_precompute += elapsed_time() - t2;

            // Re-init DP arrays for each pass (costs/packed_information carry stale values from prior passes)
            init_costs<<<node_total, 10>>>(node_total*MAX_LAYER);
            init_min_child_costs<<<(child_num_sum_cpu[node_total]+1) * MAX_LAYER, 1>>>((child_num_sum_cpu[node_total]+1) * MAX_LAYER);
            init_road<<<(child_num_sum_cpu[node_total]+1) * MAX_LAYER, 1>>>((child_num_sum_cpu[node_total]+1) * MAX_LAYER);

            // Persistent kernel: one block per net, DP + TR in single launch
            double t3 = elapsed_time();
            Lshape_route_net_persistent_cuda<<<pass_nets.size(), 128>>>(0, pass_nets.size(), global_timestamp, pass_net_map_gpu);
            {
                cudaDeviceSynchronize();
                auto t = cudaGetLastError();
                if(t != cudaSuccess) {
                    fprintf(stderr, "Lshape persistent CUDA error: %s\n", cudaGetErrorString(t));
                    exit(EXIT_FAILURE);
                }
            }
            g_t_persistent += elapsed_time() - t3;

            // Section F1: prefix-sum on pre_demand (grid-level)
            double tf1 = elapsed_time();
            graph::compute_presum_general_directed<<<all_track_cnt, THREAD_NUM, sizeof(int) * XY>>> (pre_demand);
            cudaDeviceSynchronize();
            g_t_presum_general += elapsed_time() - tf1;

            // Section F2: commit_all_edge + cudaMemset(pre_demand) + commit_via_demand
            double tf2 = elapsed_time();
            graph::commit_all_edge<<<BLOCK_NUM(L * X * Y), THREAD_NUM>>> (global_timestamp);
            cudaMemset(pre_demand, 0, sizeof(int) * L * X * Y);
            graph::commit_via_demand<<<BLOCK_NUM(pass_nets.size()), THREAD_NUM>>> (pass_nets.size(), 0, global_timestamp, 1, -1, pass_net_map_gpu);
            cudaDeviceSynchronize();
            g_t_commit_edge += elapsed_time() - tf2;

            // Section G: overlap detection
            total_net_ripup = 0;
            double tf3 = elapsed_time();
            cudaMemset(overlap_check, 0, L * X * Y * sizeof(int));
            cudaMemset(overlap_flag, 0, pass_nets.size() * sizeof(int));

            graph::mark_occupy<<<BLOCK_NUM(pass_nets.size()), THREAD_NUM>>> (pass_nets.size(), 0, global_timestamp, -1, -1, pass_net_map_gpu);
            cudaDeviceSynchronize();
            graph::mark_overlap<<<BLOCK_NUM(pass_nets.size()), THREAD_NUM>>> (pass_nets.size(), 0, global_timestamp, -1, -1, pass_net_map_gpu, overlap_flag);
            cudaDeviceSynchronize();
            time_mark_overlap += elapsed_time() - tf3;

            // Section H: collect overlapped nets for next pass
            vector<int> overlap_flags_cpu(pass_nets.size());
            cudaMemcpy(overlap_flags_cpu.data(), overlap_flag, pass_nets.size() * sizeof(int), cudaMemcpyDeviceToHost);
            vector<int> next_pass_nets;
            for(int j = 0; j < (int)pass_nets.size(); j++) {
                if(overlap_flags_cpu[j])
                    next_pass_nets.push_back(pass_nets[j]);
            }

            printf("  pass %d: overlap %d / %zu (%.3f)\n", pass, total_net_ripup, pass_nets.size(),
                   float(total_net_ripup) / float(pass_nets.size()));
            fflush(stdout);

            if(next_pass_nets.empty()) break;
            pass_nets = std::move(next_pass_nets);
        }

        cudaFree(pass_net_map_gpu);
        delete[] pass_net_map_cpu;
    }
}

}