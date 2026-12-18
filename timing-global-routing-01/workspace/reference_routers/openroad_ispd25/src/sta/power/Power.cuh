#pragma once
#include <vector>

namespace sta {

class GPUPowerAnalysis {
public:
    GPUPowerAnalysis(int device_id_);
    ~GPUPowerAnalysis();
    void initializeGPU(std::vector<int>& h_pin_id2from_pin_id,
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
                       int device_id_);
    void computeStackSize();
    void ensureActivities();
    void ensureActivitiesCudaGraph();
    void ensureActivitiesCudaGraphNoCondition();
    void copyToCpu();

public:
    int device_id = 0;
    int numPins = 0;
    int numSeqPins = 0;
    int numRegs = 0;
    int numLevels = 0;

    std::vector<int> level_pin_ids_range_cpu;

    int* pin_id2from_pin_id;
    int* isInputPin;
    int* pinIsLoad;
    int* pinIsDriver;
    int* pin_id2reg_id;
    int* pinLevel;
    int* pinIsClock;
    int* pinIsConstant;
    float* pinClockDuty;
    int* pin_adjs;
    int* pin_adjs_range;
    int* reg_adjs;
    int* reg_adjs_range;
    int* seq_pins_isreg;
    int* seq_pin_id2reg_id;
    float* pin_activities;
    float* pin_duties;
    int* pin_origin;

    int* pin_id2power_pin_id;
    int* power_pin_id2pin_id;
    int* seqpin_id2power_pin_id;
    int* power_pin_id2seqpin_id;
    int* power_pin_id2power_inst_id;
    int* inst_id2cell_id;
    int* power_pin_ids_range;
    int* port_ids_range;

    int* cellId2expr_ranges;
    int* expr_func;
    int* expr_func_id;
    int* expr_func_ranges;
    int* portHasExpr;
    int* cellId2seqExpr_ranges;
    int* seqExpr_func;
    int* seqExpr_func_id;
    int* seqExpr_func_ranges;
    int* portHasSeqExpr;

    int* level_pin_ids;
    int* level_pin_ids_range;
    int* pin_id2level_vec_id;

    int* this_changed_levelized;
    int* next_changed_levelized;
    float* stack_activities;
    float* stack_duties;
    int* stack_origin;

    int* reg_changed;
    int* pin_changed;

    int* pin_func_range;
    int* pin_func_idx;

    std::vector<float> pin_activities_cpu;
    std::vector<float> pin_duties_cpu;
    std::vector<int> pin_origin_cpu;
    std::vector<int> pin_changed_cpu;
};

class GPUPowerAnalysisV2 {
public:
    GPUPowerAnalysisV2() {}
    // ~GPUPowerAnalysisV2();
    void initializeGPU(std::vector<int>& h_inst_id2cell_id,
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
                       std::vector<int>& h_hasCellLeaks);
    void ComputeAllPower();

public:
    int* inst_id2cell_id;
    int* port_ids;
    int* port_ids_range;
    int* power_pin_ids_range;
    int* isAnyOutputs;
    int* isAnyInputs;
    float* portVolts;
    float* pin_load_cap;
    float* pin_clked_activity;
    float* pin_rise_slew;
    float* pin_fall_slew;
    int* pin_is_constant;
    int* pin_is_clock;
    int* pin_in_activity_map;
    int* pin_in_seq_activity_map;
    float* pin_activities;
    float* pin_duties;
    int* pin_origins;
    float* pin_clock_duty;
    int numInsts;
    int numPins;
    int numCells;
    int device_id;

    int* inPwrId2cellId;
    int* inPwrId2portId;
    int* inPwrType;
    int* cell2inPwr_range;
    int* inPwr_ranges;
    float* inScaleFactors;
    int* inOrders;
    int* inRisefalls;
    int* inPwr_axis_types;
    int* inPwr_axis_lens;
    float* inPwr_axis_vals;
    float* inPwr_table_vals;
    int* inPwr_axis_val_ranges;
    int* inPwr_table_val_ranges;
    int* inPwr_func;
    int* inPwr_func_id;
    int* inPwr_func_diff_duty;
    int* inPwr_func_ranges;

    int* outPwrId2cellId;
    int* outPwrId2portId;
    int* outPwrType;
    int* cell2outPwr_range;
    int* outPwr_ranges;
    float* outScaleFactors;
    int* outOrders;
    int* outRisefalls;
    int* outPwr_axis_types;
    int* outPwr_axis_lens;
    float* outPwr_axis_vals;
    float* outPwr_table_vals;
    int* outPwr_axis_val_ranges;
    int* outPwr_table_val_ranges;
    int* outPwrLinkPortId;
    int* outPwrRelatedPGPinId;
    int* outPwrHasRelatedPort;
    int* outPwr_func;
    int* outPwr_func_id;
    int* outPwr_func_diff_duty;
    int* outPwr_func_ranges;
    int numPgPins;

    int* cell2leakPwr_range;
    int* leakPwrId2cellId;
    float* leakPwr_value;
    int* leakPwr_found;
    int* leakPwr_ranges;
    int* leakPwr_func;
    int* leakPwr_func_id;
    int* leakPwr_func_ranges;
    float* cellLeaks;
    int* hasCellLeaks;

    // CPU results
    std::vector<float> instInPwrValue_cpu;
    std::vector<float> instOutPwrValue_cpu;
    std::vector<float> instLeakPwrValue_cpu;
    std::vector<float> instSwitchPwrValue_cpu;
    std::vector<float> instInternalPwrValue_cpu;
    std::vector<float> instTotalPwrValue_cpu;
};

}  // namespace sta