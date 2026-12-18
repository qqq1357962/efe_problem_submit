
#include <stdio.h>

#include <algorithm>  // max
#include <chrono>
#include <cmath>  // abs
#include <iomanip>
#include <iostream>
#include <queue>
#include <thread>

#include "Bfs.hh"
#include "ClkNetwork.hh"
#include "Clock.hh"
#include "ConcreteNetwork.hh"
#include "Corner.hh"
#include "DcalcAnalysisPt.hh"
#include "Debug.hh"
#include "EnumNameMap.hh"
#include "FuncExpr.hh"
#include "Graph.hh"
#include "GraphDelayCalc.hh"
#include "Hash.hh"
#include "InternalPower.hh"
#include "LeakagePower.hh"
#include "Liberty.hh"
#include "MinMax.hh"
#include "Network.hh"
#include "PathVertex.hh"
#include "PortDirection.hh"
#include "Power.cuh"
#include "Power.hh"
#include "Sdc.hh"
#include "Search.hh"
#include "Sequential.hh"
#include "TimingArc.hh"
#include "TimingRole.hh"
#include "Transition.hh"
#include "Units.hh"
#include "search/Levelize.hh"
#include "search/Sim.hh"

namespace sta {

#define DEVICE_ID 1

// -------------------------------------------
class MyActivitySrchPred : public SearchPredNonLatch2 {
public:
    explicit MyActivitySrchPred(const StaState *sta);
    virtual bool searchThru(Edge *edge);
};

MyActivitySrchPred::MyActivitySrchPred(const StaState *sta) : SearchPredNonLatch2(sta) {}

bool MyActivitySrchPred::searchThru(Edge *edge) {
    TimingRole *role = edge->role();
    return SearchPredNonLatch2::searchThru(edge) && role != TimingRole::regClkToQ();
}

// -------------------------------------------

int Power::encodeOrigin(PwrActivityOrigin input) {
    switch (input) {
        case PwrActivityOrigin::unknown:
            return 0;
            break;
        case PwrActivityOrigin::propagated:
            return 1;
            break;
        case PwrActivityOrigin::constant:
            return 2;
            break;
        case PwrActivityOrigin::clock:
            return 3;
            break;
        case PwrActivityOrigin::input:
            return 4;
            break;
        case PwrActivityOrigin::user:
            return 5;
            break;
        case PwrActivityOrigin::global:
            return 6;
            break;
        case PwrActivityOrigin::vcd:
            return 7;
            break;
        case PwrActivityOrigin::defaulted:
            return 8;
            break;
        default:
            return 0;
            break;
    }
}

PwrActivityOrigin Power::decodeOrigin(int input) {
    switch (input) {
        case 0:
            return PwrActivityOrigin::unknown;
            break;
        case 1:
            return PwrActivityOrigin::propagated;
            break;
        case 2:
            return PwrActivityOrigin::constant;
            break;
        case 3:
            return PwrActivityOrigin::clock;
            break;
        case 4:
            return PwrActivityOrigin::input;
            break;
        case 5:
            return PwrActivityOrigin::user;
            break;
        case 6:
            return PwrActivityOrigin::global;
            break;
        case 7:
            return PwrActivityOrigin::vcd;
            break;
        case 8:
            return PwrActivityOrigin::defaulted;
            break;
        default:
            return PwrActivityOrigin::unknown;
            break;
    }
}

void Power::CudaPrepare() { GPUPowerAnalysis gpuPA(DEVICE_ID); }
void Power::myCommonPrepare2() {
    auto beg_t = std::chrono::high_resolution_clock::now();
    auto duration = [&]() -> double {
        auto end_t = std::chrono::high_resolution_clock::now();
        double t = std::chrono::duration<double>(end_t - beg_t).count();
        beg_t = std::chrono::high_resolution_clock::now();
        return t;
    };

    int numVertices = graph_->vertices()->size();
    // Vertex in OpenSTA
    // std::vector<Vertex *> vertecies;
    vertecies.reserve(numVertices);
    {
        VertexIterator vertex_iter(graph_);
        while (vertex_iter.hasNext()) {
            Vertex *vertex = vertex_iter.next();
            vertecies.emplace_back(vertex);
        }
    }
    numVertices = vertecies.size();

    int numPins = numVertices;
    // Basic Pin Indexing
    pins.resize(numPins);
    // std::unordered_map<Pin *, int> pin2pin_id;
    // pin2pin_id.reserve(numPins);

    // Important Pin Attr
    pin_id2from_pin_id.resize(numPins, -1);
    pinIsLoad.resize(numPins, 0);
    pinIsDriver.resize(numPins, 0);

    // Basic Reg Indexing
    // std::vector<Instance *> regs;
    regs.reserve(numVertices);

    // --------- find all regs ---------
    for (unsigned vid = 0; vid < vertecies.size(); vid++) {
        Vertex *vertex = vertecies[vid];
        Pin *pin = vertex->pin();
        Instance *inst = network_->instance(pin);
        LibertyCell *cell = network_->libertyCell(inst);
        if (cell && cell->hasSequentials()) {
            regs.emplace_back(inst);
        }
    }
    std::set<Instance *> regs_set(regs.begin(), regs.end());
    regs.clear();
    regs.resize(regs_set.size());
    std::copy(regs_set.begin(), regs_set.end(), regs.begin());
    for (unsigned reg_id = 0; reg_id < regs.size(); reg_id++) {
        Instance *reg = regs[reg_id];
        ConcreteInstance *creg = reinterpret_cast<ConcreteInstance *>(reg);
        creg->myRegId = reg_id;
    }

    // --------- find all pins ---------
    for (unsigned pid = 0; pid < vertecies.size(); pid++) {
        Vertex *vertex = vertecies[pid];
        Pin *pin = vertex->pin();
        pins[pid] = pin;
        // FIXME: different vertecies may refer to the same pin in leon2...
        // if (pin2pin_id.find(pin) == pin2pin_id.end()) {
        //     pin2pin_id[pin] = pid;
        // } else {
        //     std::cout << "Warning: more than one vertex refer to the same pin " << pid << std::endl;
        // }
        // pin2pin_id[pin] = pid;
        ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
        cpin->myPinId = pid;
        cpin->myPinIdToVertexId = pid;
        vertex->myVertexToPinId = pid;
    }
    printf("- Finish Finding Pin and Regs. Runtime: %.4fs\n", duration());

    // --------- Get Pin Attr. ---------
    for (unsigned pid = 0; pid < pins.size(); pid++) {
        Pin *pin = pins[pid];
        if (network_->isLoad(pin)) {
            Vertex *vertex = graph_->pinLoadVertex(pin);
            VertexInEdgeIterator edge_iter(vertex, graph_);
            if (edge_iter.hasNext()) {
                Edge *edge = edge_iter.next();
                if (edge->isWire()) {
                    Vertex *from_vertex = edge->from(graph_);
                    Pin *from_pin = from_vertex->pin();

                    pinIsLoad[pid] = 1;
                    int from_pin_id = reinterpret_cast<ConcretePin *>(from_pin)->myPinId;
                    pin_id2from_pin_id[pid] = from_pin_id;
                }
            }
        }
        if (network_->isDriver(pin)) {
            LibertyPort *port = network_->libertyPort(pin);
            if (port) {
                FuncExpr *func = port->function();
                // printf("flag6 pin %s, pid %d, func %s\n", network_->pathName(pin), pid, func->asString());
                // fflush(stdout);
                if (func) {
                    pinIsDriver[pid] = 1;
                }
            }
        }
    }
    if (debug) {
        int numLoad = 0;
        int numDriver = 0;
        for (int i : pinIsLoad) {
            if (i != 0) numLoad++;
        }
        for (int i : pinIsDriver) {
            if (i != 0) numDriver++;
        }
        std::cout << "#LoadPins: " << numLoad << " #DriverPin: " << numDriver << std::endl;
    }
    printf("- Finish Getting Pin Attrs. Runtime: %.4fs\n", duration());

    // --------- Find All Pins' Adjacencies ---------
    // Pin Adjacencies
    // std::vector<int> pin_adjs;
    pin_adjs.reserve(numPins * 2);
    pin_adjs_range.resize(numPins + 1, -1);
    pin_adjs_range[0] = 0;

    // for bfs.visit adjacencies
    MyActivitySrchPred activity_srch_pred(this);
    for (unsigned pid = 0; pid < vertecies.size(); pid++) {
        Vertex *vertex = vertecies[pid];
        // Pin *from_pin = vertex->pin();
        std::set<int> adj_set;
        if (activity_srch_pred.searchFrom(vertex)) {
            VertexOutEdgeIterator edge_iter(vertex, graph_);
            while (edge_iter.hasNext()) {
                Edge *edge = edge_iter.next();
                Vertex *to_vertex = edge->to(graph_);
                if (to_vertex->level() <= levelize_->maxLevel() && activity_srch_pred.searchThru(edge) &&
                    activity_srch_pred.searchTo(to_vertex)) {
                    int to_pid = to_vertex->myVertexToPinId;
                    adj_set.insert(to_pid);
                }
            }
        }
        // from pid to to_pid, use range table
        for (int to_pid : adj_set) {
            pin_adjs.emplace_back(to_pid);
        }
        pin_adjs_range[pid + 1] = pin_adjs_range[pid] + adj_set.size();
    }
    pin_adjs.reserve(pin_adjs.size());
    // std::cout << "Pin Range table size " << pin_adjs.size() << std::endl;

    printf("- Finish Finding Pin Adjacency. Runtime: %.4fs\n", duration());
    printf("- Finish All common prepare.\n");
}

void Power::ensureActivitiesGPU() {
    GPUPowerAnalysis gpuPA(DEVICE_ID);
    auto beg_t = std::chrono::high_resolution_clock::now();
    auto beg_t2 = std::chrono::high_resolution_clock::now();
    auto duration = [&]() -> double {
        auto end_t = std::chrono::high_resolution_clock::now();
        double t = std::chrono::duration<double>(end_t - beg_t).count();
        beg_t = std::chrono::high_resolution_clock::now();
        return t;
    };
    auto duration2 = [&]() -> double {
        auto end_t = std::chrono::high_resolution_clock::now();
        double t = std::chrono::duration<double>(end_t - beg_t2).count();
        beg_t2 = std::chrono::high_resolution_clock::now();
        return t;
    };

    int numPins = vertecies.size();

    // --------- Find the Pin Related to Regs (for reg state passing) ---------
    // for seedRegOutputActivities vertecies
    reg_adjs.reserve(regs.size());
    reg_adjs_range.resize(regs.size() + 1, -1);
    reg_adjs_range[0] = 0;

    std::vector<int> seq_pins_isreg;
    seq_pins_isreg.reserve(regs.size() * 2);
    std::vector<int> seq_pin_id2reg_id;
    seq_pin_id2reg_id.reserve(regs.size() * 2);
    std::vector<Instance *> seqpin_inst;
    seqpin_inst.reserve(regs.size() * 2);
    std::vector<LibertyPort *> seqpin_port;
    seqpin_port.reserve(regs.size() * 2);
    {
        int prev_seq_pin_id_range = 0;
        int this_seq_pin_id_range = 0;
        for (unsigned reg_id = 0; reg_id < regs.size(); reg_id++) {
            Instance *reg = regs[reg_id];
            ConcreteInstance *creg = reinterpret_cast<ConcreteInstance *>(reg);
            LibertyCell *cell = network_->libertyCell(reg);
            std::set<int> related_pin_set;
            int tmp = 0;
            prev_seq_pin_id_range = this_seq_pin_id_range;
            for (Sequential *seq : cell->sequentials()) {
                if (tmp++ == 1) {
                    printf("Error: reg have more than one seqs.\n");
                    exit(0);
                }
                InstancePinIterator *pin_iter = network_->pinIterator(reg);
                while (pin_iter->hasNext()) {
                    Pin *pin = pin_iter->next();
                    LibertyPort *port = network_->libertyPort(pin);
                    if (port) {
                        FuncExpr *func = port->function();
                        Vertex *vertex = graph_->pinDrvrVertex(pin);
                        if (vertex && func && (func->port() == seq->output() || func->port() == seq->outputInv())) {
                            // bfs.enqueue(vertex);
                            // TODO: here
                            int related_pid = reinterpret_cast<ConcretePin *>(pin)->myPinId;
                            related_pin_set.insert(related_pid);
                        }
                    }
                }
                if (seq->output()->mySeqPortId == -1) {
                    seq->output()->mySeqPortId = 0;
                }
                if (seq->outputInv()->mySeqPortId == -1) {
                    seq->outputInv()->mySeqPortId = 1;
                }
                if (debug) {
                    if (seq->output()->mySeqPortId != 0) {
                        printf("Error in seq Q id\n");
                    }
                    if (seq->outputInv()->mySeqPortId != 1) {
                        printf("Error in seq QN id\n");
                    }
                }
                // ----------------- debug only -----------------
                seqpin_inst.emplace_back(reg);
                seqpin_inst.emplace_back(reg);
                seqpin_port.emplace_back(seq->output());
                seqpin_port.emplace_back(seq->outputInv());
                // ----------------------------------------------
                int this_id = (int)seq_pin_id2reg_id.size();
                seq_pin_id2reg_id.emplace_back(reg_id);
                // this_id == creg->seq_pin_id_range + seq->output()->mySeqPortId
                this_id++;
                seq_pin_id2reg_id.emplace_back(reg_id);
                // this_id == creg->seq_pin_id_range + seq->outputInv()->mySeqPortId
                if (seq->isRegister()) {
                    seq_pins_isreg.emplace_back(1);
                    seq_pins_isreg.emplace_back(1);
                } else {
                    seq_pins_isreg.emplace_back(0);
                    seq_pins_isreg.emplace_back(0);
                }
                delete pin_iter;
            }
            this_seq_pin_id_range = seq_pin_id2reg_id.size();
            if (prev_seq_pin_id_range != this_seq_pin_id_range) {
                creg->seq_pin_id_range = prev_seq_pin_id_range;
            }
            for (int related_pid : related_pin_set) {
                reg_adjs.emplace_back(related_pid);
            }
            reg_adjs_range[reg_id + 1] = reg_adjs_range[reg_id] + related_pin_set.size();
        }
    }
    std::cout << "Reg Range table size " << reg_adjs.size() << std::endl;
    int numSeqPins = seq_pin_id2reg_id.size();

    std::cout << " ---------- GPU Preprocess: Finding Reg Adjacency ----------- Runtime: " << duration() << std::endl;

    // --------- Preprocess pin_id and seqpin_id ---------
    std::vector<int> pin_id2reg_id(numPins, -1);  // -1 represents no-seq pin
    std::vector<int> pin_id2power_pin_id(numPins, -1);  // -1 represents iopin
    std::vector<int> power_pin_id2pin_id(power_pins.size(), -1);
    std::vector<int> seqpin_id2power_pin_id(numSeqPins, -1);  // -1 represents iopin
    std::vector<int> power_pin_id2seqpin_id(power_pins.size(), -1);
    std::vector<int> power_pin_id2power_inst_id(power_pins.size());

    // --------- Find Important Pin Attr ---------
    std::vector<int> isInputPin(numPins, 0);
    std::vector<int> pinLevel(numPins, 0);
    std::vector<int> pinIsConstant(numPins, 0);
    std::vector<int> pinIsClock(numPins, 0);
    std::vector<float> pinClockDuty(numPins, 0.0);

    // --------- All pins acitivities, including sequential pins in the end ---------
    std::vector<float> pin_activities(numPins + numSeqPins, 0.0);
    std::vector<float> pin_duties(numPins + numSeqPins, 0.0);
    std::vector<int> pin_origin(numPins + numSeqPins, 0);
    std::vector<int> pin_changed(numPins + numSeqPins, 0);

    std::vector<Vertex *> root_vertecies;
    root_vertecies.reserve(numPins);
    for (Vertex *vertex0 : *levelize_->roots()) {
        root_vertecies.emplace_back(vertex0);
    }
    root_vertecies.reserve(root_vertecies.size());

    // constexpr int numThreads = 8;
    int numThreads = std::min(8, (int)this->threadCount());
    std::thread threads[numThreads];
    auto thread_func = [&](int threadIdx) {
        for (unsigned pid = threadIdx; pid < pins.size(); pid += numThreads) {
            Pin *pin = pins[pid];
            ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
            pin_id2power_pin_id[pid] = cpin->myPowerPinId;
            if (cpin->myPowerPinId != -1) {
                power_pin_id2pin_id[cpin->myPowerPinId] = pid;
            }
            Instance *inst = network_->instance(pin);
            LibertyCell *cell = network_->libertyCell(inst);
            if (cell && cell->hasSequentials()) {
                if (network_->isLoad(pin)) {
                    ConcreteInstance *creg = reinterpret_cast<ConcreteInstance *>(inst);
                    pin_id2reg_id[pid] = creg->myRegId;
                }
            }
        }

        for (int seqpin_id = threadIdx; seqpin_id < numSeqPins; seqpin_id += numThreads) {
            Instance *reg = seqpin_inst[seqpin_id];
            LibertyPort *port = seqpin_port[seqpin_id];
            ConcreteInstance *cinst = reinterpret_cast<ConcreteInstance *>(reg);
            int powerPinId = power_pin_ids_range[cinst->myPowerInstId] + port->myPowerPortId;
            seqpin_id2power_pin_id[seqpin_id] = powerPinId;
            power_pin_id2seqpin_id[powerPinId] = seqpin_id;
        }

        for (unsigned power_pin_id = threadIdx; power_pin_id < power_pins.size(); power_pin_id += numThreads) {
            Pin *pin = power_pins[power_pin_id];
            ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
            power_pin_id2power_inst_id[power_pin_id] = cpin->myPowerInstId;
        }

        for (unsigned pid = threadIdx; pid < vertecies.size(); pid += numThreads) {
            Vertex *vertex = vertecies[pid];
            Pin *pin = vertex->pin();
            // TODO: handle level_space_ == 10?
            pinLevel[pid] = vertex->level() / 10;
            if (vertex->isConstant()) {
                pinIsConstant[pid] = 1;
            }
            if (search_->isClock(vertex)) {
                pinIsClock[pid] = 1;
                const Clock *clk = findClk(pin);
                float duty = clockDuty(clk);
                pinClockDuty[pid] = duty;
            }
        }

        // --------- Find Act Prop Initial State PIs and Adjacencies ---------
        // Init input_pin_id (PIs) and seedPins (BFS initial state)
        for (unsigned vid = threadIdx; vid < root_vertecies.size(); vid += numThreads) {
            Vertex* vertex0 = root_vertecies[vid];
            Pin *pin = vertex0->pin();
            if (!sdc_->isLeafPinClock(pin) && !network_->direction(pin)->isInternal()) {
                int this_pid = reinterpret_cast<ConcretePin *>(pin)->myPinId;
                if (hasUserActivity(pin)) {
                    PwrActivity &pid_act = user_activity_map_[pin];
                    pin_activities[this_pid] = pid_act.activity();
                    pin_duties[this_pid] = pid_act.duty();
                    pin_origin[this_pid] = encodeOrigin(pid_act.origin());
                    pin_changed[this_pid] = 1;
                } else {
                    pin_activities[this_pid] = input_activity_.activity();
                    pin_duties[this_pid] = input_activity_.duty();
                    pin_origin[this_pid] = encodeOrigin(input_activity_.origin());
                    pin_changed[this_pid] = 1;
                }
                isInputPin[this_pid] = 1;
            }
        }
    };
    for (int j = 0; j < numThreads; j++) {
        threads[j] = std::thread(thread_func, j);
    }
    for (auto &t : threads) {
        t.join();
    }

    std::cout << " ---------- GPU Preprocess: Power Pin Look-up Table and Seed PIs ----------- Runtime: " << duration() << std::endl;

    // --------- Post-order traversal of Pin Function ---------
    std::vector<int> cellId2expr_ranges;
    cellId2expr_ranges.emplace_back(0);
    std::vector<int> expr_func;
    std::vector<int> expr_func_id;
    std::vector<int> expr_func_ranges;
    expr_func_ranges.emplace_back(0);
    std::vector<int> portHasExpr;
    // printf("flag0 cells size %ld\n", cells.size());
    for (unsigned cellId = 0; cellId < cells.size(); cellId++) {
        LibertyCell *cell = cells[cellId];
        auto &port_id_map = cell_port2port_id[cellId];
        ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
        for (int idx = port_ids_range[cellId]; idx < port_ids_range[cellId + 1]; idx++) {
            int portId = port_ids[idx];
            ConcretePort *cport = ccell->ports()[portId];
            LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
            if (!port) {
                printf("Error: unknown port when parsing expr.\n");
                exit(0);
            }
            int hasExpr = 0;
            FuncExpr *func = port->function();
            if (func) {
                // printf("flag0 idx %d cellId %d cell %s, func %s\n", idx, cellId, ccell->name(), func->asString());
                // fflush(stdout);
                findActivityLibCell(func, cell, nullptr, port_id_map, expr_func, expr_func_id);
                hasExpr = 1;
            }
            // else{
            //     printf("flag0 idx %d cellId %d cell %s func not found\n", idx, cellId, ccell->name());
            //     // printf("flag0 cell %s, func not found\n", ccell->name());
            //     fflush(stdout);
            // }
            // printf("pushing to expr_func_ranges, cellID %d, idx %d, expr_func size = %ld\n", cellId, idx, expr_func.size());
            expr_func_ranges.emplace_back(expr_func.size());  // exprId == port_ids_range[cellId] + portId
            portHasExpr.emplace_back(hasExpr);
            // if (expr_func_ranges[expr_func_ranges.size() - 1] - expr_func_ranges[expr_func_ranges.size() - 2] > 100) {
            //     printf("%s: %s\n", ccell->name(), func->asString());
            // }
        }
        cellId2expr_ranges.emplace_back(portHasExpr.size());
    }

    std::vector<int> cellId2seqExpr_ranges;
    cellId2seqExpr_ranges.emplace_back(0);
    std::vector<int> seqExpr_func;
    std::vector<int> seqExpr_func_id;
    std::vector<int> seqExpr_func_ranges;
    seqExpr_func_ranges.emplace_back(0);
    std::vector<int> portHasSeqExpr;
    portHasSeqExpr.clear();
    for (unsigned cellId = 0; cellId < cells.size(); cellId++) {
        LibertyCell *cell = cells[cellId];
        auto &port_id_map = cell_port2port_id[cellId];
        int tmp = 0;
        for (Sequential *seq : cell->sequentials()) {
            // Each cell only have one seqExpr
            if (tmp++ > 0) {
                printf("Error when parsing seq pin functions.\n");
                exit(0);
            }
            FuncExpr *func = seq->data();
            int hasSeqExpr = 0;
            if (func) {
                findActivityLibCell(func, cell, nullptr, port_id_map, seqExpr_func, seqExpr_func_id);
                hasSeqExpr = 1;
            }
            seqExpr_func_ranges.emplace_back(seqExpr_func.size());
            portHasSeqExpr.emplace_back(hasSeqExpr);
        }
        cellId2seqExpr_ranges.emplace_back(portHasSeqExpr.size());
    }

    std::cout << " ---------- GPU Preprocess: Func Table ----------- Runtime: " << duration() << std::endl;

    // --------- Level Range Table ---------
    int maxLevel = *std::max_element(pinLevel.begin(), pinLevel.end());
    int numLevels = maxLevel + 1;
    std::vector<int> level_pin_ids(numPins, -1);
    std::vector<int> level_pin_ids_range(numLevels + 1, 0);
    level_pin_ids_range[0] = 0;
    std::vector<int> pin_id2level_vec_id(numPins, -1);
    {
        std::vector<int> levelNumPins(numLevels, 0);
        for (int level : pinLevel) {
            levelNumPins[level]++;
        }

        std::vector<int> level_inserted_ptr(numLevels, 0);
        for (int l = 0; l < numLevels; l++) {
            level_pin_ids_range[l + 1] = level_pin_ids_range[l] + levelNumPins[l];
            level_inserted_ptr[l] = level_pin_ids_range[l];
        }
        for (int pid = 0; pid < numPins; pid++) {
            int level = pinLevel[pid];
            level_pin_ids[level_inserted_ptr[level]] = pid;
            level_inserted_ptr[level]++;
            if (debug && level_inserted_ptr[level] > level_pin_ids_range[level + 1]) {
                std::cout << "Error: Level " << level << " level_inserted_ptr exceeds level_pin_ids_range" << std::endl;
            }
        }
        for (int level_vec_id = 0; level_vec_id < numPins; level_vec_id++) {
            int pid = level_pin_ids[level_vec_id];
            pin_id2level_vec_id[pid] = level_vec_id;
        }
        if (debug) {
            for (int l = 0; l < numLevels; l++) {
                if (level_inserted_ptr[l] != level_pin_ids_range[l + 1]) {
                    std::cout << "Error: Level " << l << " level_inserted_ptr not equal to level_pin_ids_range"
                              << std::endl;
                }
            }
            for (int level_pin_id : level_pin_ids) {
                if (level_pin_id == -1) {
                    std::cout << "Error: Level Pin Id not set" << std::endl;
                }
            }
        }
    }

    std::cout << "#Pins " << numPins << " #SeqPins " << numSeqPins << " #Regs: " << regs.size() << std::endl;

    // std::cout << numLoad << " " << numDriver << " " << numPins << " " << numPIs << std::endl;
    std::cout << " ---------- GPU Preprocess: Level Table Preparation ----------- Runtime: " << duration() << std::endl;

    gpuPA.initializeGPU(pin_id2from_pin_id,
                        isInputPin,
                        pinIsLoad,
                        pinIsDriver,
                        pin_id2reg_id,
                        pinLevel,
                        pinIsClock,
                        pinIsConstant,
                        pinClockDuty,
                        pin_adjs,
                        pin_adjs_range,
                        reg_adjs,
                        reg_adjs_range,
                        seq_pins_isreg,
                        seq_pin_id2reg_id,
                        pin_activities,
                        pin_duties,
                        pin_origin,
                        pin_changed,
                        pin_id2power_pin_id,
                        power_pin_id2pin_id,
                        seqpin_id2power_pin_id,
                        power_pin_id2seqpin_id,
                        power_pin_id2power_inst_id,
                        inst_id2cell_id,
                        power_pin_ids_range,
                        port_ids_range,
                        cellId2expr_ranges,
                        expr_func,
                        expr_func_id,
                        expr_func_ranges,
                        portHasExpr,
                        cellId2seqExpr_ranges,
                        seqExpr_func,
                        seqExpr_func_id,
                        seqExpr_func_ranges,
                        portHasSeqExpr,
                        level_pin_ids,
                        level_pin_ids_range,
                        pin_id2level_vec_id,
                        numPins,
                        numSeqPins,
                        regs.size(),
                        numLevels,
                        DEVICE_ID);
    gpuPA.ensureActivitiesCudaGraph();
    // gpuPA.ensureActivitiesCudaGraphNoCondition();
    // gpuPA.ensureActivities();
    gpuPA.copyToCpu();
    std::cout << " ---------- Finish My GPU Calculation ----------- Runtime: " << duration() << std::endl;

    seqpin_activities.resize(numSeqPins, 0.0);
    seqpin_duties.resize(numSeqPins, 0.0);
    seqpin_origin.resize(numSeqPins, 0);
    for (int idx = 0; idx < numPins + numSeqPins; idx++) {
        if (idx < numPins) {
            Pin *pin = pins[idx];
            ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
            // const Instance *inst = network_->instance(pin);
            // LibertyCell *cell = network_->libertyCell(inst);
            // if(idx==209598||idx==209508||idx==3418||idx==16884||idx==477)
            // {
            //     printf("Setting inst %s cell %s pin %s in GPU results. activity = %.4e\n", 
            //         network_->pathName(inst), cell->name(), network_->portName(pin), cpin->activity);
            //     fflush(stdout);
            // }
            // printf("Setting inst %s cell %s pin %s in GPU results. activity = %.4e\n", 
            //     network_->pathName(inst), cell->name(), network_->portName(pin), cpin->activity);
            if (gpuPA.pin_changed_cpu[idx] == 1) {
                cpin->hasActivity = true;
                cpin->activity = gpuPA.pin_activities_cpu[idx];
                if(cpin->activity>1e5)// very small here.//@@
                {
                    const Instance *inst = network_->instance(pin);
                    LibertyCell *cell = network_->libertyCell(inst);
                    printf("Setting inst %s cell %s pin %s in GPU results. activity = %.4e\n", 
                        network_->pathName(inst), cell->name(), network_->portName(pin), cpin->activity);
                }
                cpin->duty = gpuPA.pin_duties_cpu[idx];
                cpin->origin = gpuPA.pin_origin_cpu[idx];
            } else {
                cpin->hasActivity = false;
            }
        } else {
            Instance *reg = seqpin_inst[idx - numPins];
            LibertyPort *port = seqpin_port[idx - numPins];
            ConcreteInstance *creg = reinterpret_cast<ConcreteInstance *>(reg);
            if (gpuPA.pin_changed_cpu[idx] == 1) {
                creg->hasSeqActivity = true;
                int seq_in_table_id = creg->seq_pin_id_range + port->mySeqPortId;
                if (seq_in_table_id != idx - numPins) {
                    printf("copy error\n");
                    exit(0);
                }
                seqpin_activities[idx - numPins] = gpuPA.pin_activities_cpu[idx];
                seqpin_duties[idx - numPins] = gpuPA.pin_duties_cpu[idx];
                seqpin_origin[idx - numPins] = gpuPA.pin_origin_cpu[idx];
            } else {
                creg->hasSeqActivity = false;
            }
        }
    }
    std::cout << " ---------- Finish Copy to CPU ----------- Runtime: " << duration() << std::endl;
    printf("GPU ensureActivities Overall Runtime: %.4fs\n", duration2());
}


void Power::myCommonPrepare(const Corner *corner) {
    auto beg_t = std::chrono::high_resolution_clock::now();
    auto duration = [&]() -> double {
        auto end_t = std::chrono::high_resolution_clock::now();
        double t = std::chrono::duration<double>(end_t - beg_t).count();
        beg_t = std::chrono::high_resolution_clock::now();
        return t;
    };

    // std::cout << "Start myPowerGPU" << std::endl;
    // Find inst and cell type
    int numVertices = graph_->vertices()->size();
    // int numInsts = 0;
    int numCells = 0;
    insts.reserve(numVertices / 2);
    inst_id2cell_id.reserve(numVertices / 2);
    cells.reserve(2048);
    cell2cell_id.reserve(2048);
    LeafInstanceIterator *inst_iter = network_->leafInstanceIterator();
    while (inst_iter->hasNext()) {
        Instance *inst = inst_iter->next();
        LibertyCell *cell = network_->libertyCell(inst);
        if (cell == nullptr) {
            continue;
        }
        insts.emplace_back(inst);
        if (cell2cell_id.find(cell) == cell2cell_id.end()) {
            cell2cell_id[cell] = numCells;
            inst_id2cell_id.emplace_back(numCells);
            cells.emplace_back(cell);
            numCells++;
        } else {
            inst_id2cell_id.emplace_back(cell2cell_id[cell]);
        }
    }
    delete inst_iter;
    // Correct #Insts and #Cells
    // numInsts = insts.size();
    numCells = cells.size();
    cells.reserve(numCells);
    cell2cell_id.reserve(numCells);
    printf("- Finish Inst/Cell preparation. Runtime: %.4fs\n", duration());

    // Cell Port <==> Inst Pin
    // LibertyPort == ConcretePort
    // LibertyCell == ConcreteCell
    // Instance == ConcreteInstance
    // Pin == ConcretePin
    port_ids_range.resize(numCells + 1, 0);
    port_ids_range[0] = 0;
    cell_port2port_id.reserve(numCells);
    // Cell Port Info
    isAnyOutputs.reserve(numCells * 10);
    isAnyInputs.reserve(numCells * 10);
    portVolts.reserve(numCells * 10);
    for (unsigned i = 0; i < cells.size(); i++) {
        LibertyCell *cell = cells[i];
        std::unordered_map<LibertyPort *, int> port_id_map;
        int numPorts = 0;
        ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
        const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
        LibertyCell *corner_cell = cell->cornerCell(dcalc_ap);
        for (unsigned portId = 0; portId < ccell->ports().size(); portId++) {
            ConcretePort *cport = ccell->ports()[portId];
            LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
            // cport->pinIndex() == pinId
            if (port) {
                port_id_map[port] = portId;
                port_ids.emplace_back(portId);
                isAnyOutputs.emplace_back((int)port->direction()->isAnyOutput());
                isAnyInputs.emplace_back((int)port->direction()->isAnyInput());
                portVolts.emplace_back(portVoltage(corner_cell, port, dcalc_ap));
                port->myPowerPortId = portId;
                numPorts++;
            } else {
                printf("Parsing port error...\n");
            }
        }
        cell_port2port_id.emplace_back(port_id_map);
        port_ids_range[i + 1] = port_ids_range[i] + numPorts;
    }
    isAnyOutputs.reserve(isAnyOutputs.size());
    isAnyInputs.reserve(isAnyInputs.size());
    portVolts.reserve(portVolts.size());
    printf("- Finish Port preparation. Runtime: %.4fs\n", duration());

    // Inst Pin
    // We assume Inst Pin Id == Cell Port Id
    // NOTE: I/O Pins are not in power_pins
    power_pin_ids_range.resize(insts.size() + 1, 0);
    power_pin_ids_range[0] = 0;
    power_pins.reserve(numVertices);
    int numPins = 0;
    for (unsigned i = 0; i < insts.size(); i++) {
        Instance *inst = insts[i];
        int numInstPins = 0;
        InstancePinIterator *pin_iter = network_->pinIterator(inst);
        ConcreteInstance *cinst = reinterpret_cast<ConcreteInstance *>(inst);
        cinst->myPowerInstId = i;
        while (pin_iter->hasNext()) {
            Pin *pin = pin_iter->next();
            LibertyPort *port = network_->libertyPort(pin);
            if (port) {
                if (debug) {
                    int cellId = inst_id2cell_id[i];
                    if (cell_port2port_id[cellId].find(port) != cell_port2port_id[cellId].end()) {
                        int port_id = cell_port2port_id[cellId][port];
                        if (port_id != numInstPins) {
                            printf("Error 1: Parsing pin id error! %d != %d\n", port_id, numInstPins);
                        }
                    } else {
                        printf("Error 2: Parsing pin error!\n");
                    }
                }
                ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
                cpin->myPowerInstId = i;
                cpin->myPowerPinId = power_pins.size();
                power_pins.emplace_back(pin);
                numInstPins++;
                numPins++;
            }
        }
        delete pin_iter;
        power_pin_ids_range[i + 1] = power_pin_ids_range[i] + numInstPins;
    }
    power_pins.reserve(power_pins.size());
    printf("- Finish Pin preparation. Runtime: %.4fs\n", duration());
}

void Power::myPowerGPU(const Corner *corner, std::vector<PowerResult> &inst_powers_gpu) {
    auto beg_t = std::chrono::high_resolution_clock::now();
    auto duration = [&]() -> double {
        auto end_t = std::chrono::high_resolution_clock::now();
        double t = std::chrono::duration<double>(end_t - beg_t).count();
        beg_t = std::chrono::high_resolution_clock::now();
        return t;
    };
    int numInsts = insts.size();
    int numCells = cells.size();
    int numPins = power_pins.size();
    // FIXME: pin_in_activity_map should be initialized after activity propagation
    // Maybe we can find whether pin_in_activity_map by check the CUDA array
    std::vector<float> pin_load_cap(numPins);
    std::vector<float> pin_clked_activity(numPins);
    std::vector<float> pin_rise_slew(numPins);
    std::vector<float> pin_fall_slew(numPins);
    std::vector<int> pin_is_constant(numPins);
    std::vector<int> pin_is_clock(numPins);
    std::vector<int> pin_in_activity_map(numPins);
    std::vector<int> pin_in_seq_activity_map(numPins);
    std::vector<float> pin_activities(numPins);
    std::vector<float> pin_duties(numPins);
    std::vector<int> pin_origins(numPins);
    std::vector<float> pin_clock_duty(numPins);
    int numThreads = (int)this->threadCount();
    std::thread threads[numThreads];
    auto thread_func = [&](int threadIdx) {
        // const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
        for (int pinId = threadIdx; pinId < numPins; pinId += numThreads) {
            Pin *pin = power_pins[pinId];
            ConcretePin *cpin = reinterpret_cast<ConcretePin *>(pin);
            LibertyPort *port = network_->libertyPort(pin);
            int instId = cpin->myPowerInstId;
            Instance *inst = insts[instId];
            const Clock *inst_clk = findInstClk(inst);
            // float load_cap = port->direction()->isAnyOutput() ? graph_delay_calc_->loadCap(pin, dcalc_ap) : 0.0;
            float load_cap = cpin->load_cap;
            float clked_activity = findMyClkedActivity(pin, inst_clk);
            float rise_slew = 0.0;
            float fall_slew = 0.0;
            int is_constant = 0;
            int is_clock = 0;
            int in_activity_map = 0;
            int in_seq_activity_map = 0;
            float clock_duty = 0.0;
            if (cpin->hasActivity) {
                in_activity_map = 1;
            }
            if (debug) {
                if (activity_map_.hasKey(pin) != cpin->hasActivity) {
                    printf("Error in pin %d %d %d\n", pinId, (int)activity_map_.hasKey(pin), (int)cpin->hasActivity);
                    exit(0);
                }
            }
            ConcreteInstance *cinst = reinterpret_cast<ConcreteInstance *>(inst);
            if (cinst->hasSeqActivity && port->mySeqPortId != -1 && cinst->seq_pin_id_range != -1) {
                in_seq_activity_map = 1;
            }
            if (debug) {
                bool tmp = cinst->hasSeqActivity && port->mySeqPortId != -1 && cinst->seq_pin_id_range != -1;
                if (tmp != hasSeqActivity(inst, port)) {
                    printf("Error in seqpin %d %d\n", pinId, tmp);
                    exit(0);
                }
            }
            if (in_activity_map && in_seq_activity_map) {
                printf("Error: Find one pin in comb and seq act map! Please restore data seperately\n");
            }
            Vertex *vertex = graph_->pinLoadVertex(pin);
            if (vertex) {
                for (RiseFall *rf : RiseFall::range()) {
                    // 0: rise, 1: fall
                    int rf_idx = rf->index();
                    if (rf_idx == 0) {
                        rise_slew = getSlew(vertex, rf, corner);
                    } else if (rf_idx == 1) {
                        fall_slew = getSlew(vertex, rf, corner);
                    }
                }
                if (vertex->isConstant()) {
                    is_constant = 1;
                }
                if (search_->isClock(vertex)) {
                    is_clock = 1;
                    if (!in_activity_map) {
                        const Clock *clk = findClk(pin);
                        clock_duty = clockDuty(clk);
                    }
                }
            }
            float duty = 0.0;
            float act = 0.0;
            int origin = 0;
            if (in_activity_map) {
                // PwrActivity &activity = activity_map_[pin];
                act = cpin->activity;
                duty = cpin->duty;
                origin = cpin->origin;
            }
            if (in_seq_activity_map) {
                // PwrActivity &activity = seqActivity(inst, port);
                int seqpin_id = cinst->seq_pin_id_range + port->mySeqPortId;
                act = seqpin_activities[seqpin_id];
                duty = seqpin_duties[seqpin_id];
                origin = seqpin_origin[seqpin_id];
            }
            // encodeOrigin
            pin_load_cap[pinId] = load_cap;
            pin_clked_activity[pinId] = clked_activity;
            pin_rise_slew[pinId] = rise_slew;
            pin_fall_slew[pinId] = fall_slew;
            pin_is_constant[pinId] = is_constant;
            pin_is_clock[pinId] = is_clock;
            pin_in_activity_map[pinId] = in_activity_map;
            pin_in_seq_activity_map[pinId] = in_seq_activity_map;
            pin_activities[pinId] = act;
            pin_duties[pinId] = duty;
            pin_origins[pinId] = origin;
            pin_clock_duty[pinId] = clock_duty;
        }
    };
    for (int j = 0; j < numThreads; j++) {
        threads[j] = std::thread(thread_func, j);
    }
    for (auto &t : threads) {
        t.join();
    }
    printf("- Finish Pin Attr preparation for GPU. Runtime: %.4fs\n", duration());

    printf("#Insts: %d, #Cells: %d, #Pins: %d, #Ports: %d\n",
           numInsts,
           numCells,
           power_pin_ids_range[numInsts],
           port_ids_range[numCells]);
    // TODO: merge this preprocessing with that in ensureActivitiesGPU
    // TODO: Find inst pin load capacitance
    // Find input internal power for LibCell

    const MinMax *min_max = MinMax::max();
    std::vector<int> inPwrId2cellId;
    std::vector<int> inPwrId2portId;
    std::vector<int> inPwrId2debugId;
    std::vector<int> inPwrType;  // 0: input, 1: output
    std::vector<int> cell2inPwr_range;
    cell2inPwr_range.emplace_back(0);
    std::vector<int> inPwr_ranges;  // for scaleFactor order and risefall, and for axis_type/axis_len
    inPwr_ranges.emplace_back(0);
    std::vector<float> inScaleFactors;
    std::vector<int> inOrders;
    std::vector<int> inRisefalls;
    std::vector<int> inPwr_axis_types;
    std::vector<int> inPwr_axis_lens;
    std::vector<float> inPwr_axis_vals;
    std::vector<float> inPwr_table_vals;
    std::vector<int> inPwr_axis_val_ranges;
    std::vector<int> inPwr_table_val_ranges;
    inPwr_axis_val_ranges.emplace_back(0);   // need to post-process the risefall
    inPwr_table_val_ranges.emplace_back(0);  // need to post-process the risefall
    std::vector<int> inPwr_func;
    std::vector<int> inPwr_func_id;
    std::vector<int> inPwr_func_diff_duty;
    std::vector<int> inPwr_func_ranges;
    inPwr_func_ranges.emplace_back(0);
    for (unsigned cellId = 0; cellId < cells.size(); cellId++) {
        LibertyCell *cell = cells[cellId];
        auto &port_id_map = cell_port2port_id[cellId];
        ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
        for (int idx = port_ids_range[cellId]; idx < port_ids_range[cellId + 1]; idx++) {
            int portId = port_ids[idx];
            ConcretePort *cport = ccell->ports()[portId];
            LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
            if (port->direction()->isAnyInput()) {
                int pwrType = 0;
                LibertyCell *corner_cell = cell->cornerCell(corner, min_max);
                const LibertyPort *corner_port = port->cornerPort(corner, min_max);
                if (corner_cell && corner_port) {
                    const InternalPowerSeq &internal_pwrs = corner_cell->internalPowers(corner_port);
                    if (!internal_pwrs.empty()) {
                        const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
                        const Pvt *pvt = dcalc_ap->operatingConditions();
                        int debugId = 0;
                        for (InternalPower *pwr : internal_pwrs) {
                            int modelId = 0;
                            inPwrId2cellId.emplace_back(cellId);
                            inPwrId2portId.emplace_back(portId);
                            inPwrId2debugId.emplace_back(debugId);
                            inPwrType.emplace_back(pwrType);
                            debugId++;
                            // energy related
                            for (RiseFall *rf : RiseFall::range()) {
                                // 0: rise, 1: fall
                                int rf_idx = rf->index();
                                InternalPowerModel *pwrModel = pwr->models_[rf->index()];
                                if (pwrModel) {
                                    TableModel *tabModel = pwrModel->model_;
                                    float scaleFactor;
                                    int order;                         // table order
                                    std::vector<int> axis_type(3, 0);  // 0: None, 1: in_slew, 2: load_cap
                                    std::vector<int> axis_len(3, 0);   // the length of axis
                                    std::vector<float> axis_value;     // all axis vals are in one vec
                                    std::vector<float> table_value;    // all table vals are in one vec
                                    processTableModel(tabModel,
                                                      cell,
                                                      pvt,
                                                      modelId,
                                                      scaleFactor,
                                                      order,
                                                      axis_type,
                                                      axis_len,
                                                      axis_value,
                                                      table_value);
                                    inScaleFactors.emplace_back(scaleFactor);
                                    inOrders.emplace_back(order);
                                    inRisefalls.emplace_back(rf_idx);
                                    for (auto val : axis_type) {
                                        inPwr_axis_types.emplace_back(val);
                                    }
                                    for (auto val : axis_len) {
                                        inPwr_axis_lens.emplace_back(val);
                                    }
                                    for (auto val : axis_value) {
                                        inPwr_axis_vals.emplace_back(val);
                                    }
                                    for (auto val : table_value) {
                                        inPwr_table_vals.emplace_back(val);
                                    }
                                } else {
                                    // 0.0
                                    printf("Error: Internal Power Model not found\n");
                                }
                            }
                            inPwr_ranges.emplace_back(inRisefalls.size());
                            inPwr_axis_val_ranges.emplace_back(inPwr_axis_vals.size());
                            inPwr_table_val_ranges.emplace_back(inPwr_table_vals.size());
                            // duty related
                            int isDiffDuty = 0;
                            FuncExpr *when = pwr->when();
                            if (when) {
                                const LibertyPort *out_corner_port = findExprOutPort(when);
                                if (out_corner_port) {
                                    LibertyPort *out_port = findLinkPort(cell, out_corner_port);
                                    if (out_port) {
                                        FuncExpr *func = out_port->function();
                                        // printf("flag3 cell %s, func %s\n", ccell->name(), func->asString());
                                        // fflush(stdout);
                                        if (func && func->hasPort(port)) {
                                            isDiffDuty = 1;
                                            // FIXME: need to diff in CUDA
                                            findActivityLibCell(
                                                func, cell, port, port_id_map, inPwr_func, inPwr_func_id);
                                        } else {
                                            findActivityLibCell(
                                                when, cell, nullptr, port_id_map, inPwr_func, inPwr_func_id);
                                        }
                                    }
                                } else {
                                    findActivityLibCell(when, cell, nullptr, port_id_map, inPwr_func, inPwr_func_id);
                                }
                            }
                            inPwr_func_diff_duty.emplace_back(isDiffDuty);
                            inPwr_func_ranges.emplace_back(inPwr_func.size());
                        }
                    }
                }
            }
        }
        cell2inPwr_range.emplace_back(inPwrId2cellId.size());
    }
    std::cout << "#InputPwrs " << cell2inPwr_range[numCells] << " InputFuncLen "
              << inPwr_func_ranges[inPwr_func_ranges.size() - 1];
    std::cout << " #InputModels " << inPwrId2portId.size() << " #InputModelRiseFall "
              << inPwr_ranges[inPwr_ranges.size() - 1];
    std::cout << " InputTabSize " << inPwr_table_val_ranges[inPwr_table_val_ranges.size() - 1] << " AxisSize "
              << inPwr_axis_val_ranges[inPwr_axis_val_ranges.size() - 1] << std::endl;

    // Output Internal Power
    std::unordered_map<std::string, int> pg_pin_map;
    std::vector<int> outPwrId2cellId;
    std::vector<int> outPwrId2portId;
    std::vector<int> outPwrId2debugId;
    std::vector<int> outPwrType;  // 0: input, 1: output
    std::vector<int> cell2outPwr_range;
    cell2outPwr_range.emplace_back(0);
    std::vector<int> outPwr_ranges;  // for scaleFactor order and risefall, and for axis_type/axis_len
    outPwr_ranges.emplace_back(0);
    std::vector<float> outScaleFactors;
    std::vector<int> outOrders;
    std::vector<int> outRisefalls;
    std::vector<int> outPwr_axis_types;
    std::vector<int> outPwr_axis_lens;
    std::vector<float> outPwr_axis_vals;
    std::vector<float> outPwr_table_vals;
    std::vector<int> outPwr_axis_val_ranges;
    std::vector<int> outPwr_table_val_ranges;
    outPwr_axis_val_ranges.emplace_back(0);   // need to post-process the risefall
    outPwr_table_val_ranges.emplace_back(0);  // need to post-process the risefall
    std::vector<int> outPwrLinkPortId;
    std::vector<int> outPwrRelatedPGPinId;
    std::vector<int> outPwrHasRelatedPort;
    std::vector<int> outPwr_func;
    std::vector<int> outPwr_func_id;
    std::vector<int> outPwr_func_diff_duty;
    std::vector<int> outPwr_func_ranges;
    outPwr_func_ranges.emplace_back(0);
    for (unsigned cellId = 0; cellId < cells.size(); cellId++) {
        LibertyCell *cell = cells[cellId];
        auto &port_id_map = cell_port2port_id[cellId];
        ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
        for (int idx = port_ids_range[cellId]; idx < port_ids_range[cellId + 1]; idx++) {
            int portId = port_ids[idx];
            ConcretePort *cport = ccell->ports()[portId];
            LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
            if (port->direction()->isAnyOutput()) {
                int pwrType = 1;
                const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
                const Pvt *pvt = dcalc_ap->operatingConditions();
                LibertyCell *corner_cell = cell->cornerCell(dcalc_ap);
                const LibertyPort *to_corner_port = port->cornerPort(dcalc_ap);
                FuncExpr *func = port->function();
                // printf("flag2 cell %s, func %s\n", ccell->name(), func->asString());//@@
                // fflush(stdout);
                int debugId = 0;
                for (InternalPower *pwr : corner_cell->internalPowers(to_corner_port)) {
                    const LibertyPort *from_corner_port = pwr->relatedPort();
                    outPwrId2cellId.emplace_back(cellId);
                    outPwrId2portId.emplace_back(portId);
                    outPwrId2debugId.emplace_back(debugId);
                    outPwrType.emplace_back(pwrType);
                    debugId++;
                    int linkPortId = -1;
                    int relatedPGPinId = -1;
                    bool positive_unate = true;
                    int isDiffDuty = -1;
                    int hasRelatedPort = 1;
                    // duty related
                    if (from_corner_port) {
                        // findLinkPin
                        LibertyPort *linkport = findLinkPort(cell, from_corner_port);
                        // linkport == from_port
                        if (linkport) {
                            linkPortId = port_id_map[linkport];
                            FuncExpr *when = pwr->when();
                            if (func && func->hasPort(linkport)) {
                                isDiffDuty = 1;
                                // FIXME: need to diff in CUDA
                                findActivityLibCell(func, cell, linkport, port_id_map, outPwr_func, outPwr_func_id);
                            } else if (when) {
                                isDiffDuty = 0;
                                findActivityLibCell(when, cell, nullptr, port_id_map, outPwr_func, outPwr_func_id);
                            } else {
                                isDiffDuty = -1;
                            }
                        } else {
                            // no link port
                            linkPortId = -1;
                            isDiffDuty = -1;
                        }
                        positive_unate = myIsPositiveUnate(corner_cell, from_corner_port, to_corner_port);
                    } else {
                        hasRelatedPort = 0;
                    }
                    std::string related_pg_pin = "Null";
                    if (pwr->relatedPgPin() != nullptr) {
                        related_pg_pin = pwr->relatedPgPin();
                    }
                    if (pg_pin_map.find(related_pg_pin) != pg_pin_map.end()) {
                        relatedPGPinId = pg_pin_map[related_pg_pin];
                    } else {
                        relatedPGPinId = pg_pin_map.size();
                        pg_pin_map[related_pg_pin] = relatedPGPinId;
                    }
                    outPwrLinkPortId.emplace_back(linkPortId);
                    outPwrRelatedPGPinId.emplace_back(relatedPGPinId);
                    outPwrHasRelatedPort.emplace_back(hasRelatedPort);
                    outPwr_func_diff_duty.emplace_back(isDiffDuty);
                    outPwr_func_ranges.emplace_back(outPwr_func.size());
                    // energy related
                    int modelId = 0;
                    for (RiseFall *to_rf : RiseFall::range()) {
                        // 0: rise, 1: fall
                        RiseFall *from_rf = positive_unate ? to_rf : to_rf->opposite();
                        int rf_idx = from_rf->index();
                        InternalPowerModel *pwrModel = pwr->models_[to_rf->index()];
                        if (pwrModel) {
                            TableModel *tabModel = pwrModel->model_;
                            float scaleFactor;
                            int order;                         // table order
                            std::vector<int> axis_type(3, 0);  // 0: None, 1: in_slew, 2: load_cap
                            std::vector<int> axis_len(3, 0);   // the length of axis
                            std::vector<float> axis_value;     // all axis vals are in one vec
                            std::vector<float> table_value;    // all table vals are in one vec
                            processTableModel(tabModel,
                                              cell,
                                              pvt,
                                              modelId,
                                              scaleFactor,
                                              order,
                                              axis_type,
                                              axis_len,
                                              axis_value,
                                              table_value);
                            outScaleFactors.emplace_back(scaleFactor);
                            outOrders.emplace_back(order);
                            outRisefalls.emplace_back(rf_idx);
                            for (auto val : axis_type) {
                                outPwr_axis_types.emplace_back(val);
                            }
                            for (auto val : axis_len) {
                                outPwr_axis_lens.emplace_back(val);
                            }
                            for (auto val : axis_value) {
                                outPwr_axis_vals.emplace_back(val);
                            }
                            for (auto val : table_value) {
                                outPwr_table_vals.emplace_back(val);
                            }
                        } else {
                            // 0.0
                            printf("Error: Output Internal Power Model not found\n");
                        }
                    }
                    outPwr_ranges.emplace_back(outRisefalls.size());
                    outPwr_axis_val_ranges.emplace_back(outPwr_axis_vals.size());
                    outPwr_table_val_ranges.emplace_back(outPwr_table_vals.size());
                }
            }
        }
        cell2outPwr_range.emplace_back(outPwrId2cellId.size());
    }
    int numPgPins = pg_pin_map.size();
    std::cout << "#OutputPwrs " << cell2outPwr_range[numCells] << " OutputFuncLen "
              << outPwr_func_ranges[outPwr_func_ranges.size() - 1];
    std::cout << " #OutputModels " << outPwrId2portId.size() << " #OutputModelRiseFall "
              << outPwr_ranges[outPwr_ranges.size() - 1];
    std::cout << " OutputTabSize " << outPwr_table_val_ranges[outPwr_table_val_ranges.size() - 1] << " AxisSize "
              << outPwr_axis_val_ranges[outPwr_axis_val_ranges.size() - 1] << " | #PgPins: " << numPgPins << std::endl;
    if (numPgPins > 2) {
        printf("Error: #PgPins: %d, All PG Pins: ", numPgPins);
        for (auto &temp : pg_pin_map) {
            printf("%s ", temp.first.c_str());
        }
        printf("\n");
    }

    // Leakage power
    std::vector<int> cell2leakPwr_range;
    cell2leakPwr_range.emplace_back(0);
    std::vector<int> leakPwrId2cellId;
    std::vector<float> leakPwr_value;
    std::vector<int> leakPwr_found;
    std::vector<int> leakPwr_ranges;  // number of LeakPwrs for one cell
    leakPwr_ranges.emplace_back(0);
    std::vector<int> leakPwr_func;
    std::vector<int> leakPwr_func_id;
    std::vector<int> leakPwr_func_ranges;
    leakPwr_func_ranges.emplace_back(0);
    std::vector<float> cellLeaks;
    std::vector<int> hasCellLeaks;
    for (unsigned cellId = 0; cellId < cells.size(); cellId++) {
        LibertyCell *cell = cells[cellId];
        auto &port_id_map = cell_port2port_id[cellId];
        const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
        LibertyCell *corner_cell = cell->cornerCell(dcalc_ap);
        for (LeakagePower *leak : *corner_cell->leakagePowers()) {
            leakPwrId2cellId.emplace_back(cellId);
            FuncExpr *when = leak->when();
            float leak_pwr = leak->power();
            int found_cond = 0;
            if (when) {
                found_cond = 1;
                findActivityLibCell(when, cell, nullptr, port_id_map, leakPwr_func, leakPwr_func_id);
            }
            leakPwr_value.emplace_back(leak_pwr);
            leakPwr_found.emplace_back(found_cond);
            leakPwr_ranges.emplace_back(leakPwr_value.size());
            leakPwr_func_ranges.emplace_back(leakPwr_func.size());
        }
        float cell_leakage;
        bool cell_leakage_exists;
        cell->leakagePower(cell_leakage, cell_leakage_exists);
        cellLeaks.emplace_back(cell_leakage);
        hasCellLeaks.emplace_back((int)cell_leakage_exists);
        cell2leakPwr_range.emplace_back(leakPwrId2cellId.size());
    }
    std::cout << "#Leakages " << leakPwr_ranges[numCells] << " LeakFuncLen "
              << leakPwr_func_ranges[leakPwr_func_ranges.size() - 1] << std::endl;

    // Logging max func len
    unsigned max_inPwr_func = 0;
    for (unsigned i = 0; i < inPwr_func_ranges.size() - 1; i++) {
        unsigned func_len = inPwr_func_ranges[i + 1] - inPwr_func_ranges[i];
        max_inPwr_func = std::max(max_inPwr_func, func_len);
    }
    unsigned max_outPwr_func = 0;
    for (unsigned i = 0; i < outPwr_func_ranges.size() - 1; i++) {
        unsigned func_len = outPwr_func_ranges[i + 1] - outPwr_func_ranges[i];
        max_outPwr_func = std::max(max_outPwr_func, func_len);
    }
    unsigned max_leakPwr_func = 0;
    for (unsigned i = 0; i < leakPwr_func_ranges.size() - 1; i++) {
        unsigned func_len = leakPwr_func_ranges[i + 1] - leakPwr_func_ranges[i];
        max_leakPwr_func = std::max(max_leakPwr_func, func_len);
    }
    printf("Max Func Len: InPwr: %d, OutPrw: %d, LeakPwr: %d\n", max_inPwr_func, max_outPwr_func, max_leakPwr_func);
    printf("- Finish Pwr Table preparation. Runtime: %.4fs\n", duration());

    GPUPowerAnalysisV2 gpuPower;
    gpuPower.initializeGPU(inst_id2cell_id,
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
                           DEVICE_ID,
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
                           numPgPins,
                           cell2leakPwr_range,
                           leakPwrId2cellId,
                           leakPwr_value,
                           leakPwr_found,
                           leakPwr_ranges,
                           leakPwr_func,
                           leakPwr_func_id,
                           leakPwr_func_ranges,
                           cellLeaks,
                           hasCellLeaks);
    printf("- Finish GPU init. Runtime: %.4fs\n", duration());

    gpuPower.ComputeAllPower();
    printf("- Finish Compute All Power. Runtime: %.4fs\n", duration());

    for (unsigned inst_id = 0; inst_id < insts.size(); inst_id++) {
        Instance* inst = insts[inst_id];
        ConcreteInstance* cinst = reinterpret_cast<ConcreteInstance *>(inst);
        int result_id = cinst->power_result_id;
        PowerResult &this_result = inst_powers_gpu[result_id];
    
        this_result.leakage() = gpuPower.instLeakPwrValue_cpu[inst_id];
        this_result.switching() = gpuPower.instSwitchPwrValue_cpu[inst_id];
        this_result.internal() = gpuPower.instInternalPwrValue_cpu[inst_id];
    }

    printf("- Finish Copy to CPU. Runtime: %.4fs\n", duration());

    // ---------- Debug only Code ---------------
    // ============== Debug Only ==============
    // Input Internal Power
    // {
    //     std::vector<float> scheduleInPwrValue_cpu2;
    //     std::vector<float> scheduleInEnergyValue_cpu2;
    //     std::vector<float> scheduleInDutyValue_cpu2;
    //     std::vector<float> scheduleInActValue_cpu2;
    //     printf("-----debug OutputInternalPower1-----\n");
    //     scheduleInPwrValue_cpu2.reserve(numInItems);
    //     scheduleInEnergyValue_cpu2.reserve(numInItems);
    //     scheduleInDutyValue_cpu2.reserve(numInItems);
    //     scheduleInActValue_cpu2.reserve(numInItems);
    //     for (int idx = 0; idx < numInItems; idx++) {
    //         const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());

    //         int instId = scheduleInInstVec[idx];
    //         int cell_id = inst_id2cell_id[instId];
    //         int inPwr_id = scheduleInPwrVec[idx];
    //         int portId = inPwrId2portId[inPwr_id];
    //         int debugId = inPwrId2debugId[inPwr_id];

    //         Instance *inst = insts[instId];
    //         LibertyCell *cell = cells[cell_id];
    //         if (!cell) {
    //             // printf("Null Cell!!!\n");
    //             continue;
    //         }
    //         const Clock *inst_clk = findInstClk(inst);
    //         ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
    //         ConcretePort *cport = ccell->ports()[portId];
    //         LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
    //         InstancePinIterator *pin_iter = network_->pinIterator(inst);
    //         auto &pin_id_map = inst_pin2pin_id[instId];
    //         Pin *to_pin = nullptr;
    //         LibertyPort *to_port = nullptr;
    //         bool findPort = false;
    //         while (pin_iter->hasNext()) {
    //             to_pin = pin_iter->next();
    //             to_port = network_->libertyPort(to_pin);
    //             if (to_port) {
    //                 if (pin_id_map[to_pin] == portId) {
    //                     findPort = true;
    //                     break;
    //                 }
    //             }
    //         }
    //         delete pin_iter;
    //         if (!to_port) {
    //             printf("Error nullptr in port!!!\n");
    //         }
    //         if (port != to_port) {
    //             printf("Error in port!!!\n");
    //             exit(0);
    //         }
    //         if (!findPort) {
    //             printf("Error: Cannot find port!!!\n");
    //         }
    //         if (to_port) {
    //             // if (idx != 158) continue;
    //             // printf("CPU schedule ID %d InstId %d portId %d inPwr_id %d debugId %d\n", idx, instId, portId,
    //             // inPwr_id, debugId);
    //             PwrActivity activity = findClkedActivity(to_pin, inst_clk);
    //             float load_cap =
    //                 to_port->direction()->isAnyOutput() ? graph_delay_calc_->loadCap(to_pin, dcalc_ap) : 0.0;
    //             PowerResult port_result;
    //             findInputInternalPower(to_pin, to_port, inst, cell, activity, load_cap, corner, port_result,
    //             debugId); scheduleInPwrValue_cpu2.emplace_back(port_result.internal());
    //             scheduleInEnergyValue_cpu2.emplace_back(port_result.energy);
    //             scheduleInDutyValue_cpu2.emplace_back(port_result.duty);
    //             scheduleInActValue_cpu2.emplace_back(port_result.activity);
    //             // printf("CPU energy %.10e duty %.10e act %.10e\n", port_result.energy, port_result.duty,
    //             // port_result.activity);
    //         }
    //     }
    //     // ------------
    //     auto &scheduleInPwrValue_cpu = gpuPower.scheduleInPwrValue_cpu;
    //     auto &scheduleInEnergyValue_cpu = gpuPower.scheduleInEnergyValue_cpu;
    //     auto &scheduleInDutyValue_cpu = gpuPower.scheduleInDutyValue_cpu;
    //     auto &scheduleInActValue_cpu = gpuPower.scheduleInActValue_cpu;
    //     printf("-----debug InputInternalPower2-----\n");
    //     for (unsigned idx = 0; idx < scheduleInPwrValue_cpu.size(); idx++) {
    //         int instId = scheduleInInstVec[idx];
    //         int inPwr_id = scheduleInPwrVec[idx];
    //         int portId = inPwrId2portId[inPwr_id];
    //         int debugId = inPwrId2debugId[inPwr_id];
    //         // printf("schedule ID %d InstId %d portId %d inPwr_id %d\n", idx, instId, portId, inPwr_id);
    //         float power_diff = scheduleInPwrValue_cpu[idx] - scheduleInPwrValue_cpu2[idx];
    //         float energy_diff = scheduleInEnergyValue_cpu[idx] - scheduleInEnergyValue_cpu2[idx];
    //         float duty_diff = scheduleInDutyValue_cpu[idx] - scheduleInDutyValue_cpu2[idx];
    //         float act_diff = scheduleInActValue_cpu[idx] - scheduleInActValue_cpu2[idx];
    //         // if (std::abs(energy_diff) > 1e-40 ||
    //         //       std::abs(power_diff) > 1e-40 ||
    //         //       std::abs(duty_diff) > 1e-40) {
    //         if (std::abs(energy_diff) / scheduleInEnergyValue_cpu2[idx] > 1e-4 ||
    //             std::abs(power_diff) / scheduleInPwrValue_cpu2[idx] > 1e-4 ||
    //             std::abs(duty_diff) / scheduleInDutyValue_cpu2[idx] > 1e-4) {
    //             printf("Error in schedule ID %d InstId %d portId %d inPwr_id %d debugId %d\n",
    //                    idx,
    //                    instId,
    //                    portId,
    //                    inPwr_id,
    //                    debugId);
    //             printf(
    //                 "Diff pwr %.6e energy %.6e duty %.6e clk_act %.6e\n", power_diff, energy_diff, duty_diff,
    //                 act_diff);
    //             printf("Energy1 %.6e Energy2 %.6e\n", scheduleInEnergyValue_cpu[idx],
    //             scheduleInEnergyValue_cpu2[idx]); printf("Duty1 %.6e Duty2 %.6e\n", scheduleInDutyValue_cpu[idx],
    //             scheduleInDutyValue_cpu2[idx]); printf("Act1 %.6e Act2 %.6e\n", scheduleInActValue_cpu[idx],
    //             scheduleInActValue_cpu2[idx]); exit(0);
    //         }
    //     }
    // }
    // {
    //     std::vector<float> scheduleOutPwrValue_cpu2;
    //     std::vector<float> scheduleOutEnergyValue_cpu2;
    //     std::vector<float> scheduleOutDutyValue_cpu2;
    //     std::vector<float> scheduleOutActValue_cpu2;
    //     std::vector<float> scheduleOutWeightValue_cpu2;
    //     scheduleOutPwrValue_cpu2.reserve(numOutItems);
    //     scheduleOutEnergyValue_cpu2.reserve(numOutItems);
    //     scheduleOutDutyValue_cpu2.reserve(numOutItems);
    //     scheduleOutActValue_cpu2.reserve(numOutItems);
    //     scheduleOutWeightValue_cpu2.reserve(numOutItems);
    //     printf("-----debug OutputInternalPower1-----\n");
    //     for (int idx = 0; idx < numOutItems; idx++) {
    //         const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());

    //         int instId = scheduleOutInstVec[idx];
    //         int cell_id = inst_id2cell_id[instId];
    //         int outPwr_id = scheduleOutPwrVec[idx];
    //         int portId = outPwrId2portId[outPwr_id];
    //         int debugId = outPwrId2debugId[outPwr_id];

    //         Instance *inst = insts[instId];
    //         LibertyCell *cell = cells[cell_id];
    //         if (!cell) {
    //             // printf("Null Cell!!!\n");
    //             continue;
    //         }
    //         const Clock *inst_clk = findInstClk(inst);
    //         ConcreteCell *ccell = reinterpret_cast<ConcreteCell *>(cell);
    //         ConcretePort *cport = ccell->ports()[portId];
    //         LibertyPort *port = reinterpret_cast<LibertyPort *>(cport);
    //         InstancePinIterator *pin_iter = network_->pinIterator(inst);
    //         auto &pin_id_map = inst_pin2pin_id[instId];
    //         Pin *to_pin = nullptr;
    //         LibertyPort *to_port = nullptr;
    //         bool findPort = false;
    //         while (pin_iter->hasNext()) {
    //             to_pin = pin_iter->next();
    //             to_port = network_->libertyPort(to_pin);
    //             if (to_port) {
    //                 if (pin_id_map[to_pin] == portId) {
    //                     findPort = true;
    //                     break;
    //                 }
    //             }
    //         }
    //         delete pin_iter;
    //         if (!to_port) {
    //             printf("Error nullptr in port!!!\n");
    //         }
    //         if (port != to_port) {
    //             printf("Error in port!!!\n");
    //             exit(0);
    //         }
    //         if (!findPort) {
    //             printf("Error: Cannot find port!!!\n");
    //         }
    //         if (to_port) {
    //             // if (idx != 0) continue;
    //             // printf("CPU schedule ID %d InstId %d portId %d inPwr_id %d debugId %d\n", idx, instId, portId,
    //             // inPwr_id, debugId);
    //             PwrActivity activity = findClkedActivity(to_pin, inst_clk);
    //             float load_cap =
    //                 to_port->direction()->isAnyOutput() ? graph_delay_calc_->loadCap(to_pin, dcalc_ap) : 0.0;
    //             PowerResult port_result;
    //             findOutputInternalPower(to_port, inst, cell, activity, load_cap, corner, port_result, debugId);
    //             scheduleOutPwrValue_cpu2.emplace_back(port_result.internal());
    //             scheduleOutEnergyValue_cpu2.emplace_back(port_result.energy);
    //             scheduleOutDutyValue_cpu2.emplace_back(port_result.duty);
    //             scheduleOutActValue_cpu2.emplace_back(port_result.activity);
    //             scheduleOutWeightValue_cpu2.emplace_back(port_result.weight);
    //             // printf("CPU energy %.10e duty %.10e act %.10e\n", port_result.energy, port_result.duty,
    //             // port_result.activity);
    //         }
    //     }
    //     // ------------
    //     auto &scheduleOutPwrValue_cpu = gpuPower.scheduleOutPwrValue_cpu;
    //     auto &scheduleOutEnergyValue_cpu = gpuPower.scheduleOutEnergyValue_cpu;
    //     auto &scheduleOutDutyValue_cpu = gpuPower.scheduleOutDutyValue_cpu;
    //     auto &scheduleOutActValue_cpu = gpuPower.scheduleOutActValue_cpu;
    //     auto &scheduleOutWeightValue_cpu = gpuPower.scheduleOutWeightValue_cpu;
    //     printf("-----debug OutputInternalPower2-----\n");
    //     for (unsigned idx = 0; idx < scheduleOutPwrValue_cpu.size(); idx++) {
    //         // if (idx != 0) continue;
    //         int instId = scheduleOutInstVec[idx];
    //         int cellId = inst_id2cell_id[instId];
    //         int inPwr_id = scheduleOutPwrVec[idx];
    //         int portId = inPwrId2portId[inPwr_id];
    //         int debugId = inPwrId2debugId[inPwr_id];
    //         // printf("schedule ID %d InstId %d portId %d inPwr_id %d\n", idx, instId, portId, inPwr_id);
    //         float power_diff = scheduleOutPwrValue_cpu[idx] - scheduleOutPwrValue_cpu2[idx];
    //         float energy_diff = scheduleOutEnergyValue_cpu[idx] - scheduleOutEnergyValue_cpu2[idx];
    //         float duty_diff = scheduleOutDutyValue_cpu[idx] - scheduleOutDutyValue_cpu2[idx];
    //         float act_diff = scheduleOutActValue_cpu[idx] - scheduleOutActValue_cpu2[idx];
    //         float weight_diff = scheduleOutWeightValue_cpu[idx] - scheduleOutWeightValue_cpu2[idx];
    //         // if (std::abs(energy_diff) > 1e-40 ||
    //         //       std::abs(power_diff) > 1e-40 ||
    //         //       std::abs(weight_diff) > 1e-40 ||
    //         //       std::abs(act_diff) > 1e-40 ||
    //         //       std::abs(duty_diff) > 1e-40) {
    //         if (std::abs(energy_diff) / scheduleOutEnergyValue_cpu2[idx] > 1e-4 ||
    //             std::abs(power_diff) / scheduleOutPwrValue_cpu2[idx] > 1e-4 ||
    //             std::abs(weight_diff) / scheduleOutWeightValue_cpu2[idx] > 1e-4 ||
    //             std::abs(act_diff) / scheduleOutActValue_cpu2[idx] > 1e-4 ||
    //             std::abs(duty_diff) / scheduleOutDutyValue_cpu2[idx] > 1e-4) {
    //             printf("Error in schedule ID %d InstId %d CellId %d portId %d inPwr_id %d debugId %d\n",
    //                    idx,
    //                    instId,
    //                    cellId,
    //                    portId,
    //                    inPwr_id,
    //                    debugId);
    //             printf("Diff pwr %.6e energy %.6e duty %.6e from_act %.6e weight %.6e\n",
    //                    power_diff,
    //                    energy_diff,
    //                    duty_diff,
    //                    act_diff,
    //                    weight_diff);
    //             printf(
    //                 "Energy1 %.6e Energy2 %.6e\n", scheduleOutEnergyValue_cpu[idx],
    //                 scheduleOutEnergyValue_cpu2[idx]);
    //             printf("Duty1 %.6e Duty2 %.6e\n", scheduleOutDutyValue_cpu[idx], scheduleOutDutyValue_cpu2[idx]);
    //             printf("Act1 %.6e Act2 %.6e\n", scheduleOutActValue_cpu[idx], scheduleOutActValue_cpu2[idx]);
    //             printf(
    //                 "Weight1 %.6e Weight2 %.6e\n", scheduleOutWeightValue_cpu[idx],
    //                 scheduleOutWeightValue_cpu2[idx]);
    //             exit(0);
    //         }
    //     }
    // }
    // ==========================================
}

void Power::findActivityLibCell(FuncExpr *expr,
                                const LibertyCell *cell,
                                LibertyPort *cofactor_port,
                                std::unordered_map<sta::LibertyPort *, int> &port_id_map,
                                std::vector<int> &func_seq,
                                std::vector<int> &func_id_seq) {
    switch (expr->op()) {
        case FuncExpr::op_port: {
            LibertyPort *port = expr->port();
            if (port == cofactor_port) {
                // return constant
                // FIXME: consider cofactor_positive in CUDA
                func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_cofactor_port));
                func_id_seq.emplace_back(-1);
                return;
            }
            if (port->direction()->isInternal()) {
                // 只要SeqCell有port就存起来就行, 在CUDA里面再判断具体类型
                // global act 直接不管
                // seq_activity_map_.hasKey(SeqPin(reg, output))
                // activity.origin() != PwrActivityOrigin::unknown
                if (port_id_map.find(port) != port_id_map.end()) {
                    int portId = port_id_map[port];
                    func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_seq_port));
                    func_id_seq.emplace_back(portId);
                    return;
                } else {
                    printf("Error: Cannot find seq port in LibCell\n");
                }
                func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_unknown));
                func_id_seq.emplace_back(-1);
                return;
            } else {
                LibertyPort *linkport = findLinkPort(cell, port);
                if (linkport) {
                    if (port_id_map.find(linkport) != port_id_map.end()) {
                        int portId = port_id_map[port];
                        func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_link_port));
                        func_id_seq.emplace_back(portId);
                        return;
                    } else {
                        printf("Error: Cannot find port in LibCell\n");
                    }
                }
            }
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_zero));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_not: {
            findActivityLibCell(expr->left(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_not));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_or: {
            findActivityLibCell(expr->left(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            findActivityLibCell(expr->right(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_or));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_and: {
            findActivityLibCell(expr->left(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            findActivityLibCell(expr->right(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_and));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_xor: {
            findActivityLibCell(expr->left(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            findActivityLibCell(expr->right(), cell, cofactor_port, port_id_map, func_seq, func_id_seq);
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_xor));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_one: {
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_one));
            func_id_seq.emplace_back(-1);
            return;
        }
        case FuncExpr::op_zero: {
            func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_zero));
            func_id_seq.emplace_back(-1);
            return;
        }
    }
    func_seq.emplace_back(static_cast<int>(ActvityOp::act_op_unknown));
    func_id_seq.emplace_back(-1);
    return;
}

void Power::processTableModel(TableModel *tabModel,
                              LibertyCell *cell,
                              const Pvt *pvt,
                              int &numModels,
                              float &scaleFactor,
                              int &order,
                              std::vector<int> &axis_type,
                              std::vector<int> &axis_len,
                              std::vector<float> &axis_value,
                              std::vector<float> &table_val) {
    if (tabModel) {
        numModels++;
        scaleFactor = tabModel->scaleFactor(cell, pvt);
        order = tabModel->order();
        // std::vector<int> axis_type(3, 0);  // 0: None, 1: in_slew, 2: load_cap
        // std::vector<int> axis_len(3, 0);
        // std::vector<float> axis_value;  // all axis vals are in one vec
        // std::vector<float> table_val;   // all table vals are in one vec
        for (int j = 0; j < order; j++) {
            const TableAxis *axis;
            switch (j) {
                case 0:
                    axis = tabModel->axis1();
                    break;
                case 1:
                    axis = tabModel->axis2();
                    break;
                case 2:
                    axis = tabModel->axis3();
                    break;
                default:
                    axis = tabModel->axis1();
                    break;
            }
            if (axis) {
                TableAxisVariable val = axis->variable();
                int this_type = 0;
                if (val == TableAxisVariable::input_transition_time) {
                    this_type = 1;  // in_slew
                } else if (val == TableAxisVariable::total_output_net_capacitance) {
                    this_type = 2;  // load_cap
                } else {
                    this_type = 0;  // None
                    printf("Error: unsupported table axes\n");
                }
                axis_type[j] = this_type;
                axis_len[j] = axis->values()->size();
                for (int k = 0; k < axis_len[j]; k++) {
                    axis_value.emplace_back(axis->values()->at(k));
                }
            } else {
                printf("Error: Internal Power Table Model Axis not found\n");
            }
        }
        int numValues = 1;
        for (auto len : axis_len) {
            if (len == 0) continue;
            numValues *= len;
        }
        // if numValues == 1, we have order == 0
        table_val.resize(numValues);
        switch (order) {
            case 0:
                table_val[0] = tabModel->table_->value(0, 0, 0);
                break;
            case 1:
                for (int i = 0; i < axis_len[0]; i++) {
                    table_val[i] = tabModel->table_->value(i, 0, 0);
                }
                break;
            case 2:
                for (int i = 0; i < axis_len[0]; i++) {
                    for (int j = 0; j < axis_len[1]; j++) {
                        table_val[i * axis_len[1] + j] = tabModel->table_->value(i, j, 0);
                    }
                }
                break;
            case 3:
                for (int i = 0; i < axis_len[0]; i++) {
                    for (int j = 0; j < axis_len[1]; j++) {
                        for (int k = 0; k < axis_len[2]; k++) {
                            table_val[i * axis_len[1] * axis_len[2] + j * axis_len[2] + k] =
                                tabModel->table_->value(i, j, k);
                        }
                    }
                }
                break;
            default:
                break;
        }
    } else {
        // 0.0
        printf("Error: Internal Power Table Model not found\n");
    }
}

}  // namespace sta
