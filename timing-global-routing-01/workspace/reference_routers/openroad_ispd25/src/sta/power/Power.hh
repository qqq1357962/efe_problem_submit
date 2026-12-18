// OpenSTA, Static Timing Analyzer
// Copyright (c) 2024, Parallax Software, Inc.
// 
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
// 
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
// 
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include <utility>
#include <vector>

#include "StaConfig.hh"  // CUDD
#include "UnorderedMap.hh"
#include "Network.hh"
#include "SdcClass.hh"
#include "PowerClass.hh"
#include "StaState.hh"
#include "Bdd.hh"

struct DdNode;
struct DdManager;

namespace sta {

class Sta;
class Corner;
class DcalcAnalysisPt;
class PropActivityVisitor;
class BfsFwdIterator;
class Vertex;

typedef std::pair<const Instance*, LibertyPort*> SeqPin;

class SeqPinHash
{
public:
  SeqPinHash(const Network *network);
  size_t operator()(const SeqPin &pin) const;

private:
  const Network *network_;
};

class SeqPinEqual
{
public:
  bool operator()(const SeqPin &pin1,
		  const SeqPin &pin2) const;
};

typedef UnorderedMap<const Pin*, PwrActivity> PwrActivityMap;
typedef UnorderedMap<SeqPin, PwrActivity,
		     SeqPinHash, SeqPinEqual> PwrSeqActivityMap;

// ------------ for GPU only ------------
enum class ActvityOp {
    act_op_one = -1,
    act_op_zero = -2,
    act_op_not = -3,
    act_op_or = -4,
    act_op_and = -5,
    act_op_xor = -6,
    act_op_clock = -7,
    act_op_link_pin = -8,  // should be modified when encoding
    act_op_global = -9,
    act_op_unknown = -10,
    act_op_cofactor_port = -11,
    act_op_link_port = -12,
    act_op_seq_port = -13,
};
// ------------------------------------ 

// The Power class has access to Sta components directly for
// convenience but also requires access to the Sta class member functions.
class Power : public StaState
{
public:
  Power(StaState *sta);
  void power(const Corner *corner,
	     // Return values.
	     PowerResult &total,
	     PowerResult &sequential,
  	     PowerResult &combinational,
             PowerResult &clock,
	     PowerResult &macro,
	     PowerResult &pad);
  PowerResult power(const Instance *inst,
                    const Corner *corner);
  void setGlobalActivity(float activity,
			 float duty);
  void setInputActivity(float activity,
			float duty);
  void setInputPortActivity(const Port *input_port,
			    float activity,
			    float duty);
  PwrActivity &activity(const Pin *pin);
  void setUserActivity(const Pin *pin,
		       float activity,
		       float duty,
		       PwrActivityOrigin origin);
  // Activity is toggles per second.
  PwrActivity findClkedActivity(const Pin *pin);

protected:
  bool inClockNetwork(const Instance *inst);
  void powerInside(const Instance *hinst,
                   const Corner *corner,
                   PowerResult &result);
  void CudaPrepare();
  void myCommonPrepare(const Corner *corner);
  void myCommonPrepare2();
  void ensureActivities();
  void ensureActivitiesGPU();
  void seedActivitiesGPU();
  bool hasUserActivity(const Pin *pin);
  PwrActivity &userActivity(const Pin *pin);
  void setSeqActivity(const Instance *reg,
		      LibertyPort *output,
		      PwrActivity &activity);
  bool hasSeqActivity(const Instance *reg,
		      LibertyPort *output);
  PwrActivity &seqActivity(const Instance *reg,
                           LibertyPort *output);
  bool hasActivity(const Pin *pin);
  void setActivity(const Pin *pin,
		   PwrActivity &activity);

  PowerResult power(const Instance *inst,
                    LibertyCell *cell,
                    const Corner *corner);
  void myPowerGPU(const Corner *corner, std::vector<PowerResult>& inst_powers_gpu);
  bool myIsPositiveUnate(const LibertyCell *cell,
                         const LibertyPort *from,
                         const LibertyPort *to);
  void processTableModel(TableModel *tabModel,
                         LibertyCell *cell,
                         const Pvt *pvt,
                         int &numModels,
                         float &scaleFactor,
                         int &order,
                         std::vector<int> &axis_type,
                         std::vector<int> &axis_len,
                         std::vector<float> &axis_value,
                         std::vector<float> &tableVals);
  void findActivityLibCell(FuncExpr *expr,
                           const LibertyCell *cell,
                          LibertyPort *cofactor_port,
                           std::unordered_map<sta::LibertyPort *, int> &port_id_map,
                           std::vector<int> &func_seq,
                           std::vector<int> &func_id_seq);
  void findInternalPower(const Instance *inst,
                         LibertyCell *cell,
                         const Corner *corner,
                         const Clock *inst_clk,
                         // Return values.
                         PowerResult &result);
  void findInputInternalPower(const Pin *to_pin,
			      LibertyPort *to_port,
			      const Instance *inst,
			      LibertyCell *cell,
			      PwrActivity &to_activity,
			      float load_cap,
			      const Corner *corner,
			      // Return values.
			      PowerResult &result,
            int debugId = -1);
  void findOutputInternalPower(const LibertyPort *to_port,
			       const Instance *inst,
			       LibertyCell *cell,
			       PwrActivity &to_activity,
			       float load_cap,
			       const Corner *corner,
			       // Return values.
			       PowerResult &result,
             int debugId = -1);
  void findLeakagePower(const Instance *inst,
			LibertyCell *cell,
			const Corner *corner,
			// Return values.
			PowerResult &result);
  void findSwitchingPower(const Instance *inst,
                          LibertyCell *cell,
                          const Corner *corner,
                          const Clock *inst_clk,
                          // Return values.
                          PowerResult &result);
  float getSlew(Vertex *vertex,
                const RiseFall *rf,
                const Corner *corner);
  const Clock *findInstClk(const Instance *inst);
  const Clock *findClk(const Pin *to_pin);
  float clockDuty(const Clock *clk);
  PwrActivity findClkedActivity(const Pin *pin,
				const Clock *inst_clk);
  float findMyClkedActivity(Pin *pin,
				const Clock *inst_clk);
  PwrActivity findActivity(const Pin *pin);
  float findMyActivity(Pin *pin);
  int encodeOrigin(PwrActivityOrigin input);
  PwrActivityOrigin decodeOrigin(int input);
  PwrActivity findSeqActivity(const Instance *inst,
			      LibertyPort *port);
  float portVoltage(LibertyCell *cell,
		    const LibertyPort *port,
		    const DcalcAnalysisPt *dcalc_ap);
  float pgNameVoltage(LibertyCell *cell,
		      const char *pg_port_name,
		      const DcalcAnalysisPt *dcalc_ap);
  void seedActivities(BfsFwdIterator &bfs);
  void seedRegOutputActivities(const Instance *reg,
			       Sequential *seq,
			       LibertyPort *output,
			       bool invert);
  void seedRegOutputActivities(const Instance *inst,
			       BfsFwdIterator &bfs);
  PwrActivity evalActivity(FuncExpr *expr,
			   const Instance *inst);
  PwrActivity evalActivity(FuncExpr *expr,
			   const Instance *inst,
			   const LibertyPort *cofactor_port,
			   bool cofactor_positive);
  LibertyPort *findExprOutPort(FuncExpr *expr);
  float findInputDuty(const Instance *inst,
		      FuncExpr *func,
		      InternalPower *pwr);
  float evalDiffDuty(FuncExpr *expr,
                     LibertyPort *from_port,
                     const Instance *inst);
  LibertyPort *findLinkPort(const LibertyCell *cell,
			    const LibertyPort *corner_port);
  Pin *findLinkPin(const Instance *inst,
		   const LibertyPort *corner_port);
  void clockGatePins(const Instance *inst,
                     // Return values.
                     const Pin *&enable,
                     const Pin *&clk,
                     const Pin *&gclk) const;
  float evalBddActivity(DdNode *bdd,
                        const Instance *inst);
  float evalBddDuty(DdNode *bdd,
                    const Instance *inst);

  std::vector<Vertex *> vertecies;
  std::vector<Pin *> pins;
  std::vector<Instance *> regs;
  std::vector<int> pin_id2from_pin_id;
  std::vector<int> pinIsLoad;
  std::vector<int> pinIsDriver;
  std::vector<int> pin_adjs;
  std::vector<int> pin_adjs_range;
  std::vector<int> reg_adjs;
  std::vector<int> reg_adjs_range;

  std::vector<Instance *> insts;
  std::vector<int> inst_id2cell_id;
  std::vector<LibertyCell *> cells;
  std::unordered_map<LibertyCell *, int> cell2cell_id;
  std::vector<int> port_ids;
  std::vector<int> port_ids_range;
  std::vector<std::unordered_map<LibertyPort *, int>> cell_port2port_id;
  // Cell Port Info
  std::vector<int> isAnyOutputs;
  std::vector<int> isAnyInputs;
  std::vector<float> portVolts;

  std::vector<Pin *> power_pins;
  std::vector<int> power_pin_ids_range;
  static constexpr bool debug = false;

private:
  // Port/pin activities set by set_pin_activity.
  // set_pin_activity -global
  PwrActivity global_activity_;
  // set_pin_activity -input
  PwrActivity input_activity_;
  // set_pin_activity -input_ports -pins
  PwrActivityMap user_activity_map_;
  // Propagated activities.
  PwrActivityMap activity_map_;
  PwrSeqActivityMap seq_activity_map_;
  std::vector<float> seqpin_activities;
  std::vector<float> seqpin_duties;
  std::vector<int> seqpin_origin;
  bool activities_valid_;
  Bdd bdd_;

  static constexpr int max_activity_passes_ = 100;

  friend class PropActivityVisitor;
};

} // namespace
