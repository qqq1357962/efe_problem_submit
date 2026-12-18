# Official ISPD 2025 Timing- and Power-Driven Global Routing OpenROAD Evaluation Script
# Requires OpenROAD_ISPD25 commit: 1a29dadda2c06e2cb2f5b09b8f7425778dd88b47
# Expected variables (set via wrapper or -c / preamble):
#   DESIGN_DIR, DESIGN_NAME, ROUTE_FILE, NANGATE45_DIR
# Optional:
#   PATHS_FILE

proc load_design {libs lefs def sdc} {
  foreach libFile $libs {
    read_liberty $libFile
  }
  foreach lef $lefs {
    read_lef $lef
  }
  read_def $def
  read_sdc $sdc
}

set libdir "${NANGATE45_DIR}/lib"
set lefdir "${NANGATE45_DIR}/lef"

set LIB_FILES "
    ${libdir}/NangateOpenCellLibrary_typical.lib \
    ${libdir}/fakeram45_256x16.lib \
    ${libdir}/fakeram45_256x32.lib \
    ${libdir}/fakeram45_256x64.lib \
    ${libdir}/fakeram45_32x32.lib \
    ${libdir}/fakeram45_128x256.lib \
    ${libdir}/fakeram45_128x116.lib \
    ${libdir}/fakeram45_128x32.lib \
    ${libdir}/fakeram45_256x48.lib \
    ${libdir}/fakeram45_512x64.lib \
    ${libdir}/fakeram45_64x62.lib \
    ${libdir}/fakeram45_64x64.lib \
    ${libdir}/fakeram45_64x124.lib \
    "

set LEF_FILES "
    ${lefdir}/NangateOpenCellLibrary.tech.lef \
    ${lefdir}/NangateOpenCellLibrary.macro.mod.lef \
    ${lefdir}/fakeram45_256x16.lef \
    ${lefdir}/fakeram45_256x32.lef \
    ${lefdir}/fakeram45_256x64.lef \
    ${lefdir}/fakeram45_32x32.lef \
    ${lefdir}/fakeram45_128x256.lef \
    ${lefdir}/fakeram45_128x116.lef \
    ${lefdir}/fakeram45_128x32.lef \
    ${lefdir}/fakeram45_256x48.lef \
    ${lefdir}/fakeram45_512x64.lef \
    ${lefdir}/fakeram45_64x62.lef \
    ${lefdir}/fakeram45_64x64.lef \
    ${lefdir}/fakeram45_64x124.lef \
    "

set sta_report_default_digits 8
if {![info exists DEF_FILE]} {
  set DEF_FILE "${CASE_DIR}/${DESIGN_NAME}.def"
}
if {![info exists SDC_FILE]} {
  set SDC_FILE "${CASE_DIR}/${DESIGN_NAME}.sdc"
}

load_design $LIB_FILES $LEF_FILES $DEF_FILE $SDC_FILE
source "${NANGATE45_DIR}/setRC.tcl"

read_global_route_segments "${ROUTE_FILE}"
estimate_parasitics -global_routing
report_tns
report_wns
report_power
if {[info exists PATHS_FILE] && $PATHS_FILE ne ""} {
  report_checks -fields {input_pin slew capacitance net} -endpoint_count 20 -sort_by_slack > "${PATHS_FILE}"
}
